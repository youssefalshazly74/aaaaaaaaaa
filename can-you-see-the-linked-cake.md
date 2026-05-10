# Plan — Agentic Fraud/Risk Detection System (SRA Pipeline)

## Context

This is a university final project for *Intelligent Systems & Business Analytics*. The deliverable is **not** a notebook of ML scripts — it must be a fully autonomous **Sense–Reason–Act (SRA) agentic AI system** that ingests live data, classifies it, explains itself, forecasts trends, detects its own degradation, and dispatches real-world actions.

**Decisions locked in with the user:**
- **Domain:** Finance — fraud / transaction risk detection.
- **Data source:** Web scraping a live public source (Step 1 must be web scraping, not Forms).
- **Action channel:** Automated email via SMTP/SendGrid.
- **Scope:** Base system only — no bonus pursuit. Every base requirement from both spec docs must be present and *computed*, not hardcoded.

**Why this matters:** the second requirements doc is explicit — *"If any of the above is missing, simplified, or hardcoded rather than computed, the project does not qualify."* The plan below therefore maps every named rubric item to a concrete module.

---

## Architecture Overview

Two cycles, cleanly separated:

```
OFFLINE TRAINING CYCLE                    LIVE PREDICTION CYCLE
─────────────────────                     ──────────────────────
Scrape historical → DBSCAN → FCM          New event arrives
    → labels                                  ↓
    → SVM(RBF) train                      Sense: ingest + featurize
    → SHAP background + cluster means         ↓
    → RAG index (FAISS)                   Reason: SVM → SHAP ∥ S-ARIMA
    → ARIMA baseline                          ↓
    → save artifacts (joblib/faiss)       ReAct inner loop (7 paths)
                                              ↓
                                          Act: email + log
                                              ↓
                                          Observe: outcome → drift detector
                                              ↓
                                          Outer loop: dual-signal drift → retrain
```

---

## Project Layout

```
intellgence project/
├── data/
│   ├── raw/                  # scraped snapshots (parquet, timestamped)
│   ├── processed/            # featurized
│   └── live_buffer.parquet   # rolling window for ARIMA + drift
├── artifacts/                # saved models (versioned)
│   ├── dbscan.joblib
│   ├── fcm_centroids.npy
│   ├── svm_rbf.joblib
│   ├── shap_background.npy
│   ├── shap_cluster_means.npy
│   ├── rag.faiss
│   └── arima_baseline.pkl
├── logs/
│   ├── actions.jsonl         # full-context audit trail
│   └── decisions.jsonl       # ReAct path taken per case
├── src/
│   ├── ingest/
│   │   ├── scraper.py        # Step 1 — live web scrape
│   │   └── featurize.py      # shared offline + live
│   ├── train/                # OFFLINE cycle
│   │   ├── cluster.py        # Step 2: DBSCAN → FCM
│   │   ├── classify.py       # Step 3: SVM(RBF)
│   │   ├── explain_setup.py  # SHAP background + per-cluster means
│   │   ├── rag_build.py      # FAISS index on [features ⊕ SHAP]
│   │   └── arima_baseline.py # fit S-ARIMA on cluster trends
│   ├── live/                 # LIVE cycle
│   │   ├── score.py          # Intelligent Score: S, Gap_SVM, μ_FCM, ARIMA, SHAP-cos
│   │   ├── react_engine.py   # 7-path inner ReAct loop
│   │   ├── rag_query.py      # explicit + implicit RAG
│   │   ├── arima_live.py     # rolling forecast + drift signal 1
│   │   ├── drift.py          # dual-signal detector + outer loop trigger
│   │   └── action.py         # adaptive email dispatcher
│   ├── api/
│   │   └── main.py           # FastAPI — one endpoint per loop layer
│   ├── dashboard/
│   │   └── app.py            # Streamlit — 6 monitoring zones
│   └── common/
│       ├── config.py         # thresholds (cosine_min, score_min, drift bounds)
│       └── schemas.py        # pydantic models for case, decision, action
├── requirements.txt
└── README.md                 # how to run training, live, dashboard, API
```

---

## Step-by-Step Implementation

### Step 1 — Sense: Automated Web Scraping ([src/ingest/scraper.py](src/ingest/scraper.py))
- **Source:** scrape a public live financial feed. Recommended: **Binance public REST endpoint** (`/api/v3/trades`) for crypto trade ticks — free, no auth, high frequency, naturally includes fraud-like anomalies (wash trades, spoofing patterns). Backup: scrape **Yahoo Finance** intraday quotes via `yfinance` or BeautifulSoup.
- **Why fraud-relevant:** transaction amount, frequency, price deviation, volume bursts → engineered features mimic credit-card fraud feature spaces.
- Run scraper on a schedule (background thread inside Streamlit or APScheduler) → append parquet to `data/raw/`.
- [src/ingest/featurize.py](src/ingest/featurize.py): produce numeric feature vector (amount, log_amount, rolling_mean_dev, freq_5min, hour_of_day, price_zscore, etc.).

### Step 2 — Unsupervised Labeler ([src/train/cluster.py](src/train/cluster.py))
- DBSCAN first (density-based, finds noise/outliers — natural fraud indicator).
- FCM (skfuzzy `cmeans`) on DBSCAN-non-noise points → save **centroids** + **fuzzifier `m`**.
- Cluster IDs become labels. Persist centroids — *live cycle never re-runs FCM*; it computes membership μ from saved centroids (per requirements doc 2, line 6).

### Step 3 — Supervised State Detector ([src/train/classify.py](src/train/classify.py))
- `SVC(kernel='rbf', probability=True, decision_function_shape='ovr')`.
- Trained on FCM labels.
- Compute and save **gap_svm = top1 − top2 decision_function margin** for live use.

### Step 4 — Agentic Brain (parallel reasoning)

**4a. SHAP — Explainable AI ([src/train/explain_setup.py](src/train/explain_setup.py) + live in [src/live/score.py](src/live/score.py))**
- `shap.KernelExplainer` (or `LinearExplainer` for speed) with a sampled background.
- Offline: compute and save **mean SHAP vector per cluster** → `shap_cluster_means.npy` (this IS the implicit-RAG document store).
- Live: compute SHAP for each case, then **cosine_similarity(case_shap, cluster_mean_shap[predicted])** = SHAP reliability signal.

**4b. S-ARIMA — Forecasting ([src/train/arima_baseline.py](src/train/arima_baseline.py) + [src/live/arima_live.py](src/live/arima_live.py))**
- Fit one S-ARIMA per cluster on rolling cluster-frequency time series.
- Live: forecast next-window cluster trend → produces **ARIMA multiplier** (>1 rising, <1 declining).
- Trend-decline magnitude feeds **drift signal 1**.

**4c. The Intelligent Score ([src/live/score.py](src/live/score.py))** — five INDEPENDENT signals, no merging:
| Symbol | Source | Meaning |
|---|---|---|
| `S` | class severity weight (config) | how bad this class is |
| `Gap_SVM` | SVM margin | classifier confidence |
| `μ_predicted` | FCM centroid distance | geometric membership |
| `ARIMA` | per-cluster forecast multiplier | trend direction |
| `SHAP_cos` | cosine to cluster-mean SHAP | prediction reliability |

Composite formula documented in code with comments mapping each term to the rubric.

### Step 4d — ReAct Inner Loop ([src/live/react_engine.py](src/live/react_engine.py))
**All 7 routing paths must be reachable and demoed.** State machine:

```
score, cos = compute(...)
if score >= HIGH and cos >= COS_MIN:           → PATH 1: direct dispatch
elif cos < COS_MIN:                             → PATH 2: SHAP re-check loop
elif LOW <= score < HIGH:                       → RAG retrieval (rag_query.py)
        majority = vote(neighbors)
        if tie:                                 → PATH 3: RAG tie → human review
        elif success_rate == 0:                 → PATH 4: RAG zero-success → human
        elif arima_trend rising:                → PATH 5: RAG agrees + ARIMA rising → dispatch
        elif arima_trend declining:             → PATH 6: ARIMA overrides RAG → human
elif score < MIN:                               → PATH 7: below minimum → drop/log
```
Every path logs `{path_id, score, signals, decision, timestamp}` to `logs/decisions.jsonl`.

### Step 4e — RAG (BOTH forms) ([src/live/rag_query.py](src/live/rag_query.py))
- **Explicit RAG:** FAISS index built offline on `concat(features, shap)` vectors of labeled historical cases with known outcomes. Live: kNN query for borderline scores, majority vote on outcomes.
- **Implicit RAG:** the cosine similarity to `shap_cluster_means` (already computed in score.py).
- Both feed the inner loop above.

### Step 5 — Act: Adaptive Email Dispatch ([src/live/action.py](src/live/action.py))
- **Total Action score** = function of (Intelligent Score, ARIMA multiplier, RAG vote confidence).
- Action is **dynamically computed**, NOT looked up:
  - **Recipient list:** chosen by severity tier (analyst / supervisor / compliance).
  - **Timing:** immediate vs batched (next digest) based on score band.
  - **Intensity / subject prefix:** `[CRITICAL]` / `[REVIEW]` / `[INFO]` from score.
  - **Body content:** template fields filled with predicted class, dominant SHAP feature name, ARIMA trend direction, RAG vote outcome — assembled at inference, no fixed table.
- SendGrid SMTP. Log full context to `logs/actions.jsonl`.

### Outer Loop — Dual-Signal Drift ([src/live/drift.py](src/live/drift.py))
- **Signal 1:** rolling Gap_SVM trend slope < threshold (regression on last N gaps).
- **Signal 2:** centroid drift = mean Euclidean shift between recent cluster assignments and saved FCM centroids > threshold.
- **BOTH must fire** in the same window → trigger retrain pipeline:
  1. Re-run Step 2 (DBSCAN→FCM)
  2. Re-train SVM
  3. Recompute SHAP cluster means
  4. Rebuild FAISS RAG index
  5. Reset ARIMA baseline
  6. **Rollback gate:** if new SVM cross-val accuracy < old − ε, revert to previous artifacts.

### FastAPI Service ([src/api/main.py](src/api/main.py))
One endpoint per loop layer:
- `POST /sense` — accept raw event, return featurized vector
- `POST /reason` — run SVM + SHAP + ARIMA, return signals
- `POST /act` — run **full inner ReAct loop** end-to-end + dispatch
- `POST /retrain` — manual trigger of outer loop (also auto-triggered by drift)
- `GET /health`, `GET /audit?case_id=` — pull from `logs/actions.jsonl`

Every action logged with full context (input, all 5 signals, ReAct path id, email payload, timestamp).

### Streamlit Dashboard ([src/dashboard/app.py](src/dashboard/app.py)) — 6 zones
1. **Cluster Health** — current FCM centroids, member counts, drift bars.
2. **Live Scoring Feed** — streaming table of incoming cases + 5 signals + path taken.
3. **Action Dispatch** — recent emails sent, recipient tier, subject.
4. **SHAP Reliability** — per-case cosine to cluster mean, top SHAP features.
5. **Outcome Tracking** — confirmed/false-positive feedback (manual flag UI).
6. **System Alerts** — drift signal 1 & 2 status, retrain history, rollback events.

Everything pulls from the same `logs/*.jsonl` files the API writes to → guarantees real data, not placeholders.

---

## Six Agentic Properties — explicit mapping
| # | Property | Where it lives |
|---|---|---|
| 1 | Observes continuously | `scraper.py` background loop |
| 2 | Reasons before acting | `react_engine.py` inner loop |
| 3 | Acts with explanation | `action.py` email body includes SHAP feature + path id |
| 4 | Adapts to outcomes | Zone 5 feedback → influences future RAG votes |
| 5 | Detects own degradation | `drift.py` dual-signal |
| 6 | Retrains autonomously | outer loop in `drift.py` triggers full retrain |

---

## Critical Files to Create (priority order)
1. [src/common/config.py](src/common/config.py), [src/common/schemas.py](src/common/schemas.py) — thresholds + types first.
2. [src/ingest/scraper.py](src/ingest/scraper.py), [src/ingest/featurize.py](src/ingest/featurize.py) — get data flowing.
3. [src/train/cluster.py](src/train/cluster.py) → [src/train/classify.py](src/train/classify.py) → [src/train/explain_setup.py](src/train/explain_setup.py) → [src/train/rag_build.py](src/train/rag_build.py) → [src/train/arima_baseline.py](src/train/arima_baseline.py) — train pipeline end-to-end.
4. [src/live/score.py](src/live/score.py), [src/live/rag_query.py](src/live/rag_query.py), [src/live/arima_live.py](src/live/arima_live.py) — live signals.
5. [src/live/react_engine.py](src/live/react_engine.py) — the brain. **Most rubric weight here.**
6. [src/live/drift.py](src/live/drift.py), [src/live/action.py](src/live/action.py) — adaptation + action.
7. [src/api/main.py](src/api/main.py) — wire everything behind FastAPI.
8. [src/dashboard/app.py](src/dashboard/app.py) — visibility layer.

---

## Verification Plan (end-to-end)

**Unit-level**
- `pytest` on `score.py` — feed synthetic vectors, assert each of the 5 signals returns expected ranges.
- `pytest` on `react_engine.py` — **craft 7 fixture cases, one per path**, assert correct path id is logged. This is the rubric proof.
- `pytest` on `drift.py` — assert single-signal does NOT trigger; dual-signal DOES.

**Integration-level**
- Run `python -m src.train.run_all` (creates all artifacts in `artifacts/`).
- Start `uvicorn src.api.main:app` — POST a synthetic case to `/act` → verify email arrives + `logs/decisions.jsonl` shows full path trace.
- Start `streamlit run src/dashboard/app.py` — verify all 6 zones render live data after pushing 20 synthetic cases through `/act`.

**Demo script** (for project discussion)
1. Start scraper → show Zone 2 filling.
2. Manually POST 7 crafted cases → walk graders through each ReAct path lighting up in Zone 2.
3. Inject a drift scenario (shift feature distribution) → show Zones 1 & 6 firing → outer loop runs → rollback log appears.
4. Show audit trail: `GET /audit?case_id=...` returns full context.

---

## Out of Scope (locked decisions)
- No bonus features (no LLM, no multi-agent, no predictive action layer) — base system only.
- No Google Forms ingestion (rubric forbids).
- No notebooks for production code — notebooks allowed only for EDA in `notebooks/` (optional).
