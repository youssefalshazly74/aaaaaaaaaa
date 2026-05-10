# Plan — Redesigned 6-Zone Dashboard with "Inject Fraud" Button

## Goal
Replace `src/dashboard/app.py` with a dark-themed 3×2 grid dashboard matching the reference design, plus an **"Inject Fraud"** header button that fires a synthetic fraud case through the existing `/act` API and re-renders all zones with the new values within ~1 second.

## Reference target

```
┌─────────────────────────────────────────────────────────────────────┐
│  SRA Agentic Fraud-Risk Monitor       [Stop System] [Inject Fraud🚨]│
├──────────────────┬──────────────────────┬───────────────────────────┤
│ Zone 1           │ Zone 2               │ Zone 3                    │
│ Cluster Health   │ Live Scoring Feed    │ Action Dispatch           │
├──────────────────┼──────────────────────┼───────────────────────────┤
│ Zone 4           │ Zone 5               │ Zone 6                    │
│ SHAP Reliability │ Outcome Tracking     │ System Alerts             │
└──────────────────┴──────────────────────┴───────────────────────────┘
```

Dark navy background (`#0f1420`), each zone is a card (`#1a1f2e`) with a colored top border. Top-right header has a red "Inject Fraud" button.

---

## Constraints

- **Stay in Streamlit** — the rubric requires a Streamlit dashboard. Match the reference visual style with `st.markdown` CSS injection + Plotly dark theme. Do **not** introduce a separate HTML/JS frontend.
- **Don't change schemas, training code, scoring logic, or the API.** All required data already exists in:
  - `logs/decisions.jsonl` — every scored case (path, score, all 5 signals, rationale)
  - `logs/actions.jsonl` — every dispatched email (tier, recipients, subject, body with SHAP features)
  - `logs/drift.jsonl` — drift detector firings + retrain history
  - `logs/feedback.jsonl` — human outcome confirmations
  - `artifacts/*` — saved models (mtimes useful for "last retrain" timestamp)
- **The "Inject Fraud" button MUST hit the real `/act` endpoint** — signals must be computed by the live pipeline, not faked. This is what proves end-to-end loop coverage in the demo.

---

## Project context (read before editing)

| File | Purpose | Touch? |
|---|---|---|
| `src/dashboard/app.py` | Current dashboard — full rewrite target | **YES** |
| `src/api/main.py` | FastAPI service. Already has `POST /act` accepting `{"features": {"case_id": str, "features": dict}}` | NO |
| `src/live/score.py` | Live scoring (5 signals + intelligent score) | NO |
| `src/live/react_engine.py` | 7-path ReAct decision logic | NO |
| `src/common/schemas.py` | `ReActPath` (IntEnum 1–7), `ArimaTrend` (IntEnum -1/0/1), `Signals`, `CaseScore`, `Decision`, `ActionRecord`, `FeedbackRecord` | NO |
| `src/common/config.py` | `Paths` (logs, artifacts), `settings` (thresholds: `score_high=0.40`, `score_low=0.15`, `score_min=0.05`, `cosine_min=0.55`) | NO |
| `src/common/logging_utils.py` | `read_jsonl(path, limit=N)` and `append_jsonl(path, model)` | NO |
| `src/live/arima_live.py` | `forecast_multiplier(cluster_id) -> (float, ArimaTrend)`, `gap_slope()`, `gap_window_snapshot() -> list[float]` | NO |
| `src/train/cluster.py` | `FCM_N_CLUSTERS = 4` constant; `load_artifacts() -> (scaler, centroids, meta, severity)` | NO |
| `requirements.txt` | Add `streamlit-autorefresh` if missing | YES (1 line) |

### FEATURE_COLUMNS (used when injecting)
From `src/ingest/featurize.py`:
```python
FEATURE_COLUMNS = [
    'log_qty', 'log_quote_qty', 'qty_dev_from_mean', 'price_zscore',
    'freq_30s', 'buyer_maker_ratio_30s', 'price_change_pct',
    'qty_to_median_ratio', 'hour_sin', 'hour_cos'
]
```

### Decision log row schema (from `read_jsonl(Paths.decisions_log)`)
```json
{
  "case_id": "test-001",
  "timestamp": "2026-05-10T12:11:43.149932Z",
  "path": 7,
  "intelligent_score": 0.0235,
  "signals": {
    "severity": 1.5, "gap_svm": 0.826, "mu_predicted": 0.250,
    "arima_multiplier": 0.5, "shap_cosine": 0.152
  },
  "arima_trend": -1,
  "rag_vote": null,
  "dispatch": false,
  "routed_to_human": false,
  "rationale": "score 0.024 < min 0.05; drop/log only"
}
```

### Action log row (from `read_jsonl(Paths.actions_log)`)
```json
{
  "case_id": "test-001",
  "timestamp": "...",
  "decision": { ...same shape as decisions_log row... },
  "severity_tier": "analyst",
  "recipients": ["..."],
  "subject": "[INFO] fraud-risk alert · cluster 0 · score 0.02",
  "body": "...multi-line text including 'Top SHAP features ---' block...",
  "delivered": false,
  "delivery_error": null
}
```

The `body` field already contains a parseable "Top SHAP features ---" block — use it for Zone 4's dominant-feature distribution.

---

## Per-zone spec — exactly what to compute and where it comes from

### Zone 1 — Cluster Health (orange `#f4a261` top border)
- **ARIMA multiplier per cluster** — for `k in range(FCM_N_CLUSTERS)` call `arima_live.forecast_multiplier(k)` → render as inline pills `C0:×1.20 │ C1:×1.00 │ C2:×0.85 │ C3:×0.70`.
- **Gap trend sparkline** — `arima_live.gap_window_snapshot()` (most recent 200 gap_svm values). Render as a small Plotly line, axes hidden, height ~80px.
- **Drift status** — read `logs/drift.jsonl`; latest row determines status:
  - `signal_1_fired AND signal_2_fired` → `DRIFTING` (red)
  - `signal_1_fired XOR signal_2_fired` → `WATCH` (amber)
  - else → `STABLE` (green)
  - empty file → `STABLE`
- **Last retrain timestamp** — latest row in `drift.jsonl` where `triggered_retrain == True`. If none, fall back to `Path(Paths.svm).stat().st_mtime` formatted `HH:MM:SS`.

### Zone 2 — Live Scoring Feed (green `#2ecc71` top border)
- **Latest score (big number, monospace)** — `decisions.iloc[-1]["intelligent_score"]` formatted to 4 decimals; show `0.0000` when empty.
- **Score distribution histogram by class** — bin all `decisions["intelligent_score"]` into `<0.10`, `0.10–0.35`, `>0.35`. Plotly bar chart, no legend, height 160px.
- **% per band** — caption beneath the chart: `<0.10: 58% │ 0.10–0.35: 40% │ >0.35: 2%`.
- **RAG augmentation rate** — `% of decisions where rag_vote is not None` (i.e. paths 3/4/5/6 were reached). Display as `RAG augmentation rate: 18.5%`.

### Zone 3 — Action Dispatch (red-orange `#e76f51` top border)
- **Actions triggered in last 24h by type** — group `actions.jsonl` rows by `severity_tier` (`analyst`/`supervisor`/`compliance`); horizontal bar chart with 3 rows. If you want per-action-type variety, also segment by ReAct path: `BLOCK` (path 1), `APPROVE` (path 5 dispatched), `REVIEW` (paths 2/3/4/6 routed_to_human), `LOG` (path 7).
- **Human review queue size** — count of decisions where `routed_to_human == True` AND `case_id` not present in `feedback.jsonl`. Show as `0 pending` (green) or `5 pending` (amber).
- **Autonomous vs Manual rate** — `dispatch == True` count vs `routed_to_human == True` count → `100.0% Auto` style display.

### Zone 4 — SHAP Reliability (purple `#9b59b6` top border)
- **Cosine similarity (latest)** — `decisions.iloc[-1]["signals"]["shap_cosine"]` to 3 decimals.
- **% cases with `shap_cos < cosine_min`** — display as `% of customers with cos < 0.55 (uncertain): 95.0%` using `settings.cosine_min`.
- **Dominant SHAP feature distribution** — parse the `body` field of each action.jsonl row. Find lines after `--- Top SHAP features ---` until next `---` or end; the first line's first token is the dominant feature name. Count occurrences across all actions; show top 3 as inline text: `log_qty: 45%, freq_30s: 20%, hour_cos: 35%`.
- **SHAP vector cluster mean vs last-week** — compute the mean of `decisions["signals"]["shap_cosine"]` for the last 100 vs the previous 100. If `|delta| < 2%` → `Aligned (Dev < 2%)` (green); `2-5%` → amber `Drift`; `>5%` → red `Diverging`.

### Zone 5 — Outcome Tracking (blue `#3498db` top border)
- **Outcome log rate** — `% of decisions that have a corresponding feedback.jsonl entry by case_id` → `99.8% (Synced)`.
- **Response rate by action type** — for each ReAct path that has `dispatch==True OR routed_to_human==True`, compute `(feedback rows with matching case_id) / (decisions with that path)`. Display top 2 paths: `OTP: 85%, Review: 100%`. (Use path names from `ReActPath` enum.)
- **RAG index size** — `joblib.load(Paths.rag_meta)["labels"].shape[0]` → `400 vectors` (or whatever the trained size is). Cache once at top of script.
- **Model AUC trend since last 3 retrains** — parse `drift.jsonl` rows where `triggered_retrain == True`; plot `accuracy_after` over the last 3 such rows as a small line chart. If <2 retrains, show "Awaiting retrain history".

### Zone 6 — System Alerts (red `#e74c3c` top border)
- **Active drift alerts** — read latest `drift.jsonl` row. If `signal_1_fired or signal_2_fired` → list which signals fired with values; else `None` (green).
- **API response time P95** — make 5 sequential `GET /health` calls, measure latency, take P95. Cache in `st.session_state` for 30s to avoid hammering the API on every refresh.
- **SHAP computation queue depth** — placeholder `0 items` (no queue exists in current architecture). Optionally: count of decisions in the last 5s without a corresponding action row → represents inflight cases.
- **Retrain job status** — latest `drift.jsonl` row where `triggered_retrain == True`. If `rolled_back==True` → `ROLLED_BACK` (red); else → `DONE` (green). If never retrained → `IDLE` (gray).

---

## "Inject Fraud" button — implementation

Place in header, top-right. Use `st.columns([6, 1, 1])`; right-most column gets the inject button (red), middle gets "Stop System" (gray, no-op toggle).

### Synthetic fraud generator
```python
import numpy as np

def _synthetic_fraud_features() -> dict[str, float]:
    """Generate a randomized but extreme-fraud-shaped feature dict.
    Each call returns a different vector so consecutive injections produce
    different scores — exercises the score histogram and band breakdown."""
    rng = np.random.default_rng()
    return {
        "log_qty":               float(rng.uniform(8.0, 10.0)),
        "log_quote_qty":         float(rng.uniform(15.0, 17.0)),
        "qty_dev_from_mean":     float(rng.uniform(80.0, 150.0)),
        "price_zscore":          float(rng.uniform(3.5, 5.5)),
        "freq_30s":              float(rng.uniform(15.0, 30.0)),
        "buyer_maker_ratio_30s": float(rng.uniform(0.0, 0.15)),
        "price_change_pct":      float(rng.uniform(0.04, 0.10)),
        "qty_to_median_ratio":   float(rng.uniform(8.0, 15.0)),
        "hour_sin":              float(rng.uniform(-1.0, 1.0)),
        "hour_cos":              float(rng.uniform(-1.0, 1.0)),
    }
```

### Click handler
```python
import time
import requests

API_BASE = "http://localhost:8000"

def _inject_fraud() -> None:
    feats = _synthetic_fraud_features()
    case_id = f"injected-{int(time.time() * 1000)}"
    try:
        r = requests.post(
            f"{API_BASE}/act",
            json={"features": {"case_id": case_id, "features": feats}},
            timeout=120,
        )
        r.raise_for_status()
        body = r.json()
        score = body.get("decision", {}).get("intelligent_score", 0.0)
        path = body.get("decision", {}).get("path", "?")
        st.success(f"Injected {case_id} — score={score:.4f} · path={path}")
    except requests.ConnectionError:
        st.error("API not reachable. Start it: `uvicorn src.api.main:app --port 8000`")
    except requests.HTTPError as e:
        st.error(f"API error {r.status_code}: {r.text[:200]}")
    except Exception as e:
        st.error(f"Inject failed: {e}")
    st.rerun()
```

### Button placement
```python
hdr_l, hdr_stop, hdr_inject = st.columns([6, 1.2, 1.2])
with hdr_l:
    st.markdown("# SRA Agentic Fraud-Risk Monitor")
    st.caption("The operational dashboard has 6 monitoring zones …")
with hdr_stop:
    st.button("Stop System", key="stop", use_container_width=True)
with hdr_inject:
    if st.button("🚨 Inject Fraud", key="inject", type="primary", use_container_width=True):
        _inject_fraud()
```

---

## Auto-refresh

Add to top of dashboard:
```python
from streamlit_autorefresh import st_autorefresh
st_autorefresh(interval=3000, key="dash-refresh")  # 3s
```

Add `streamlit-autorefresh` to `requirements.txt`.

---

## Styling — match the reference

Inject this CSS once at the very top of the script:

```python
st.markdown("""
<style>
.stApp { background: #0b0e17; }
.block-container {padding-top: 1rem; max-width: 1700px;}
h1, h2, h3, h4 { color: #e8eaed; }
div[data-testid="stMetric"] {
    background: #1a1f2e;
    border-radius: 8px;
    padding: 14px 16px;
}
div[data-testid="stMetricLabel"] { color: #9aa3b2; }
div[data-testid="stMetricValue"] { color: #61dafb; font-family: 'SF Mono', Menlo, monospace; }
.zone-card {
    background: #1a1f2e;
    border-radius: 10px;
    padding: 18px 22px;
    margin-bottom: 16px;
    min-height: 320px;
}
.zone-1 { border-top: 4px solid #f4a261; }
.zone-2 { border-top: 4px solid #2ecc71; }
.zone-3 { border-top: 4px solid #e76f51; }
.zone-4 { border-top: 4px solid #9b59b6; }
.zone-5 { border-top: 4px solid #3498db; }
.zone-6 { border-top: 4px solid #e74c3c; }
.zone-card h3 { margin-top: 0; font-size: 1.05rem; color: #e8eaed; }
.kv-line { font-family: 'SF Mono', Menlo, monospace; font-size: 0.92rem; color: #c8d0dc; }
.kv-key { color: #9aa3b2; }
.kv-num { color: #61dafb; }
.kv-good { color: #2ecc71; }
.kv-warn { color: #f4a261; }
.kv-bad  { color: #e74c3c; }
button[kind="primary"] { background: #e74c3c !important; }
</style>
""", unsafe_allow_html=True)
```

For Plotly charts, set `template="plotly_dark"` and `paper_bgcolor="#1a1f2e"`, `plot_bgcolor="#1a1f2e"`, `font_color="#c8d0dc"`.

### Zone wrapper helper
```python
from contextlib import contextmanager

@contextmanager
def zone_card(title: str, color_class: str):
    st.markdown(f'<div class="zone-card {color_class}"><h3>{title}</h3>', unsafe_allow_html=True)
    yield
    st.markdown('</div>', unsafe_allow_html=True)
```

Use `st.container()` + the markdown wrapper around it. Or render the whole zone content as markdown for simple key-value lines and only break out to `st.plotly_chart` / `st.bar_chart` when needed.

---

## Files to change

| File | Action |
|---|---|
| `src/dashboard/app.py` | Full rewrite |
| `requirements.txt` | Add `streamlit-autorefresh` (and `requests` if not already present) |

**No other files.** API, schemas, training, scoring all stay untouched.

---

## Verification plan

Run these in order — each must pass before moving on.

1. **Empty-state pass** — Wipe logs (`rm logs/*.jsonl`), start dashboard. All zones render with placeholders or zeros, no Python tracebacks.
2. **API up but no traffic** — Start `uvicorn src.api.main:app --port 8000`. Reload dashboard. Same as above; Zone 6 P95 latency now shows a real number.
3. **Single inject pass** — Click "Inject Fraud". Within 3s:
   - Zone 2 latest score updates to a non-zero value.
   - Zone 3 dispatch counts increase by 1.
   - Zone 4 cosine refreshes.
   - A success toast appears with the case_id.
4. **Multi-inject pass** — Click 10 times rapidly. Score histogram populates 2–3 bands. RAG aug rate moves if any case landed in the borderline window. No duplicate case_ids (timestamps make them unique).
5. **API down pass** — Stop the API (`Ctrl-C` uvicorn). Click button. Red error: "API not reachable. Start it: …". Dashboard remains functional.
6. **Retrain pass** — `curl -X POST localhost:8000/retrain`. Reload. Zone 1 retrain timestamp + Zone 6 retrain status update. Zone 5 AUC trend gains a point if the retrain completed.
7. **Visual pass** — Open the reference screenshot side-by-side with the running dashboard. Header buttons match. 3×2 grid matches. Top-border colors match. Dark theme is consistent across charts and metric cards.
8. **Streamlit run cleanly** — `streamlit run src/dashboard/app.py` should produce zero deprecation warnings and zero exceptions in the terminal during a 60s session including 5 inject clicks.

---

## Out of scope (do NOT do)

- Don't rewrite the frontend in HTML/JS. The reference is a static demo; we're matching its **look** in Streamlit.
- Don't make "Stop System" do anything real — visual no-op only (toggle a `st.session_state` flag, perhaps disable inject button while "stopped").
- Don't add new training pipelines or schema fields. Parse what's already in the logs.
- Don't change ReAct paths, scoring formula, drift detection, or the API.
- Don't add login/auth.
- Don't add WebSockets or async streaming — `streamlit-autorefresh` at 3s is sufficient for the demo.

---

## Quick-start for the executing agent

```bash
# 1. Install new dep
cd "/Users/davidhany/Downloads/Uni Material/intellgence project"
source .venv/bin/activate
pip install streamlit-autorefresh

# 2. Edit requirements.txt: add `streamlit-autorefresh`

# 3. Rewrite src/dashboard/app.py per spec above.

# 4. Make sure API is running:
uvicorn src.api.main:app --port 8000 --reload &

# 5. Launch dashboard:
streamlit run src/dashboard/app.py

# 6. Click "Inject Fraud" — verify all zones update.

# 7. Run pytest to confirm nothing else broke:
pytest tests/ -v
```

All 18 existing tests must still pass after the rewrite — they don't touch the dashboard, so this is a sanity check.
