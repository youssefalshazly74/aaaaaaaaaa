# Agentic Fraud/Risk Detection — Sense-Reason-Act (SRA) Pipeline

University final project for *Intelligent Systems & Business Analytics*.

A fully autonomous agentic AI system that ingests live financial trade data, classifies transaction risk, explains its decisions, forecasts trend drift, dispatches adaptive email alerts, and retrains itself when it detects degradation.

## Architecture

Two cleanly separated cycles:

- **Offline training cycle:** scrape → DBSCAN → FCM → SVM(RBF) → SHAP cluster means → FAISS RAG index → ARIMA baseline.
- **Live prediction cycle:** ingest → SVM + SHAP ∥ ARIMA → 5-signal Intelligent Score → 7-path ReAct loop → adaptive email + audit log → drift detector → outer retrain loop.

See `can-you-see-the-linked-cake.md` for the full design plan.

## Quick start

```bash
# 1. install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. configure (copy and edit)
cp .env.example .env

# 3. collect initial training data (runs scraper for ~10 minutes)
python -m src.ingest.scraper --bootstrap

# 4. run full offline training pipeline
python -m src.train.run_all

# 5. start API
uvicorn src.api.main:app --reload --port 8000

# 6. start dashboard (in another terminal)
streamlit run src/dashboard/app.py

# 7. start live scraper (in another terminal)
python -m src.ingest.scraper --live
```

## Project layout

```
src/
  ingest/      Step 1: live web scraping (Binance public REST) + featurization
  train/       Offline cycle: DBSCAN, FCM, SVM, SHAP, RAG, ARIMA
  live/        Live cycle: scoring, ReAct engine, RAG query, drift, action
  api/         FastAPI: one endpoint per loop layer
  dashboard/   Streamlit: 6 monitoring zones
  common/      Config + pydantic schemas
artifacts/     Saved models (joblib, .npy, faiss)
data/          Raw scraped data + processed features + live buffer
logs/          decisions.jsonl (every ReAct path) + actions.jsonl (every email)
tests/         Pytest fixtures including all 7 ReAct paths
```

## Verification

```bash
pytest tests/                    # unit tests, includes 7-path ReAct fixtures
python -m src.train.run_all      # full offline cycle, writes artifacts/
curl -X POST localhost:8000/act -d @tests/fixtures/path_1.json   # demo a path
```
