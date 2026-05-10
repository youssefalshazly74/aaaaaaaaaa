# Issues To Solve

Findings from live testing on 2026-05-10. Covers both backend (API/ML) and frontend (dashboard UI).

---

## BACKEND ISSUES

---

### B1 — CRITICAL: ARIMA multiplier always 0.5 → Intelligent Score collapses to near-zero → emails never dispatch

**Symptom:** Every cluster returns `arima_multiplier = 0.5` (the minimum clip). The intelligent score
formula is `S × Gap × μ × ARIMA × SHAP`, so with ARIMA = 0.5 the maximum achievable score is
~0.039, which is below `SCORE_MIN = 0.05`. No case ever gets dispatched.

**Root cause:** The ARIMA models were trained when BTC price was ~$2,357. Today BTC is ~$81,000.
`forecast_multiplier()` divides the ARIMA forecast (~14) by the saved baseline (~2,357) → ratio =
0.006 → clipped to 0.5. The artifacts are stale relative to current market data.

**Fix:** Retrain all models on current data (175,500 rows already in `data/raw/`):
```bash
source .venv/bin/activate
python -m src.train.run_all
```

---

### B2 — CRITICAL: FCM membership always uniform (μ ≈ 0.25 for all clusters) → score permanently dampened

**Symptom:** `mu_predicted` is 0.25 for every input, for every cluster. The score is dampened by a
factor of 0.25 regardless of how anomalous the trade is.

**Root cause:** After scaling with the saved scaler, live inputs are ~22,867 units away from all
centroids. At that distance FCM membership becomes exactly uniform. The scaler was fit on old
data — current market data has a completely different scale.

**Fix:** Same as B1 — `python -m src.train.run_all` refits the scaler and re-clusters using
current data. Both B1 and B2 share the same root cause (stale artifacts) and the same fix.

---

### B3 — MODERATE: Emails never delivered — two separate sub-issues

#### B3a — SendGrid sender not verified (403 error)
**Symptom:** Every email attempt returns HTTP 403 from SendGrid.

**Root cause:** `david1hany@gmail.com` has not been verified as a Sender Identity in the SendGrid
dashboard. SendGrid rejects mail from unverified senders.

**Fix:** Log into sendgrid.com → Settings → Sender Authentication → Single Sender Verification →
verify `david1hany@gmail.com`.

#### B3b — macOS SSL certificate error in SendGrid SDK
**Symptom:** The SendGrid Python SDK throws `CERTIFICATE_VERIFY_FAILED: self-signed certificate
in certificate chain` on macOS Python 3.12. Note: the `requests` library works fine — this is
only the SDK's use of `urllib`.

**Fix (one command):**
```bash
/Applications/Python\ 3.12/Install\ Certificates.command
```
Or swap the SDK call in `src/live/action.py:111-124` with a `requests`-based sender:
```python
import requests as _req

def _send_via_sendgrid(recipients, subject, body):
    if not settings.sendgrid_api_key:
        return False, "SENDGRID_API_KEY missing"
    try:
        resp = _req.post(
            "https://api.sendgrid.com/v3/mail/send",
            headers={"Authorization": f"Bearer {settings.sendgrid_api_key}"},
            json={
                "personalizations": [{"to": [{"email": r} for r in recipients]}],
                "from": {"email": settings.email_from},
                "subject": subject,
                "content": [{"type": "text/plain", "value": body}],
            },
            timeout=15,
        )
        resp.raise_for_status()
        return True, None
    except Exception as e:
        return False, str(e)
```

---

## DASHBOARD (UI) ISSUES

---

### U1 — CRITICAL: Zone chart boxes are empty / all content renders outside the card

**Symptom:** Zones 1, 2, 3, 4, and 5 each have a large blank dark box at the top. The Plotly
charts and text content appear below the box, not inside it.

**Root cause:** The `zone_card()` context manager in `src/dashboard/app.py:203-207` wraps content
with raw HTML `<div>` tags via `st.markdown()`. Streamlit flushes `st.plotly_chart()` widgets
outside any HTML context manager, so the closing `</div>` fires before the charts render —
leaving the card box empty and the charts orphaned below it.

**Fix:** Replace the raw HTML context manager with `st.container()`, which Streamlit natively
supports. Apply the colored border styling with a `st.markdown()` call immediately before the
`with st.container()` block.

---

### U2 — CRITICAL: "Inject Fraud" button is silently broken — wrong API port

**Symptom:** Clicking "Inject Fraud" does nothing. No success banner, no error message, page just
refreshes blank.

**Root cause:** `src/dashboard/app.py:54` hardcodes:
```python
API_BASE = "http://localhost:8000"
```
The API server runs on port **8765**. Every `requests.post(f"{API_BASE}/act", ...)` call throws
`ConnectionError`, which is caught and stored in `st.session_state["inject_error"]` — but the
`st.rerun()` on line 282 wipes the session state before the error can be displayed.

**Fix:** Change line 54 to:
```python
API_BASE = "http://localhost:8765"
```

---

### U3 — MODERATE: Zone 6 — "API response time P95: unreachable" always shown in red

**Symptom:** Zone 6 permanently shows `API response time P95: unreachable` in red.

**Root cause:** Same as U2 — Zone 6 pings `http://localhost:8000/health` which doesn't exist.

**Fix:** Fixed automatically by the port fix in U2.

---

### U4 — MODERATE: Zone 1 gap sparkline always missing

**Symptom:** Zone 1 always shows `Gap window empty — send cases to /act` in orange, even after
cases have been processed.

**Root cause:** The dashboard reads `arima_live.gap_window_snapshot()` which returns the
in-memory `_gap_window` deque. That deque only gets populated inside the **API server process**.
The dashboard runs in a separate process — its copy of `_gap_window` is always empty.

**Fix:** Read gap values from the decisions log instead of in-process memory. Replace:
```python
gap_window = arima_live.gap_window_snapshot()
```
with:
```python
gap_window = decisions["gap_svm"].dropna().tail(80).tolist() if not decisions.empty else []
```

---

### U5 — MINOR: Zone 5 — "Model AUC trend" chart renders with no useful data

**Symptom:** The AUC trend chart shows a flat line with no axis labels. It only populates when
`triggered_retrain == True` AND `accuracy_after` is not null in drift logs — but all current
retrain events have `accuracy_after: null`.

**Fix:** Fall back to the saved SVM cross-validation baseline from
`artifacts/svm_cv_baseline.json` as a static reference point so the chart always shows something
meaningful. Add a horizontal reference line at the baseline accuracy.

---

### U6 — MINOR: Zone 4 — "SHAP vector cluster mean vs last-window: Diverging" is a false alarm at low sample counts

**Symptom:** Zone 4 shows `Diverging (17.1%)` in red. This fires when fewer than ~100 decisions
exist — the half-split (23 vs 23) produces noisy means that vary >5%.

**Fix:** Gate the divergence check on a minimum sample count. Only compute and display the
alignment check when `len(cos_vals) >= 100`, otherwise show `Insufficient data`.

---

## FIX PRIORITY ORDER

| # | Issue | File | Effort |
|---|-------|------|--------|
| 1 | B1 + B2 — Retrain stale artifacts | run `python -m src.train.run_all` | ~5 min |
| 2 | U2 + U3 — Wrong API port | `src/dashboard/app.py:54` | 1 line |
| 3 | U1 — Empty zone card boxes | `src/dashboard/app.py:203-207` | ~15 min |
| 4 | U4 — Gap sparkline always empty | `src/dashboard/app.py:333` | 1 line |
| 5 | B3a — Verify SendGrid sender | SendGrid dashboard (browser) | ~5 min |
| 6 | B3b — macOS SSL in SDK | `src/live/action.py:111-124` | ~10 min |
| 7 | U5 — AUC chart no data | `src/dashboard/app.py:643-663` | ~10 min |
| 8 | U6 — False diverging alert | `src/dashboard/app.py:570-585` | ~5 min |
