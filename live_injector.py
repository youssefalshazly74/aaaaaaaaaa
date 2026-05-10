"""Continuously inject synthetic fraud cases every few seconds so the dashboard shows live updates."""
import time
import numpy as np
import requests

API = "http://127.0.0.1:8765/act"
rng = np.random.default_rng()

def random_features():
    return {
        "log_qty":              float(rng.uniform(0.07, 0.10)),
        "log_quote_qty":        float(rng.uniform(7.5, 9.0)),
        "qty_dev_from_mean":    float(rng.uniform(11.0, 15.0)),
        "price_zscore":         float(rng.uniform(4.0, 5.5)),
        "freq_30s":             float(rng.uniform(61.0, 63.0)),
        "buyer_maker_ratio_30s":float(rng.uniform(0.9, 1.0)),
        "price_change_pct":     float(rng.uniform(0.00003, 0.00005)),
        "qty_to_median_ratio":  float(rng.uniform(1000.0, 1500.0)),
        "hour_sin":             float(rng.uniform(0.35, 0.45)),
        "hour_cos":             float(rng.uniform(-0.95, -0.85)),
    }

print("Live injector started. Press Ctrl+C to stop.")
print("Watch your dashboard at http://localhost:8501\n")

count = 0
while True:
    case_id = f"live-{int(time.time()*1000)}"
    try:
        r = requests.post(API, json={"features": {"case_id": case_id, "features": random_features()}}, timeout=30)
        body = r.json()
        dec = body.get("decision", {})
        score = dec.get("intelligent_score", 0)
        path = dec.get("path", "?")
        count += 1
        print(f"[{count}] {case_id}  score={score:.4f}  path={path}")
    except Exception as e:
        print(f"[!] Error: {e}")
    time.sleep(3)
