"""Redesigned 6-zone dark dashboard — matches reference design.

Zones:
  1  Cluster Health      — ARIMA multipliers, gap sparkline, drift status
  2  Live Scoring Feed   — latest score (big), histogram, RAG aug rate
  3  Action Dispatch     — action counts by tier, human queue, auto rate
  4  SHAP Reliability    — cosine, uncertainty %, dominant features, alignment
  5  Outcome Tracking    — feedback sync rate, RAG size, AUC trend
  6  System Alerts       — drift signals, API latency, retrain status

Header: [Stop System]  [Inject Fraud 🚨]
"""
from __future__ import annotations

import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import json
import time
from contextlib import contextmanager
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from src.common.config import Paths, settings
from src.common.logging_utils import append_jsonl, read_jsonl
from src.common.schemas import FeedbackRecord
from src.live import arima_live
from src.train.cluster import FCM_N_CLUSTERS

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SRA Fraud-Risk Monitor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── autorefresh (3 s) ─────────────────────────────────────────────────────────
try:
    from streamlit_autorefresh import st_autorefresh
    st_autorefresh(interval=3000, key="dash-refresh")
except ImportError:
    pass  # falls back to manual refresh

API_BASE = "http://localhost:8765"

# ── CSS injection ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
.stApp { background: #0b0e17; }
.block-container { padding-top: 1rem; max-width: 1700px; }
h1, h2, h3, h4 { color: #e8eaed; }
p, li, label { color: #c8d0dc; }
div[data-testid="stMetric"] {
    background: #1a1f2e;
    border-radius: 8px;
    padding: 14px 16px;
}
div[data-testid="stMetricLabel"] > div { color: #9aa3b2 !important; font-size: 0.82rem; }
div[data-testid="stMetricValue"] > div { color: #61dafb !important; font-family: 'SF Mono', Menlo, monospace; }
div[data-testid="stMetricDelta"] { font-size: 0.78rem; }
.zone-card {
    background: #1a1f2e;
    border-radius: 10px;
    padding: 18px 22px 22px 22px;
    margin-bottom: 12px;
    min-height: 340px;
}
.zone-1 { border-top: 4px solid #f4a261; }
.zone-2 { border-top: 4px solid #2ecc71; }
.zone-3 { border-top: 4px solid #e76f51; }
.zone-4 { border-top: 4px solid #9b59b6; }
.zone-5 { border-top: 4px solid #3498db; }
.zone-6 { border-top: 4px solid #e74c3c; }
.zone-card h3 { margin-top: 0; font-size: 1.05rem; color: #e8eaed; letter-spacing: 0.02em; }
.kv { font-family: 'SF Mono', Menlo, monospace; font-size: 0.88rem; color: #c8d0dc; margin: 4px 0; }
.kv .key { color: #9aa3b2; }
.num  { color: #61dafb; }
.good { color: #2ecc71; }
.warn { color: #f4a261; }
.bad  { color: #e74c3c; }
.pill {
    display: inline-block; padding: 2px 8px; border-radius: 4px;
    font-family: 'SF Mono', Menlo, monospace; font-size: 0.82rem;
    margin: 2px 3px;
}
.pill-good { background: #1a3a2a; color: #2ecc71; }
.pill-warn { background: #3a2a1a; color: #f4a261; }
.pill-bad  { background: #3a1a1a; color: #e74c3c; }
.big-score {
    font-family: 'SF Mono', Menlo, monospace;
    font-size: 2.8rem;
    color: #61dafb;
    font-weight: 700;
    line-height: 1;
    margin: 8px 0;
}
.score-label { color: #9aa3b2; font-size: 0.78rem; letter-spacing: 0.08em; }
/* header buttons */
div[data-testid="stButton"] > button[kind="primary"] {
    background: #c0392b !important;
    color: white !important;
    border: none !important;
}
div[data-testid="stButton"] > button[kind="secondary"] {
    background: #2c3347 !important;
    color: #9aa3b2 !important;
    border: 1px solid #3d4a63 !important;
}
/* dataframe */
.stDataFrame { background: #1a1f2e; }
div[data-testid="stDataFrameResizable"] { background: #1a1f2e; }
</style>
""", unsafe_allow_html=True)


# ── data loaders ─────────────────────────────────────────────────────────────

def _load_decisions() -> pd.DataFrame:
    rows = read_jsonl(Paths.decisions_log, limit=500)
    if not rows:
        return pd.DataFrame()
    flat = []
    for r in rows:
        s = r.get("signals", {})
        flat.append({
            "case_id":    r.get("case_id"),
            "ts":         r.get("timestamp"),
            "path":       r.get("path"),
            "score":      r.get("intelligent_score"),
            "S":          s.get("severity"),
            "gap_svm":    s.get("gap_svm"),
            "mu":         s.get("mu_predicted"),
            "arima":      s.get("arima_multiplier"),
            "shap_cos":   s.get("shap_cosine"),
            "arima_trend": r.get("arima_trend"),
            "dispatch":   r.get("dispatch"),
            "human":      r.get("routed_to_human"),
            "rag_vote":   r.get("rag_vote"),
            "rationale":  r.get("rationale"),
        })
    return pd.DataFrame(flat)


def _load_actions() -> pd.DataFrame:
    rows = read_jsonl(Paths.actions_log, limit=500)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([{
        "ts":        r.get("timestamp"),
        "case_id":   r.get("case_id"),
        "tier":      r.get("severity_tier"),
        "subject":   r.get("subject"),
        "delivered": r.get("delivered"),
        "body":      r.get("body", ""),
        "recipients": ", ".join(r.get("recipients", [])),
    } for r in rows])


def _load_drift() -> pd.DataFrame:
    rows = read_jsonl(Paths.logs / "drift.jsonl", limit=50)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _load_feedback() -> pd.DataFrame:
    rows = read_jsonl(Paths.logs / "feedback.jsonl", limit=500)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _rag_meta() -> dict:
    try:
        return joblib.load(Paths.rag_meta)
    except Exception:
        return {}


# ── plotly dark helper ────────────────────────────────────────────────────────

_PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#1a1f2e",
    plot_bgcolor="#1a1f2e",
    font_color="#c8d0dc",
    margin=dict(l=8, r=8, t=8, b=8),
)


# ── zone card context manager ─────────────────────────────────────────────────

@contextmanager
def zone_card(title: str, css_class: str):
    # CSS hacks to style the Streamlit container natively
    colors = {
        "zone-1": "#f4a261",
        "zone-2": "#2ecc71",
        "zone-3": "#e76f51",
        "zone-4": "#9b59b6",
        "zone-5": "#3498db",
        "zone-6": "#e74c3c"
    }
    color = colors.get(css_class, "#ffffff")
    
    # Inject a hidden marker div and a <style> block that targets the *next* stVerticalBlock container
    st.markdown(f"""
        <div class="marker-{css_class}" style="display:none;"></div>
        <style>
        div.element-container:has(.marker-{css_class}) + div[data-testid="stVerticalBlock"] {{
            background: #1a1f2e;
            border-radius: 10px;
            padding: 18px 22px 22px 22px;
            margin-bottom: 12px;
            min-height: 340px;
            border-top: 4px solid {color};
        }}
        </style>
    """, unsafe_allow_html=True)
    
    with st.container():
        st.markdown(f'<h3 style="margin-top: 0; font-size: 1.05rem; color: #e8eaed; letter-spacing: 0.02em;">{title}</h3>', unsafe_allow_html=True)
        yield



# ── inject fraud ──────────────────────────────────────────────────────────────

def _synthetic_fraud_features() -> dict[str, float]:
    rng = np.random.default_rng()
    return {
        "log_qty":               float(rng.uniform(0.07, 0.10)),
        "log_quote_qty":         float(rng.uniform(7.5, 9.0)),
        "qty_dev_from_mean":     float(rng.uniform(11.0, 15.0)),
        "price_zscore":          float(rng.uniform(4.0, 5.5)),
        "freq_30s":              float(rng.uniform(61.0, 63.0)),
        "buyer_maker_ratio_30s": float(rng.uniform(0.9, 1.0)),
        "price_change_pct":      float(rng.uniform(0.00003, 0.00005)),
        "qty_to_median_ratio":   float(rng.uniform(1000.0, 1500.0)),
        "hour_sin":              float(rng.uniform(0.35, 0.45)),
        "hour_cos":              float(rng.uniform(-0.95, -0.85)),
    }


def _inject_fraud() -> None:
    if "inject_error" in st.session_state:
        del st.session_state["inject_error"]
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
        dec = body.get("decision", {})
        score = dec.get("intelligent_score", 0.0)
        path = dec.get("path", "?")
        path_map = {1:"DIRECT_DISPATCH",2:"SHAP_RECHECK",3:"RAG_TIE",
                    4:"RAG_ZERO_SUCCESS",5:"RAG_AGREES_ARIMA_RISING",
                    6:"ARIMA_OVERRIDES_RAG",7:"BELOW_MIN"}
        path_name = path_map.get(path, f"PATH_{path}")
        st.session_state["last_inject"] = {
            "case_id": case_id, "score": score, "path": path_name,
            "ts": datetime.now(timezone.utc).strftime("%H:%M:%S"),
        }
    except requests.ConnectionError:
        st.session_state["inject_error"] = "API not reachable. Start: `uvicorn src.api.main:app --port 8765`"
    except requests.HTTPError as exc:
        st.session_state["inject_error"] = f"API error {exc.response.status_code}"
    except Exception as exc:
        st.session_state["inject_error"] = f"Inject failed: {exc}"


# ── header ────────────────────────────────────────────────────────────────────

hdr_l, hdr_sub, hdr_stop, hdr_inject = st.columns([4, 3, 1.1, 1.3])
with hdr_l:
    st.markdown("## SRA Agentic Fraud-Risk Monitor")
with hdr_sub:
    st.markdown(
        "<p style='color:#9aa3b2;font-size:0.82rem;margin-top:14px;'>"
        "6 monitoring zones · each zone = one loop in the agentic system</p>",
        unsafe_allow_html=True,
    )
with hdr_stop:
    if st.button("Stop System", key="btn_stop", use_container_width=True):
        st.session_state["stopped"] = not st.session_state.get("stopped", False)
with hdr_inject:
    stopped = st.session_state.get("stopped", False)
    if st.button(
        "Inject Fraud 🚨",
        key="btn_inject",
        type="primary",
        use_container_width=True,
        disabled=stopped,
    ):
        _inject_fraud()
        st.rerun()

# show inject result banner
if "last_inject" in st.session_state:
    li = st.session_state["last_inject"]
    st.success(
        f"✓ Injected `{li['case_id']}` at {li['ts']} — "
        f"**score={li['score']:.4f}** · path=**{li['path']}**"
    )
if "inject_error" in st.session_state:
    st.error(st.session_state["inject_error"])

if stopped:
    st.warning("System paused — Inject Fraud disabled.")

st.markdown("---")

# ── load all data once ────────────────────────────────────────────────────────

decisions  = _load_decisions()
actions    = _load_actions()
drift_df   = _load_drift()
feedback   = _load_feedback()
rag_meta   = _rag_meta()

# ── top row: zones 1 / 2 / 3 ─────────────────────────────────────────────────

col1, col2, col3 = st.columns(3, gap="medium")

# ── Zone 1: Cluster Health ────────────────────────────────────────────────────
with col1:
    with zone_card("Zone 1 - Cluster Health", "zone-1"):

        # ARIMA multiplier pills
        arima_live._ensure_loaded()
        pills_html = ""
        for k in range(FCM_N_CLUSTERS):
            mult, trend = arima_live.forecast_multiplier(k)
            if mult > 1.05:
                cls, symbol = "pill-good", f"×{mult:.2f}"
            elif mult < 0.95:
                cls, symbol = "pill-bad",  f"×{mult:.2f}"
            else:
                cls, symbol = "pill-warn", f"×{mult:.2f}"
            pills_html += f'<span class="pill {cls}">C{k}:{symbol}</span>'
        st.markdown(
            f'<div class="kv"><span class="key">• ARIMA multiplier per cluster:</span><br>{pills_html}</div>',
            unsafe_allow_html=True,
        )

        # Gap sparkline
        gap_window = decisions["gap_svm"].dropna().tail(80).tolist() if not decisions.empty else []
        if gap_window:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=gap_window[-80:], mode="markers",
                marker=dict(color="#f4a261", size=6, opacity=0.8),
            ))
            fig.update_layout(**_PLOTLY_LAYOUT, height=80,
                              xaxis=dict(visible=False), yaxis=dict(visible=False, range=[0, 1]))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.markdown('<div class="kv"><span class="key">• Weekly Gap trend sparkline (last 80 gaps)</span></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="kv warn">• Gap window empty — send cases to /act</div>',
                        unsafe_allow_html=True)

        # Drift status
        # Compute drift status LIVE from recent gap_svm values
        gap_vals = decisions["gap_svm"].dropna() if not decisions.empty and "gap_svm" in decisions.columns else pd.Series(dtype=float)
        if len(gap_vals) >= 10:
            y = gap_vals.tail(80).values.astype(float)
            x = np.arange(len(y), dtype=float)
            x_mean, y_mean = x.mean(), y.mean()
            denom = ((x - x_mean) ** 2).sum()
            live_slope = float(((x - x_mean) * (y - y_mean)).sum() / denom) if denom > 0 else 0.0
            gap_mean = float(y.mean())

            # Signal 1: gap slope is declining
            s1 = live_slope <= settings.drift_gap_slope_threshold
            # Signal 2: gap mean is low (scores are compressed)
            s2 = gap_mean < 0.5

            if s1 and s2:
                drift_status = '<span class="bad">DRIFTING</span>'
            elif s1 or s2:
                drift_status = '<span class="warn">WATCH</span>'
            else:
                drift_status = '<span class="good">STABLE</span>'
            st.markdown(
                f'<div class="kv"><span class="key">  slope={live_slope:+.4f} · mean_gap={gap_mean:.2f}</span></div>',
                unsafe_allow_html=True,
            )
        else:
            drift_status = '<span style="color: #9aa3b2;">AWAITING DATA ({len(gap_vals)}/10)</span>'
        st.markdown(f'<div class="kv"><span class="key">• Drift status: </span>{drift_status}</div>',
                    unsafe_allow_html=True)

        # Last retrain
        retrain_rows = drift_df[drift_df.get("triggered_retrain", pd.Series(dtype=bool)) == True] \
            if not drift_df.empty and "triggered_retrain" in drift_df.columns else pd.DataFrame()
        if not retrain_rows.empty:
            last_retrain = retrain_rows.iloc[-1].get("timestamp", "—")
            if isinstance(last_retrain, str) and "T" in last_retrain:
                last_retrain = last_retrain.split("T")[-1][:8]
        else:
            try:
                mtime = Paths.svm.stat().st_mtime
                last_retrain = datetime.fromtimestamp(mtime).strftime("%H:%M:%S")
            except Exception:
                last_retrain = "—"
        st.markdown(
            f'<div class="kv"><span class="key">• Last retrain timestamp: </span>'
            f'<span class="num">{last_retrain}</span></div>',
            unsafe_allow_html=True,
        )


# ── Zone 2: Live Scoring Feed ─────────────────────────────────────────────────
with col2:
    with zone_card("Zone 2 - Live Scoring Feed", "zone-2"):

        # Latest score big number
        if not decisions.empty:
            latest_score = float(decisions["score"].dropna().iloc[-1])
            score_color = "#e74c3c" if latest_score >= settings.score_high else \
                          "#f4a261" if latest_score >= settings.score_low else "#2ecc71"
        else:
            latest_score = 0.0
            score_color = "#2ecc71"

        st.markdown(
            f'<div class="score-label">REAL-TIME SCORE STREAM (LATEST)</div>'
            f'<div class="big-score" style="color:{score_color}">{latest_score:.4f}</div>',
            unsafe_allow_html=True,
        )

        # Score histogram
        if not decisions.empty:
            scores = decisions["score"].dropna()
            b1 = int((scores < 0.10).sum())
            b2 = int(((scores >= 0.10) & (scores <= 0.35)).sum())
            b3 = int((scores > 0.35).sum())
            total = len(scores)
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=["<0.10", "0.10–0.35", ">0.35"],
                y=[b1, b2, b3],
                marker_color=["#2ecc71", "#f4a261", "#e74c3c"],
                text=[f"{b1}", f"{b2}", f"{b3}"],
                textposition="outside",
            ))
            fig.update_layout(**_PLOTLY_LAYOUT, height=160,
                              showlegend=False,
                              xaxis=dict(tickfont=dict(size=11)),
                              yaxis=dict(visible=False))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.markdown('<div class="kv"><span class="key">• Score distribution histogram by class</span></div>',
                        unsafe_allow_html=True)
            p1 = b1 / total * 100 if total else 0
            p2 = b2 / total * 100 if total else 0
            p3 = b3 / total * 100 if total else 0
            st.markdown(
                f'<div class="kv"><span class="key">• % in each band:</span> '
                f'<span class="num">&lt;0.10: {p1:.0f}%</span> │ '
                f'<span class="warn">0.10–0.35: {p2:.0f}%</span> │ '
                f'<span class="bad">&gt;0.35: {p3:.0f}%</span></div>',
                unsafe_allow_html=True,
            )
            # RAG aug rate
            rag_used = decisions["rag_vote"].notna().sum() if "rag_vote" in decisions.columns else 0
            rag_rate = rag_used / total * 100 if total else 0
            st.markdown(
                f'<div class="kv"><span class="key">• RAG augmentation rate: </span>'
                f'<span class="num">{rag_rate:.1f}%</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="kv warn">No decisions yet — click Inject Fraud to begin.</div>',
                        unsafe_allow_html=True)


# ── Zone 3: Action Dispatch ───────────────────────────────────────────────────
with col3:
    with zone_card("Zone 3 - Action Dispatch", "zone-3"):

        path_map = {
            1: "BLOCK", 2: "REVIEW", 3: "REVIEW", 4: "REVIEW",
            5: "APPROVE", 6: "REVIEW", 7: "LOG",
        }

        if not decisions.empty:
            # Count by action type
            decisions["action_type"] = decisions["path"].map(path_map).fillna("LOG")
            type_counts = decisions["action_type"].value_counts()
            fig = go.Figure()
            colors = {"BLOCK": "#e74c3c", "APPROVE": "#3498db",
                      "REVIEW": "#9b59b6", "LOG": "#7f8c8d", "OTP": "#f4a261"}
            for atype, cnt in type_counts.items():
                fig.add_trace(go.Bar(
                    x=[cnt], y=[atype], orientation="h",
                    marker_color=colors.get(atype, "#7f8c8d"),
                    name=atype, text=[str(cnt)], textposition="outside",
                ))
            fig.update_layout(**_PLOTLY_LAYOUT, height=180, showlegend=False,
                              xaxis=dict(visible=False), yaxis=dict(tickfont=dict(size=11)),
                              barmode="stack")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.markdown('<div class="kv"><span class="key">• Actions triggered in last 24h by type</span></div>',
                        unsafe_allow_html=True)

            # Human review queue
            human_cases = set(decisions[decisions["human"] == True]["case_id"].tolist())
            feedback_cases = set(feedback["case_id"].tolist()) if not feedback.empty else set()
            pending = len(human_cases - feedback_cases)
            pending_cls = "good" if pending == 0 else "warn"
            st.markdown(
                f'<div class="kv"><span class="key">• Human review queue size: </span>'
                f'<span class="{pending_cls}">{pending} pending</span></div>',
                unsafe_allow_html=True,
            )

            # Auto vs manual
            n_auto = int(decisions["dispatch"].sum()) if "dispatch" in decisions.columns else 0
            n_human = int(decisions["human"].sum()) if "human" in decisions.columns else 0
            total_d = len(decisions)
            auto_pct = n_auto / total_d * 100 if total_d else 0
            st.markdown(
                f'<div class="kv"><span class="key">• Autonomous vs Manual rate: </span>'
                f'<span class="num">{auto_pct:.1f}% Auto</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="kv warn">No actions yet — click Inject Fraud.</div>',
                        unsafe_allow_html=True)


st.markdown("")  # spacer

# ── bottom row: zones 4 / 5 / 6 ──────────────────────────────────────────────

col4, col5, col6 = st.columns(3, gap="medium")

# ── Zone 4: SHAP Reliability ──────────────────────────────────────────────────
with col4:
    with zone_card("Zone 4 - SHAP Reliability", "zone-4"):

        if not decisions.empty:
            cos_vals = decisions["shap_cos"].dropna()
            latest_cos = float(cos_vals.iloc[-1]) if len(cos_vals) else 0.0
            cos_cls = "good" if latest_cos >= settings.cosine_min else "bad"
            st.markdown(
                f'<div class="kv"><span class="key">• Cosine similarity (Latest): </span>'
                f'<span class="{cos_cls}">{latest_cos:.3f}</span></div>',
                unsafe_allow_html=True,
            )

            # % uncertain
            uncertain_pct = (cos_vals < settings.cosine_min).sum() / len(cos_vals) * 100
            unc_cls = "good" if uncertain_pct < 20 else "warn" if uncertain_pct < 60 else "bad"
            st.markdown(
                f'<div class="kv"><span class="key">'
                f'• % with cos &lt; {settings.cosine_min} (uncertain): </span>'
                f'<span class="{unc_cls}">{uncertain_pct:.1f}%</span></div>',
                unsafe_allow_html=True,
            )

            # Dominant SHAP feature from action body
            feat_counts: dict[str, int] = {}
            if not actions.empty:
                for body in actions["body"].dropna():
                    lines = body.split("\n")
                    in_block = False
                    for line in lines:
                        if "Top SHAP features" in line:
                            in_block = True
                            continue
                        if in_block and line.strip().startswith("---"):
                            break
                        if in_block and line.strip():
                            parts = line.strip().split()
                            if parts:
                                feat = parts[0]
                                feat_counts[feat] = feat_counts.get(feat, 0) + 1
            if feat_counts:
                total_feats = sum(feat_counts.values())
                top3 = sorted(feat_counts.items(), key=lambda x: x[1], reverse=True)[:3]
                feat_str = " │ ".join(
                    f'<span class="num">{n}</span>: {c/total_feats*100:.0f}%'
                    for n, c in top3
                )
                st.markdown(
                    f'<div class="kv"><span class="key">• Dominant SHAP feature distribution:</span><br>'
                    f'&nbsp;&nbsp;{feat_str}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown('<div class="kv"><span class="key">• Dominant SHAP feature: </span>'
                            '<span class="warn">no action data yet</span></div>',
                            unsafe_allow_html=True)

            # SHAP alignment check (last 100 vs prev 100)
            if len(cos_vals) >= 100:
                half = len(cos_vals) // 2
                recent_mean = cos_vals.iloc[half:].mean()
                prev_mean = cos_vals.iloc[:half].mean()
                delta = abs(recent_mean - prev_mean)
                if delta < 0.02:
                    align_cls, align_txt = "good", f"Aligned (Dev &lt; 2%)"
                elif delta < 0.05:
                    align_cls, align_txt = "warn", f"Drift ({delta*100:.1f}%)"
                else:
                    align_cls, align_txt = "bad", f"Diverging ({delta*100:.1f}%)"
                st.markdown(
                    f'<div class="kv"><span class="key">• SHAP vector cluster mean vs last-window: </span>'
                    f'<span class="{align_cls}">{align_txt}</span></div>',
                    unsafe_allow_html=True,
                )
            else:
                n_curr = len(cos_vals)
                st.markdown(
                    f'<div class="kv"><span class="key">• SHAP vector cluster mean vs last-window: </span>'
                    f'<span style="color: #9aa3b2;">Insufficient data (N={n_curr}/100)</span></div>',
                    unsafe_allow_html=True,
                )
                st.progress(n_curr / 100)
        else:
            st.markdown('<div class="kv warn">No scoring data yet.</div>', unsafe_allow_html=True)


# ── Zone 5: Outcome Tracking ──────────────────────────────────────────────────
with col5:
    with zone_card("Zone 5 - Outcome Tracking", "zone-5"):

        if not decisions.empty:
            total_d = len(decisions)
            # Outcome log rate
            if not feedback.empty:
                fb_cases = set(feedback["case_id"].tolist())
                dec_cases = set(decisions["case_id"].tolist())
                synced = len(dec_cases & fb_cases)
                sync_rate = synced / total_d * 100
            else:
                sync_rate = 0.0
            sync_cls = "good" if sync_rate >= 95 else "warn"
            sync_label = "(Synced)" if sync_rate >= 95 else "(Pending)"
            st.markdown(
                f'<div class="kv"><span class="key">• Outcome log rate: </span>'
                f'<span class="{sync_cls}">{sync_rate:.1f}% {sync_label}</span></div>',
                unsafe_allow_html=True,
            )

            # Response rate by action type
            if not feedback.empty and "case_id" in feedback.columns:
                fb_cases = set(feedback["case_id"].tolist())
                path_labels = {1:"BLOCK",2:"REVIEW",3:"REVIEW",4:"REVIEW",5:"APPROVE",6:"REVIEW",7:"LOG"}
                rate_parts = []
                for pnum, pname in [(1,"Block"), (5,"Approve"), (2,"Review"), (7,"Log")]:
                    group = decisions[decisions["path"] == pnum]
                    if len(group):
                        resp = sum(1 for cid in group["case_id"] if cid in fb_cases)
                        rate_parts.append(f"{pname}: {resp/len(group)*100:.0f}%")
                    if len(rate_parts) >= 2:
                        break
                if rate_parts:
                    st.markdown(
                        f'<div class="kv"><span class="key">• Response rate by action type: </span>'
                        f'<span class="num">{" │ ".join(rate_parts)}</span></div>',
                        unsafe_allow_html=True,
                    )

            # RAG index size
            rag_size = rag_meta.get("labels", np.array([])).shape[0] if "labels" in rag_meta else 0
            st.markdown(
                f'<div class="kv"><span class="key">• RAG index size: </span>'
                f'<span class="num">{rag_size:,} vectors</span></div>',
                unsafe_allow_html=True,
            )

            # Model AUC trend (accuracy_after from drift retrain events)
            try:
                with open(Paths.artifacts / "svm_cv_baseline.json", "r") as f:
                    baseline_acc = json.load(f).get("cv_accuracy", 0.85)
            except Exception:
                baseline_acc = 0.85

            y_vals = [baseline_acc]
            if not drift_df.empty and "triggered_retrain" in drift_df.columns:
                retrain_ev = drift_df[drift_df["triggered_retrain"] == True].dropna(subset=["accuracy_after"] if "accuracy_after" in drift_df.columns else [])
                if "accuracy_after" in drift_df.columns and len(retrain_ev) > 0:
                    y_vals.extend(retrain_ev["accuracy_after"].tolist())

            fig = go.Figure()
            fig.add_hline(y=baseline_acc, line_dash="dash", line_color="#9aa3b2", annotation_text="CV Baseline")
            fig.add_trace(go.Scatter(
                y=y_vals,
                mode="lines+markers",
                line=dict(color="#3498db", width=2),
                marker=dict(size=6),
            ))
            fig.update_layout(**_PLOTLY_LAYOUT, height=120,
                              xaxis=dict(visible=False),
                              yaxis=dict(tickfont=dict(size=9), range=[min(0.8, min(y_vals)-0.05), max(1.0, max(y_vals)+0.05)]))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.markdown('<div class="kv"><span class="key">• Model AUC trend since last retrains</span></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="kv warn">No decisions yet.</div>', unsafe_allow_html=True)

            # Still show RAG index size even with no decisions
            rag_size = rag_meta.get("labels", np.array([])).shape[0] if "labels" in rag_meta else 0
            st.markdown(
                f'<div class="kv"><span class="key">• RAG index size: </span>'
                f'<span class="num">{rag_size:,} vectors</span></div>',
                unsafe_allow_html=True,
            )


# ── Zone 6: System Alerts ─────────────────────────────────────────────────────
with col6:
    with zone_card("Zone 6 - System Alerts", "zone-6"):

        # Drift alerts
        if not drift_df.empty:
            last_drift = drift_df.iloc[-1]
            s1 = bool(last_drift.get("signal_1_fired", False))
            s2 = bool(last_drift.get("signal_2_fired", False))
            if s1 or s2:
                fired = []
                if s1: fired.append(f"signal_1 (slope={last_drift.get('gap_slope',0):.4f})")
                if s2: fired.append(f"signal_2 (shift={last_drift.get('centroid_shift',0):.4f})")
                alerts_html = f'<span class="bad">{", ".join(fired)}</span>'
            else:
                alerts_html = '<span class="good">None</span>'
        else:
            alerts_html = '<span class="good">None</span>'
        st.markdown(
            f'<div class="kv"><span class="key">• Active drift alerts: </span>{alerts_html}</div>',
            unsafe_allow_html=True,
        )

        # API P95 latency (cached 30s in session_state)
        now_ts = time.time()
        if "api_p95" not in st.session_state or now_ts - st.session_state.get("api_p95_ts", 0) > 30:
            latencies = []
            for _ in range(5):
                t0 = time.time()
                try:
                    requests.get(f"{API_BASE}/health", timeout=2)
                    latencies.append((time.time() - t0) * 1000)
                except Exception:
                    latencies.append(9999.0)
            st.session_state["api_p95"] = float(np.percentile(latencies, 95))
            st.session_state["api_p95_ts"] = now_ts
        p95 = st.session_state["api_p95"]
        p95_cls = "good" if p95 < 100 else "warn" if p95 < 500 else "bad"
        p95_str = f"{p95:.0f} ms" if p95 < 9000 else "unreachable"
        st.markdown(
            f'<div class="kv"><span class="key">• API response time P95: </span>'
            f'<span class="{p95_cls}">{p95_str}</span></div>',
            unsafe_allow_html=True,
        )

        # SHAP queue depth (inflight: decisions without action log entry)
        if not decisions.empty and not actions.empty:
            dec_ids = set(decisions["case_id"])
            act_ids = set(actions["case_id"])
            queue_depth = len(dec_ids - act_ids)
        else:
            queue_depth = 0
        q_cls = "good" if queue_depth == 0 else "warn"
        st.markdown(
            f'<div class="kv"><span class="key">• SHAP computation queue depth: </span>'
            f'<span class="{q_cls}">{queue_depth} items</span></div>',
            unsafe_allow_html=True,
        )

        # Retrain job status
        if not drift_df.empty and "triggered_retrain" in drift_df.columns:
            retrain_rows = drift_df[drift_df["triggered_retrain"] == True]
            if not retrain_rows.empty:
                last_r = retrain_rows.iloc[-1]
                if last_r.get("rolled_back", False):
                    status_cls, status_txt = "bad", "ROLLED_BACK"
                else:
                    status_cls, status_txt = "good", "DONE"
            else:
                status_cls, status_txt = "warn", "IDLE"
        else:
            status_cls, status_txt = "warn", "IDLE"
        st.markdown(
            f'<div class="kv"><span class="key">• Retrain job status: </span>'
            f'<span class="{status_cls}">{status_txt}</span></div>',
            unsafe_allow_html=True,
        )

        # Live decision table (last 5)
        if not decisions.empty:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="kv"><span class="key">Recent decisions (last 5):</span></div>',
                        unsafe_allow_html=True)
            recent = decisions[["case_id", "score", "path", "dispatch"]].tail(5).copy()
            recent["score"] = recent["score"].map(lambda x: f"{x:.4f}" if pd.notna(x) else "—")
            st.dataframe(recent, use_container_width=True, hide_index=True, height=180)


# ── footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='color:#4a5568;font-size:0.75rem;text-align:center;'>"
    "Backend: FastAPI + Python · "
    "ML layer: scikit-learn (SVM), shap, faiss-cpu · "
    "Formula: <code>Score = S × Gap(SVM) × μ(predicted) × ARIMA × SHAP</code> · "
    f"Last render: {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}"
    "</div>",
    unsafe_allow_html=True,
)
