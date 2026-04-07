"""
dashboard.py
============
DC Microgrid TCN Dual Anomaly Prediction Dashboard
Predicts OVERVOLTAGE and OVERCURRENT anomalies 30 SECONDS BEFORE they happen.

Run with:
    streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import time
import sys
import os

# ── Page config (MUST be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="⚡ TCN Dual Anomaly Prediction",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Import sensor_reader ───────────────────────────────────────────────────────
try:
    from sensor_reader import (
        read_voltage, read_current, get_timestamp,
        predict_anomaly, forecast_future_voltage, forecast_future_current,
        get_load_status, load_dataset,
        VOLTAGE_WARNING, VOLTAGE_CRITICAL,
        CURRENT_WARNING, CURRENT_CRITICAL,
        VOLTAGE_RATE_WARN, VOLTAGE_RATE_CRIT,
        CURRENT_RATE_WARN, CURRENT_RATE_CRIT,
        PREDICTION_HORIZON, SEQUENCE_LENGTH,
    )
    SENSOR_OK = True
except ImportError:
    st.error("⚠️  sensor_reader.py not found. Please place it in the same directory.")
    st.stop()

# ─── Dark-mode CSS ────────────────────────────────────────────────────────────
DARK_CSS = """
<style>
/* ── Base ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #0a0e1a !important;
    color: #e2e8f0 !important;
    font-family: 'Segoe UI', 'JetBrains Mono', monospace;
}
[data-testid="stSidebar"] {
    background-color: #0f1629 !important;
    border-right: 1px solid #1e2d4a;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #111827 0%, #1a2540 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 16px !important;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
}
[data-testid="stMetricLabel"] { color: #94a3b8 !important; font-size: 0.75rem; }
[data-testid="stMetricValue"] { color: #f1f5f9 !important; font-size: 1.6rem !important; font-weight: 700; }
[data-testid="stMetricDelta"] { font-size: 0.8rem !important; }

/* ── Fault banner ── */
.fault-banner {
    border-radius: 14px;
    padding: 20px 28px;
    margin: 16px 0;
    text-align: center;
    font-size: 1.35rem;
    font-weight: 800;
    letter-spacing: 1px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.5);
    animation: pulse 2s infinite;
}
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.85} }

.fault-normal   { background: linear-gradient(135deg,#064e3b,#065f46); border:2px solid #10b981; color:#6ee7b7; }
.fault-overcurr { background: linear-gradient(135deg,#451a03,#78350f); border:2px solid #f59e0b; color:#fde68a; }
.fault-overvolt { background: linear-gradient(135deg,#450a0a,#7f1d1d); border:2px solid #ef4444; color:#fca5a5; }
.fault-both     { background: linear-gradient(135deg,#2d1458,#4c1d95); border:2px solid #a855f7; color:#e9d5ff; }

/* ── Countdown boxes ── */
.countdown-box {
    border-radius: 12px;
    padding: 18px;
    text-align: center;
    margin: 8px 0;
    box-shadow: 0 4px 16px rgba(0,0,0,0.4);
}
.cd-green  { background:#052e16; border:2px solid #22c55e; }
.cd-yellow { background:#422006; border:2px solid #eab308; }
.cd-orange { background:#431407; border:2px solid #f97316; }
.cd-red    { background:#450a0a; border:2px solid #ef4444; animation: pulse 1s infinite; }
.cd-grey   { background:#1e293b; border:2px solid #475569; }

.cd-value  { font-size:2.8rem; font-weight:900; line-height:1; }
.cd-label  { font-size:0.75rem; color:#94a3b8; margin-top:4px; }

/* ── Rate-of-change indicators ── */
.rate-card {
    background: linear-gradient(135deg,#111827,#1a2540);
    border:1px solid #1e3a5f;
    border-radius:12px;
    padding:18px;
    text-align:center;
    box-shadow:0 4px 16px rgba(0,0,0,0.4);
}
.rate-ok   { border-color:#22c55e; }
.rate-warn { border-color:#eab308; }
.rate-crit { border-color:#ef4444; }
.rate-value { font-size:2rem; font-weight:700; }
.rate-arrow-up   { color:#ef4444; }
.rate-arrow-down { color:#22c55e; }
.rate-arrow-flat { color:#94a3b8; }

/* ── Load status ── */
.load-card {
    border-radius:10px;
    padding:14px 18px;
    text-align:center;
    font-weight:700;
    font-size:1rem;
    margin:4px 0;
}
.load-on  { background:#052e16; border:2px solid #22c55e; color:#6ee7b7; }
.load-off { background:#450a0a; border:2px solid #ef4444; color:#fca5a5; }

/* ── Recommendation boxes ── */
.rec-box {
    border-radius:12px;
    padding:16px 20px;
    margin:8px 0;
    font-size:0.9rem;
    line-height:1.6;
    box-shadow:0 4px 16px rgba(0,0,0,0.3);
}
.rec-voltage  { background:#1c0505; border-left:4px solid #ef4444; }
.rec-current  { background:#1c0f00; border-left:4px solid #f97316; }
.rec-normal   { background:#051c0f; border-left:4px solid #22c55e; }

/* ── Section headers ── */
.section-header {
    font-size:1.05rem;
    font-weight:700;
    color:#60a5fa;
    letter-spacing:2px;
    text-transform:uppercase;
    margin:20px 0 10px;
    padding-bottom:6px;
    border-bottom:1px solid #1e3a5f;
}

/* ── Probability badge ── */
.prob-badge {
    display:inline-block;
    padding:3px 10px;
    border-radius:20px;
    font-weight:700;
    font-size:0.8rem;
}

/* ── Divider ── */
hr { border-color:#1e3a5f !important; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background:#0f1629 !important;
    border:1px solid #1e3a5f !important;
    border-radius:10px !important;
}

/* ── Tabs ── */
[data-testid="stTab"] { color:#94a3b8 !important; }
[aria-selected="true"] { color:#60a5fa !important; border-bottom-color:#60a5fa !important; }

/* ── scrollbar ── */
::-webkit-scrollbar { width:6px; height:6px; }
::-webkit-scrollbar-track { background:#0a0e1a; }
::-webkit-scrollbar-thumb { background:#1e3a5f; border-radius:3px; }
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)

# ─── Plotly dark template ──────────────────────────────────────────────────────
PLOTLY_DARK = {
    "paper_bgcolor": "#0f1629",
    "plot_bgcolor":  "#0a0e1a",
    "font":          {"color": "#e2e8f0", "family": "Segoe UI, monospace"},
    "xaxis":         {"gridcolor": "#1e2d4a", "zerolinecolor": "#1e2d4a"},
    "yaxis":         {"gridcolor": "#1e2d4a", "zerolinecolor": "#1e2d4a"},
}

# ─── State initialization ─────────────────────────────────────────────────────
MAX_HISTORY = 300   # rows kept in session history

def _init_state():
    defaults = {
        "history":         pd.DataFrame(columns=[
            "timestamp","voltage","current","power",
            "voltage_rate","current_rate",
            "voltage_mean_60s","current_mean_60s",
            "voltage_std_60s","current_std_60s",
            "v_prob","i_prob","fault_type","fault_type_int",
            "tte_voltage","tte_current",
        ]),
        "dataset":         None,
        "dataset_idx":     0,
        "use_dataset":     False,
        "run":             True,
        "refresh_rate":    1,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ TCN Prediction Controls")
    st.markdown("---")

    # Run / Pause
    run_col1, run_col2 = st.columns(2)
    with run_col1:
        if st.button("▶ Run", use_container_width=True):
            st.session_state["run"] = True
    with run_col2:
        if st.button("⏸ Pause", use_container_width=True):
            st.session_state["run"] = False

    status_badge = "🟢 RUNNING" if st.session_state["run"] else "🔴 PAUSED"
    st.markdown(f"**Status:** {status_badge}")
    st.markdown("---")

    # Refresh rate
    st.session_state["refresh_rate"] = st.slider(
        "Refresh rate (s)", min_value=0.5, max_value=5.0,
        value=st.session_state["refresh_rate"], step=0.5
    )

    st.markdown("---")
    st.markdown("### 📂 Dataset Replay Mode")
    uploaded = st.file_uploader("Upload CSV dataset", type=["csv"])
    if uploaded is not None:
        try:
            df_upload = pd.read_csv(uploaded, parse_dates=["timestamp"])
            st.session_state["dataset"]     = df_upload
            st.session_state["dataset_idx"] = 0
            st.session_state["use_dataset"] = True
            st.success(f"Loaded {len(df_upload):,} rows")
        except Exception as e:
            st.error(f"Error loading file: {e}")

    if st.session_state["use_dataset"] and st.session_state["dataset"] is not None:
        if st.button("🔄 Reset Replay", use_container_width=True):
            st.session_state["dataset_idx"] = 0
            st.session_state["history"]     = st.session_state["history"].iloc[0:0]
        st.info(f"Row {st.session_state['dataset_idx']} / {len(st.session_state['dataset'])}")
    else:
        if st.button("🔁 Switch to Simulation", use_container_width=True):
            st.session_state["use_dataset"] = False

    st.markdown("---")
    st.markdown("### ⚙️ Thresholds Reference")
    st.markdown(f"""
| | Warning | Critical |
|---|---|---|
| Voltage | {VOLTAGE_WARNING}V | {VOLTAGE_CRITICAL}V |
| Current | {CURRENT_WARNING}A | {CURRENT_CRITICAL}A |
| dV/dt | {VOLTAGE_RATE_WARN} V/s | {VOLTAGE_RATE_CRIT} V/s |
| dI/dt | {CURRENT_RATE_WARN} A/s | {CURRENT_RATE_CRIT} A/s |
""")

    st.markdown("---")
    st.markdown("### 📋 Fault Types")
    st.markdown("""
- 🟢 **0** — NORMAL
- 🟡 **1** — OVERCURRENT
- 🟠 **2** — OVERVOLTAGE
- 🔴 **3** — BOTH
""")
    st.markdown("---")
    st.caption("TCN Prediction Horizon: **30 seconds**")
    st.caption(f"Sequence Length: **{SEQUENCE_LENGTH}s**")


# ─── Data acquisition ──────────────────────────────────────────────────────────

def _acquire_datapoint() -> dict:
    """Get the next voltage/current reading (from dataset or simulation)."""
    if st.session_state["use_dataset"] and st.session_state["dataset"] is not None:
        df   = st.session_state["dataset"]
        idx  = st.session_state["dataset_idx"]
        if idx >= len(df):
            st.session_state["dataset_idx"] = 0
            idx = 0
        row = df.iloc[idx]
        st.session_state["dataset_idx"] = idx + 1
        return {
            "timestamp":       pd.Timestamp(row.get("timestamp", datetime.now())),
            "voltage":         float(row.get("voltage", 48.0)),
            "current":         float(row.get("current", 60.0)),
            "power":           float(row.get("power", row.get("voltage",48)*row.get("current",60))),
            "voltage_rate":    float(row.get("voltage_rate", 0.0)),
            "current_rate":    float(row.get("current_rate", 0.0)),
            "voltage_mean_60s":float(row.get("voltage_mean_60s", 48.0)),
            "current_mean_60s":float(row.get("current_mean_60s", 60.0)),
            "voltage_std_60s": float(row.get("voltage_std_60s", 0.1)),
            "current_std_60s": float(row.get("current_std_60s", 0.5)),
        }
    else:
        v = read_voltage()
        i = read_current()
        return {
            "timestamp":       get_timestamp(),
            "voltage":         v,
            "current":         i,
            "power":           round(v * i, 2),
            "voltage_rate":    0.0,
            "current_rate":    0.0,
            "voltage_mean_60s":v,
            "current_mean_60s":i,
            "voltage_std_60s": 0.0,
            "current_std_60s": 0.0,
        }


def _update_history(dp: dict, prediction: dict):
    """Append a new row to session_state history."""
    new_row = {
        **dp,
        "v_prob":       prediction["voltage_probability"],
        "i_prob":       prediction["current_probability"],
        "fault_type":   prediction["fault_type"],
        "fault_type_int": prediction["fault_type_int"],
        "tte_voltage":  prediction["time_to_overvoltage"],
        "tte_current":  prediction["time_to_overcurrent"],
    }
    hist = st.session_state["history"]
    new_df = pd.DataFrame([new_row])
    hist = pd.concat([hist, new_df], ignore_index=True).tail(MAX_HISTORY)
    st.session_state["history"] = hist


# ─── Colour helpers ───────────────────────────────────────────────────────────

def _v_color(v: float) -> str:
    if v > VOLTAGE_CRITICAL: return "#ef4444"
    if v > VOLTAGE_WARNING:  return "#f97316"
    return "#22c55e"

def _i_color(i: float) -> str:
    if i > CURRENT_CRITICAL: return "#ef4444"
    if i > CURRENT_WARNING:  return "#f59e0b"
    return "#22c55e"

def _prob_color(p: float) -> str:
    if p >= 0.8:  return "#ef4444"
    if p >= 0.5:  return "#f97316"
    if p >= 0.3:  return "#f59e0b"
    return "#22c55e"

def _tte_class(t: int) -> str:
    if t <= 0:   return "cd-grey"
    if t < 5:    return "cd-red"
    if t < 15:   return "cd-orange"
    if t < 30:   return "cd-yellow"
    return "cd-green"

def _fault_class(ft: str) -> str:
    return {
        "NORMAL":       "fault-normal",
        "OVERCURRENT":  "fault-overcurr",
        "OVERVOLTAGE":  "fault-overvolt",
        "BOTH":         "fault-both",
    }.get(ft, "fault-normal")

def _fault_emoji(ft: str) -> str:
    return {
        "NORMAL":       "🟢 NORMAL — System operating within safe parameters",
        "OVERCURRENT":  "🟡 OVERCURRENT PREDICTED — Monitor current and shed loads",
        "OVERVOLTAGE":  "🟠 OVERVOLTAGE PREDICTED — Activate dump load, shed heavy loads",
        "BOTH":         "🔴 BOTH ANOMALIES PREDICTED — Immediate action required!",
    }.get(ft, "🟢 NORMAL")

def _rate_class(rate: float, warn: float, crit: float) -> str:
    if abs(rate) > crit:  return "rate-crit"
    if abs(rate) > warn:  return "rate-warn"
    return "rate-ok"

def _arrow(val: float) -> str:
    if val > 0.001:  return '<span class="rate-arrow-up">↑</span>'
    if val < -0.001: return '<span class="rate-arrow-down">↓</span>'
    return '<span class="rate-arrow-flat">→</span>'


# ─── Plotly chart builders ────────────────────────────────────────────────────

def _build_forecast_chart_voltage(hist: pd.DataFrame, v_forecast: np.ndarray, pred: dict) -> go.Figure:
    fig = go.Figure()

    # Past actual voltage
    past = hist.tail(60)
    times_past = list(range(-len(past), 0))
    fig.add_trace(go.Scatter(
        x=times_past, y=past["voltage"].tolist(),
        mode="lines", name="Actual Voltage",
        line=dict(color="#3b82f6", width=2.5),
    ))

    # Future forecast
    times_fut = list(range(0, PREDICTION_HORIZON + 1))
    last_v    = float(past["voltage"].iloc[-1]) if len(past) > 0 else 48.0
    v_line    = [last_v] + v_forecast[:PREDICTION_HORIZON].tolist()

    forecast_color = "#ef4444" if pred["voltage_probability"] >= 0.5 else "#94a3b8"
    fig.add_trace(go.Scatter(
        x=times_fut, y=v_line,
        mode="lines", name="Forecast Voltage",
        line=dict(color=forecast_color, width=2.5, dash="dash"),
    ))

    # Shaded danger region if overvoltage predicted
    if pred["voltage_probability"] >= 0.5:
        fig.add_trace(go.Scatter(
            x=times_fut + times_fut[::-1],
            y=[VOLTAGE_CRITICAL] * len(times_fut) + v_line[::-1],
            fill="toself", fillcolor="rgba(239,68,68,0.15)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Overvoltage Zone", showlegend=True,
        ))

    # Threshold lines
    x_range = list(range(-60, PREDICTION_HORIZON + 1))
    fig.add_trace(go.Scatter(
        x=x_range, y=[VOLTAGE_WARNING] * len(x_range),
        mode="lines", name=f"Warning ({VOLTAGE_WARNING}V)",
        line=dict(color="#eab308", width=1.5, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=x_range, y=[VOLTAGE_CRITICAL] * len(x_range),
        mode="lines", name=f"Critical ({VOLTAGE_CRITICAL}V)",
        line=dict(color="#ef4444", width=1.5, dash="dot"),
    ))

    # Current time marker
    fig.add_vline(x=0, line_width=1.5, line_dash="dash", line_color="#60a5fa",
                  annotation_text="NOW", annotation_font_color="#60a5fa",
                  annotation_position="top right")

    fig.update_layout(
        title=dict(text="<b>Voltage Forecast — Overvoltage Prediction</b>",
                   font=dict(size=14, color="#ef4444")),
        xaxis_title="Time (seconds from now)",
        yaxis_title="Voltage (V)",
        height=320,
        margin=dict(l=50, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.5,
                    font=dict(size=10)),
        **PLOTLY_DARK,
    )
    fig.update_xaxis(range=[-60, PREDICTION_HORIZON], **PLOTLY_DARK["xaxis"])
    fig.update_yaxis(**PLOTLY_DARK["yaxis"])
    return fig


def _build_forecast_chart_current(hist: pd.DataFrame, i_forecast: np.ndarray, pred: dict) -> go.Figure:
    fig = go.Figure()

    past = hist.tail(60)
    times_past = list(range(-len(past), 0))
    fig.add_trace(go.Scatter(
        x=times_past, y=past["current"].tolist(),
        mode="lines", name="Actual Current",
        line=dict(color="#f97316", width=2.5),
    ))

    times_fut = list(range(0, PREDICTION_HORIZON + 1))
    last_i    = float(past["current"].iloc[-1]) if len(past) > 0 else 60.0
    i_line    = [last_i] + i_forecast[:PREDICTION_HORIZON].tolist()

    forecast_color = "#ef4444" if pred["current_probability"] >= 0.5 else "#94a3b8"
    fig.add_trace(go.Scatter(
        x=times_fut, y=i_line,
        mode="lines", name="Forecast Current",
        line=dict(color=forecast_color, width=2.5, dash="dash"),
    ))

    if pred["current_probability"] >= 0.5:
        fig.add_trace(go.Scatter(
            x=times_fut + times_fut[::-1],
            y=[CURRENT_CRITICAL] * len(times_fut) + i_line[::-1],
            fill="toself", fillcolor="rgba(249,115,22,0.15)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Overcurrent Zone",
        ))

    x_range = list(range(-60, PREDICTION_HORIZON + 1))
    fig.add_trace(go.Scatter(
        x=x_range, y=[CURRENT_WARNING] * len(x_range),
        mode="lines", name=f"Warning ({CURRENT_WARNING}A)",
        line=dict(color="#eab308", width=1.5, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=x_range, y=[CURRENT_CRITICAL] * len(x_range),
        mode="lines", name=f"Critical ({CURRENT_CRITICAL}A)",
        line=dict(color="#ef4444", width=1.5, dash="dot"),
    ))

    fig.add_vline(x=0, line_width=1.5, line_dash="dash", line_color="#60a5fa",
                  annotation_text="NOW", annotation_font_color="#60a5fa",
                  annotation_position="top right")

    fig.update_layout(
        title=dict(text="<b>Current Forecast — Overcurrent Prediction</b>",
                   font=dict(size=14, color="#f97316")),
        xaxis_title="Time (seconds from now)",
        yaxis_title="Current (A)",
        height=320,
        margin=dict(l=50, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.5,
                    font=dict(size=10)),
        **PLOTLY_DARK,
    )
    fig.update_xaxis(range=[-60, PREDICTION_HORIZON], **PLOTLY_DARK["xaxis"])
    fig.update_yaxis(**PLOTLY_DARK["yaxis"])
    return fig


def _build_probability_chart(hist: pd.DataFrame, col: str,
                              label: str, color: str) -> go.Figure:
    fig = go.Figure()
    past = hist.tail(60)
    x    = list(range(-len(past), 0))
    y    = past[col].tolist()

    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines+markers",
        name=label,
        line=dict(color=color, width=2),
        marker=dict(size=4, color=[
            "#ef4444" if v >= 0.5 else "#94a3b8" for v in y
        ]),
        fill="tozeroy", fillcolor=f"rgba({_hex_to_rgb(color)},0.10)",
    ))

    # Threshold at 0.5
    fig.add_hline(y=0.5, line_dash="dot", line_color="#eab308", line_width=1.5,
                  annotation_text="Threshold (0.5)",
                  annotation_font_color="#eab308",
                  annotation_position="top right")

    # Mark threshold crossings
    for i_idx in range(1, len(y)):
        if y[i_idx-1] < 0.5 <= y[i_idx]:
            fig.add_vline(x=x[i_idx], line_color="#ef4444", line_dash="dash",
                          line_width=1, annotation_text="⚡ Alert",
                          annotation_font_color="#ef4444",
                          annotation_position="top left")

    fig.update_layout(
        title=dict(text=f"<b>{label} — Last 60s</b>",
                   font=dict(size=13, color=color)),
        xaxis_title="Seconds ago",
        yaxis_title="Probability",
        height=260,
        yaxis=dict(range=[0, 1], **PLOTLY_DARK["yaxis"]),
        xaxis=dict(range=[-60, 0], **PLOTLY_DARK["xaxis"]),
        margin=dict(l=50, r=20, t=45, b=40),
        **PLOTLY_DARK,
    )
    return fig


def _build_live_voltage_chart(hist: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    past = hist.tail(120)
    x    = list(range(-len(past), 0))
    y    = past["voltage"].tolist()

    colors = [_v_color(v) for v in y]
    for i in range(1, len(y)):
        fig.add_trace(go.Scatter(
            x=x[i-1:i+1], y=y[i-1:i+1],
            mode="lines", line=dict(color=colors[i], width=2.5),
            showlegend=False,
        ))

    fig.add_hline(y=VOLTAGE_WARNING, line_dash="dot", line_color="#eab308",
                  line_width=1.5, annotation_text=f"Warning {VOLTAGE_WARNING}V",
                  annotation_font_color="#eab308", annotation_position="top right")
    fig.add_hline(y=VOLTAGE_CRITICAL, line_dash="dot", line_color="#ef4444",
                  line_width=1.5, annotation_text=f"Critical {VOLTAGE_CRITICAL}V",
                  annotation_font_color="#ef4444", annotation_position="bottom right")

    fig.update_layout(
        title=dict(text="<b>⚡ Live Voltage</b>", font=dict(size=14, color="#3b82f6")),
        xaxis_title="Seconds ago",
        yaxis_title="Voltage (V)",
        height=280,
        margin=dict(l=50, r=20, t=45, b=40),
        **PLOTLY_DARK,
    )
    fig.update_xaxis(range=[-120, 0], **PLOTLY_DARK["xaxis"])
    fig.update_yaxis(**PLOTLY_DARK["yaxis"])
    return fig


def _build_live_current_chart(hist: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    past = hist.tail(120)
    x    = list(range(-len(past), 0))
    y    = past["current"].tolist()

    colors = [_i_color(v) for v in y]
    for i in range(1, len(y)):
        fig.add_trace(go.Scatter(
            x=x[i-1:i+1], y=y[i-1:i+1],
            mode="lines", line=dict(color=colors[i], width=2.5),
            showlegend=False,
        ))

    fig.add_hline(y=CURRENT_WARNING, line_dash="dot", line_color="#eab308",
                  line_width=1.5, annotation_text=f"Warning {CURRENT_WARNING}A",
                  annotation_font_color="#eab308", annotation_position="top right")
    fig.add_hline(y=CURRENT_CRITICAL, line_dash="dot", line_color="#ef4444",
                  line_width=1.5, annotation_text=f"Critical {CURRENT_CRITICAL}A",
                  annotation_font_color="#ef4444", annotation_position="bottom right")

    fig.update_layout(
        title=dict(text="<b>⚡ Live Current</b>", font=dict(size=14, color="#f97316")),
        xaxis_title="Seconds ago",
        yaxis_title="Current (A)",
        height=280,
        margin=dict(l=50, r=20, t=45, b=40),
        **PLOTLY_DARK,
    )
    fig.update_xaxis(range=[-120, 0], **PLOTLY_DARK["xaxis"])
    fig.update_yaxis(**PLOTLY_DARK["yaxis"])
    return fig


def _build_gauge(value: float, title: str, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(value * 100, 1),
        title={"text": title, "font": {"size": 13, "color": "#94a3b8"}},
        number={"suffix": "%", "font": {"size": 28, "color": color}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#475569",
                     "tickfont": {"color": "#94a3b8", "size": 10}},
            "bar":  {"color": color, "thickness": 0.28},
            "bgcolor": "#111827",
            "borderwidth": 1,
            "bordercolor": "#1e3a5f",
            "steps": [
                {"range": [0,  30], "color": "#052e16"},
                {"range": [30, 50], "color": "#422006"},
                {"range": [50, 80], "color": "#7c2d12"},
                {"range": [80, 100], "color": "#450a0a"},
            ],
            "threshold": {
                "line": {"color": "#ef4444", "width": 3},
                "thickness": 0.8,
                "value": 50,
            },
        },
    ))
    fig.update_layout(
        height=210,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="#0f1629",
        font={"color": "#e2e8f0"},
    )
    return fig


def _hex_to_rgb(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"{r},{g},{b}"


# ─── Main render ──────────────────────────────────────────────────────────────

def render_dashboard():
    # ── Acquire & predict ──────────────────────────────────────────────────────
    if st.session_state["run"]:
        dp   = _acquire_datapoint()
        hist = st.session_state["history"]

        # Build temp DataFrame for prediction
        temp_rows = [{
            "timestamp": dp["timestamp"],
            "voltage":   dp["voltage"],
            "current":   dp["current"],
            "power":     dp["power"],
            "voltage_rate":    dp.get("voltage_rate", 0.0),
            "current_rate":    dp.get("current_rate", 0.0),
            "voltage_mean_60s": dp.get("voltage_mean_60s", dp["voltage"]),
            "current_mean_60s": dp.get("current_mean_60s", dp["current"]),
            "voltage_std_60s":  dp.get("voltage_std_60s", 0.0),
            "current_std_60s":  dp.get("current_std_60s", 0.0),
        }]
        history_for_pred = pd.concat(
            [hist[["timestamp","voltage","current","power",
                   "voltage_rate","current_rate",
                   "voltage_mean_60s","current_mean_60s",
                   "voltage_std_60s","current_std_60s"]].tail(SEQUENCE_LENGTH - 1),
             pd.DataFrame(temp_rows)],
            ignore_index=True,
        )

        pred     = predict_anomaly(history_for_pred)
        v_forecast = forecast_future_voltage(history_for_pred)
        i_forecast = forecast_future_current(history_for_pred)
        _update_history(dp, pred)

    else:
        # Paused: use last available data
        hist = st.session_state["history"]
        if len(hist) == 0:
            st.info("▶ Press **Run** to start the dashboard.")
            return
        last = hist.iloc[-1]
        dp   = {k: last[k] for k in ["timestamp","voltage","current","power",
                                      "voltage_rate","current_rate"]}
        pred = {
            "voltage_probability":    last.get("v_prob", 0.0),
            "current_probability":    last.get("i_prob", 0.0),
            "will_occur":             last.get("fault_type", "NORMAL") != "NORMAL",
            "fault_type":             last.get("fault_type", "NORMAL"),
            "fault_type_int":         int(last.get("fault_type_int", 0)),
            "voltage_recommendation": "⏸ Dashboard paused.",
            "current_recommendation": "⏸ Dashboard paused.",
            "voltage_shutdown_load":  "N/A",
            "current_shutdown_load":  "N/A",
            "time_to_overvoltage":    int(last.get("tte_voltage", 0)),
            "time_to_overcurrent":    int(last.get("tte_current", 0)),
            "voltage_rate":           float(last.get("voltage_rate", 0)),
            "current_rate":           float(last.get("current_rate", 0)),
        }
        v_forecast = np.full(PREDICTION_HORIZON, float(last["voltage"]))
        i_forecast = np.full(PREDICTION_HORIZON, float(last["current"]))

    hist = st.session_state["history"]
    voltage     = float(dp["voltage"])
    current     = float(dp["current"])
    v_prob      = float(pred["voltage_probability"])
    i_prob      = float(pred["current_probability"])
    fault_type  = str(pred["fault_type"])
    tte_v       = int(pred["time_to_overvoltage"])
    tte_i       = int(pred["time_to_overcurrent"])
    v_rate      = float(pred["voltage_rate"])
    i_rate      = float(pred["current_rate"])
    load_status = get_load_status(voltage)

    # Prev values for delta
    prev_v = float(hist["voltage"].iloc[-2])  if len(hist) >= 2 else voltage
    prev_i = float(hist["current"].iloc[-2]) if len(hist) >= 2 else current

    # ── SECTION 1: Header ────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding:10px 0 4px">
        <div style="font-size:2rem; font-weight:900; letter-spacing:2px;
                    background:linear-gradient(90deg,#3b82f6,#a855f7,#ef4444);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
            ⚡ TCN DUAL ANOMALY PREDICTION
        </div>
        <div style="font-size:0.95rem; color:#94a3b8; margin-top:4px; letter-spacing:1px;">
            Predicting Overvoltage &amp; Overcurrent <b style="color:#f97316">30 SECONDS</b> before they happen
        </div>
    </div>
    """, unsafe_allow_html=True)

    ts_str = dp["timestamp"].strftime("%Y-%m-%d %H:%M:%S") \
             if hasattr(dp["timestamp"], "strftime") else str(dp["timestamp"])
    st.markdown(f"<div style='text-align:center;color:#475569;font-size:0.75rem;'>Last updated: {ts_str} &nbsp;|&nbsp; Data points: {len(hist)}</div>",
                unsafe_allow_html=True)
    st.markdown("---")

    # ── SECTION 2: Main Metrics (6 cols) ─────────────────────────────────────
    m1, m2, m3, m4, m5, m6 = st.columns(6)

    with m1:
        trend_v = "↑" if voltage > prev_v else ("↓" if voltage < prev_v else "→")
        delta_v = round(voltage - prev_v, 3)
        st.metric("⚡ Voltage", f"{voltage:.2f} V",
                  delta=f"{delta_v:+.3f} V {trend_v}",
                  delta_color="inverse")
    with m2:
        trend_i = "↑" if current > prev_i else ("↓" if current < prev_i else "→")
        delta_i = round(current - prev_i, 3)
        st.metric("🔌 Current", f"{current:.2f} A",
                  delta=f"{delta_i:+.3f} A {trend_i}",
                  delta_color="inverse")
    with m3:
        st.metric("🟠 Overvoltage Risk",
                  f"{v_prob*100:.1f}%",
                  delta="⚠ HIGH" if v_prob >= 0.5 else "✅ LOW",
                  delta_color="off")
    with m4:
        st.metric("🟡 Overcurrent Risk",
                  f"{i_prob*100:.1f}%",
                  delta="⚠ HIGH" if i_prob >= 0.5 else "✅ LOW",
                  delta_color="off")
    with m5:
        if tte_v > 0:
            st.metric("⏱ Time→Overvoltage", f"{tte_v}s",
                      delta="IMMINENT!" if tte_v < 10 else "Predicted",
                      delta_color="off")
        else:
            st.metric("⏱ Time→Overvoltage", "—", delta="Not predicted", delta_color="off")
    with m6:
        if tte_i > 0:
            st.metric("⏱ Time→Overcurrent", f"{tte_i}s",
                      delta="IMMINENT!" if tte_i < 10 else "Predicted",
                      delta_color="off")
        else:
            st.metric("⏱ Time→Overcurrent", "—", delta="Not predicted", delta_color="off")

    st.markdown("---")

    # ── SECTION 3: Fault Type Banner ─────────────────────────────────────────
    st.markdown('<div class="section-header">🚨 FAULT TYPE PREDICTION</div>', unsafe_allow_html=True)
    fault_cls  = _fault_class(fault_type)
    fault_text = _fault_emoji(fault_type)
    st.markdown(f'<div class="fault-banner {fault_cls}">{fault_text}</div>', unsafe_allow_html=True)

    # ── SECTION 4: Dual Forecast Graphs ──────────────────────────────────────
    st.markdown('<div class="section-header">📈 30-SECOND FORECAST GRAPHS</div>', unsafe_allow_html=True)
    fc1, fc2 = st.columns(2)
    with fc1:
        fig_v = _build_forecast_chart_voltage(hist, v_forecast, pred)
        st.plotly_chart(fig_v, use_container_width=True, key="forecast_v")
    with fc2:
        fig_i = _build_forecast_chart_current(hist, i_forecast, pred)
        st.plotly_chart(fig_i, use_container_width=True, key="forecast_i")

    # ── SECTION 5: Dual Countdown Timers ─────────────────────────────────────
    st.markdown('<div class="section-header">⏱ ANOMALY COUNTDOWN TIMERS</div>', unsafe_allow_html=True)
    cd1, cd2 = st.columns(2)

    with cd1:
        cls = _tte_class(tte_v)
        if tte_v > 0:
            val_html = f'<div class="cd-value" style="color:#ef4444">{tte_v}</div>'
            lbl      = "seconds until OVERVOLTAGE"
        else:
            val_html = '<div class="cd-value" style="color:#22c55e">—</div>'
            lbl      = "No overvoltage predicted"
        st.markdown(f"""
        <div class="countdown-box {cls}">
            <div style="font-size:0.8rem;color:#94a3b8;letter-spacing:2px;margin-bottom:6px;">🟠 OVERVOLTAGE IN</div>
            {val_html}
            <div class="cd-label">{lbl}</div>
            <div style="margin-top:8px;font-size:0.75rem;color:#94a3b8;">Probability: {v_prob*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with cd2:
        cls = _tte_class(tte_i)
        if tte_i > 0:
            val_html = f'<div class="cd-value" style="color:#f59e0b">{tte_i}</div>'
            lbl      = "seconds until OVERCURRENT"
        else:
            val_html = '<div class="cd-value" style="color:#22c55e">—</div>'
            lbl      = "No overcurrent predicted"
        st.markdown(f"""
        <div class="countdown-box {cls}">
            <div style="font-size:0.8rem;color:#94a3b8;letter-spacing:2px;margin-bottom:6px;">🟡 OVERCURRENT IN</div>
            {val_html}
            <div class="cd-label">{lbl}</div>
            <div style="margin-top:8px;font-size:0.75rem;color:#94a3b8;">Probability: {i_prob*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    # ── SECTION 6: Dual Probability History ──────────────────────────────────
    st.markdown('<div class="section-header">📊 ANOMALY PROBABILITY HISTORY (60s)</div>', unsafe_allow_html=True)
    ph1, ph2 = st.columns(2)
    with ph1:
        fig_vp = _build_probability_chart(hist, "v_prob", "Overvoltage Probability", "#ef4444")
        st.plotly_chart(fig_vp, use_container_width=True, key="prob_v")
    with ph2:
        fig_ip = _build_probability_chart(hist, "i_prob", "Overcurrent Probability", "#f97316")
        st.plotly_chart(fig_ip, use_container_width=True, key="prob_i")

    # ── SECTION 7: Rate of Change Indicators ─────────────────────────────────
    st.markdown('<div class="section-header">📉 RATE OF CHANGE INDICATORS</div>', unsafe_allow_html=True)
    rc1, rc2, rc3, rc4 = st.columns(4)

    with rc1:
        cls = _rate_class(v_rate, VOLTAGE_RATE_WARN, VOLTAGE_RATE_CRIT)
        arrow = _arrow(v_rate)
        color = "#ef4444" if abs(v_rate) > VOLTAGE_RATE_CRIT else \
                ("#eab308" if abs(v_rate) > VOLTAGE_RATE_WARN else "#22c55e")
        st.markdown(f"""
        <div class="rate-card {cls}">
            <div style="font-size:0.75rem;color:#94a3b8;letter-spacing:2px;">dV/dt</div>
            <div class="rate-value" style="color:{color}">{arrow} {v_rate:+.4f}</div>
            <div style="font-size:0.75rem;color:#94a3b8;margin-top:4px;">V/s</div>
            <div style="font-size:0.7rem;color:#475569;margin-top:4px;">
                Warn: {VOLTAGE_RATE_WARN} | Crit: {VOLTAGE_RATE_CRIT}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with rc2:
        cls = _rate_class(i_rate, CURRENT_RATE_WARN, CURRENT_RATE_CRIT)
        arrow = _arrow(i_rate)
        color = "#ef4444" if abs(i_rate) > CURRENT_RATE_CRIT else \
                ("#eab308" if abs(i_rate) > CURRENT_RATE_WARN else "#22c55e")
        st.markdown(f"""
        <div class="rate-card {cls}">
            <div style="font-size:0.75rem;color:#94a3b8;letter-spacing:2px;">dI/dt</div>
            <div class="rate-value" style="color:{color}">{arrow} {i_rate:+.4f}</div>
            <div style="font-size:0.75rem;color:#94a3b8;margin-top:4px;">A/s</div>
            <div style="font-size:0.7rem;color:#475569;margin-top:4px;">
                Warn: {CURRENT_RATE_WARN} | Crit: {CURRENT_RATE_CRIT}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with rc3:
        power = voltage * current
        st.markdown(f"""
        <div class="rate-card">
            <div style="font-size:0.75rem;color:#94a3b8;letter-spacing:2px;">POWER</div>
            <div class="rate-value" style="color:#a855f7">{power:.1f}</div>
            <div style="font-size:0.75rem;color:#94a3b8;margin-top:4px;">Watts</div>
        </div>
        """, unsafe_allow_html=True)

    with rc4:
        v_mean = float(hist["voltage_mean_60s"].iloc[-1]) if len(hist) > 0 else voltage
        i_mean = float(hist["current_mean_60s"].iloc[-1]) if len(hist) > 0 else current
        st.markdown(f"""
        <div class="rate-card">
            <div style="font-size:0.75rem;color:#94a3b8;letter-spacing:2px;">60s MEANS</div>
            <div style="font-size:1.1rem;color:#60a5fa;font-weight:700;margin-top:6px;">{v_mean:.2f} V</div>
            <div style="font-size:1.1rem;color:#f97316;font-weight:700;">{i_mean:.2f} A</div>
        </div>
        """, unsafe_allow_html=True)

    # ── SECTION 8: Dual Confidence Gauges ────────────────────────────────────
    st.markdown('<div class="section-header">🎯 PREDICTION CONFIDENCE GAUGES</div>', unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    with g1:
        gauge_v = _build_gauge(v_prob, "Overvoltage Confidence", _prob_color(v_prob))
        st.plotly_chart(gauge_v, use_container_width=True, key="gauge_v")
    with g2:
        gauge_i = _build_gauge(i_prob, "Overcurrent Confidence", _prob_color(i_prob))
        st.plotly_chart(gauge_i, use_container_width=True, key="gauge_i")

    # ── SECTION 9: Load Status Panel ─────────────────────────────────────────
    st.markdown('<div class="section-header">🔌 LOAD STATUS PANEL</div>', unsafe_allow_html=True)
    lc0, lc1, lc2, lc3 = st.columns(4)

    with lc0:
        mode_color = {"FULL POWER": "#22c55e", "HEAVY LOAD SHED": "#eab308",
                      "MEDIUM LOAD SHED": "#f97316", "CRITICAL ONLY": "#ef4444"}
        col = mode_color.get(load_status["mode"], "#94a3b8")
        st.markdown(f"""
        <div class="rate-card" style="border-color:{col};">
            <div style="font-size:0.7rem;color:#94a3b8;letter-spacing:1px;">MODE</div>
            <div style="font-size:1rem;font-weight:800;color:{col};margin-top:6px;">
                {load_status["mode"]}
            </div>
            <div style="font-size:0.7rem;color:#94a3b8;margin-top:4px;">
                Voltage: {voltage:.2f}V
            </div>
        </div>
        """, unsafe_allow_html=True)

    with lc1:
        on  = load_status["heavy_load"]
        cls = "load-on" if on else "load-off"
        ico = "✅ ON" if on else "❌ OFF"
        st.markdown(f"""
        <div class="load-card {cls}">
            <div style="font-size:0.7rem;letter-spacing:1px;margin-bottom:4px;">HEAVY LOAD</div>
            <div style="font-size:1.4rem;">{ico}</div>
            <div style="font-size:0.65rem;opacity:0.7;">Threshold: ≥{18}V</div>
        </div>
        """, unsafe_allow_html=True)

    with lc2:
        on  = load_status["medium_load"]
        cls = "load-on" if on else "load-off"
        ico = "✅ ON" if on else "❌ OFF"
        st.markdown(f"""
        <div class="load-card {cls}">
            <div style="font-size:0.7rem;letter-spacing:1px;margin-bottom:4px;">MEDIUM LOAD</div>
            <div style="font-size:1.4rem;">{ico}</div>
            <div style="font-size:0.65rem;opacity:0.7;">Threshold: ≥{15}V</div>
        </div>
        """, unsafe_allow_html=True)

    with lc3:
        st.markdown(f"""
        <div class="load-card load-on">
            <div style="font-size:0.7rem;letter-spacing:1px;margin-bottom:4px;">CRITICAL LOAD</div>
            <div style="font-size:1.4rem;">✅ ON</div>
            <div style="font-size:0.65rem;opacity:0.7;">Always active</div>
        </div>
        """, unsafe_allow_html=True)

    # ── SECTION 10: Dual Recommendations ─────────────────────────────────────
    st.markdown('<div class="section-header">🛠 PROTECTIVE ACTION RECOMMENDATIONS</div>', unsafe_allow_html=True)
    r1, r2 = st.columns(2)

    with r1:
        rec_cls = "rec-voltage" if v_prob >= 0.5 else "rec-normal"
        v_rec   = pred["voltage_recommendation"]
        v_shed  = pred["voltage_shutdown_load"]
        st.markdown(f"""
        <div class="rec-box {rec_cls}">
            <div style="font-size:0.8rem;color:#ef4444;font-weight:700;
                        letter-spacing:1px;margin-bottom:8px;">
                🟠 OVERVOLTAGE ACTION
            </div>
            <div style="margin-bottom:8px;">{v_rec}</div>
            <div style="font-size:0.75rem;color:#94a3b8;">
                <b>Load to shed:</b> {v_shed}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with r2:
        rec_cls = "rec-current" if i_prob >= 0.5 else "rec-normal"
        i_rec   = pred["current_recommendation"]
        i_shed  = pred["current_shutdown_load"]
        st.markdown(f"""
        <div class="rec-box {rec_cls}">
            <div style="font-size:0.8rem;color:#f97316;font-weight:700;
                        letter-spacing:1px;margin-bottom:8px;">
                🟡 OVERCURRENT ACTION
            </div>
            <div style="margin-bottom:8px;">{i_rec}</div>
            <div style="font-size:0.75rem;color:#94a3b8;">
                <b>Load to shed:</b> {i_shed}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── SECTION 11: Live Charts ───────────────────────────────────────────────
    st.markdown('<div class="section-header">📡 LIVE TELEMETRY</div>', unsafe_allow_html=True)
    lv1, lv2 = st.columns(2)
    with lv1:
        st.plotly_chart(_build_live_voltage_chart(hist), use_container_width=True, key="live_v")
    with lv2:
        st.plotly_chart(_build_live_current_chart(hist), use_container_width=True, key="live_i")

    # ── SECTION 12: Raw Data Table ────────────────────────────────────────────
    with st.expander("📋 Raw Data Table (Last 50 rows)", expanded=False):
        display_cols = [c for c in [
            "timestamp","voltage","current","power",
            "voltage_rate","current_rate",
            "v_prob","i_prob","fault_type","tte_voltage","tte_current"
        ] if c in hist.columns]
        st.dataframe(
            hist[display_cols].tail(50).sort_index(ascending=False),
            use_container_width=True,
            height=300,
        )

    # ── Auto-refresh ──────────────────────────────────────────────────────────
    if st.session_state["run"]:
        time.sleep(st.session_state["refresh_rate"])
        st.rerun()


# ─── Entry point ──────────────────────────────────────────────────────────────
render_dashboard()
