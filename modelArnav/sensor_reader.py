"""
sensor_reader.py
================
DC Microgrid TCN Anomaly Detection - Sensor Reader & Predictor
Predicts OVERVOLTAGE and OVERCURRENT anomalies 30 seconds before they occur.

Fault Types:
  0 = NORMAL
  1 = OVERCURRENT ONLY
  2 = OVERVOLTAGE ONLY
  3 = BOTH (Overcurrent + Overvoltage)
"""

import numpy as np
import pandas as pd
import os
import warnings
from datetime import datetime
from typing import Dict, Tuple, Optional, List

warnings.filterwarnings("ignore")

# ─── Thresholds ────────────────────────────────────────────────────────────────
VOLTAGE_WARNING    = 50.0   # V
VOLTAGE_CRITICAL   = 51.0   # V
CURRENT_WARNING    = 80.0   # A
CURRENT_CRITICAL   = 100.0  # A
VOLTAGE_RATE_WARN  = 0.05   # V/s
VOLTAGE_RATE_CRIT  = 0.10   # V/s
CURRENT_RATE_WARN  = 5.0    # A/s
CURRENT_RATE_CRIT  = 10.0   # A/s

# Load thresholds (voltage-based)
LOAD_FULL_POWER    = 18.0   # V  -> All loads ON
LOAD_HEAVY_SHED    = 15.0   # V  -> Heavy load OFF
LOAD_MEDIUM_SHED   = 13.0   # V  -> Medium load OFF

# Prediction horizon (seconds)
PREDICTION_HORIZON = 30

# Sequence length expected by the TCN
SEQUENCE_LENGTH = 60

# Feature columns used during training
FEATURE_COLUMNS = [
    "voltage", "current", "power",  # Your model uses these 3
]

# ─── Model / Scaler Loading ────────────────────────────────────────────────────

_model  = None
_scaler = None
_model_loaded  = False
_scaler_loaded = False


def _load_model():
    global _model, _model_loaded
    if _model_loaded:
        return _model
    try:
        import tensorflow as tf
        model_path = "dc_tcn_dual_fault_model.keras"
        if os.path.exists(model_path):
            _model = tf.keras.models.load_model(model_path)
            print(f"[sensor_reader] TCN model loaded from {model_path}")
        else:
            print(f"[sensor_reader] Model file not found at {model_path}. Using simulation mode.")
            _model = None
        _model_loaded = True
    except Exception as e:
        print(f"[sensor_reader] Could not load model: {e}. Using simulation mode.")
        _model = None
        _model_loaded = True
    return _model


def _load_scaler():
    global _scaler, _scaler_loaded
    if _scaler_loaded:
        return _scaler
    try:
        import joblib
        scaler_path = "dc_scaler.pkl"
        if os.path.exists(scaler_path):
            _scaler = joblib.load(scaler_path)
            print(f"[sensor_reader] Scaler loaded from {scaler_path}")
        else:
            print(f"[sensor_reader] Scaler file not found at {scaler_path}. Using simulation mode.")
            _scaler = None
        _scaler_loaded = True
    except Exception as e:
        print(f"[sensor_reader] Could not load scaler: {e}. Using simulation mode.")
        _scaler = None
        _scaler_loaded = True
    return _scaler


# ─── Simulated Sensor Reads (used when no real hardware) ──────────────────────

_sim_state = {
    "t":           0,
    "voltage":     48.0,
    "current":     60.0,
    "v_trend":     0.0,
    "i_trend":     0.0,
    "fault_phase": 0,        # 0=normal, 1=build-up, 2=anomaly, 3=recovery
    "phase_timer": 0,
    "fault_type":  0,
}


def _advance_sim():
    """Advance the simulation one step (1 second)."""
    s = _sim_state
    s["t"] += 1
    s["phase_timer"] += 1

    # Phase transitions
    if s["fault_phase"] == 0 and s["phase_timer"] > np.random.randint(30, 60):
        s["fault_phase"] = 1
        s["phase_timer"] = 0
        s["fault_type"]  = np.random.choice([0, 1, 2, 3], p=[0.4, 0.2, 0.2, 0.2])

    elif s["fault_phase"] == 1 and s["phase_timer"] > 30:
        s["fault_phase"] = 2
        s["phase_timer"] = 0

    elif s["fault_phase"] == 2 and s["phase_timer"] > 15:
        s["fault_phase"] = 3
        s["phase_timer"] = 0
        s["fault_type"]  = 0

    elif s["fault_phase"] == 3 and s["phase_timer"] > 20:
        s["fault_phase"] = 0
        s["phase_timer"] = 0

    # Voltage dynamics
    base_v = 48.0
    noise_v = np.random.normal(0, 0.1)
    if s["fault_phase"] == 1 and s["fault_type"] in (2, 3):
        ramp = min(s["phase_timer"] * 0.12, 3.5)
        s["voltage"] = base_v + ramp + noise_v
    elif s["fault_phase"] == 2 and s["fault_type"] in (2, 3):
        s["voltage"] = 51.5 + np.random.normal(0, 0.2)
    elif s["fault_phase"] == 3:
        s["voltage"] = s["voltage"] * 0.97 + base_v * 0.03 + noise_v
    else:
        s["voltage"] = base_v + np.random.normal(0, 0.15)

    # Current dynamics
    base_i = 60.0
    noise_i = np.random.normal(0, 0.5)
    if s["fault_phase"] == 1 and s["fault_type"] in (1, 3):
        ramp = min(s["phase_timer"] * 1.5, 45.0)
        s["current"] = base_i + ramp + noise_i
    elif s["fault_phase"] == 2 and s["fault_type"] in (1, 3):
        s["current"] = 105.0 + np.random.normal(0, 1.0)
    elif s["fault_phase"] == 3:
        s["current"] = s["current"] * 0.95 + base_i * 0.05 + noise_i
    else:
        s["current"] = base_i + np.random.normal(0, 0.8)

    s["voltage"] = float(np.clip(s["voltage"], 0, 60))
    s["current"] = float(np.clip(s["current"], 0, 120))


def read_voltage() -> float:
    """Return current voltage reading (V)."""
    _advance_sim()
    return round(_sim_state["voltage"], 3)


def read_current() -> float:
    """Return current current reading (A)."""
    return round(_sim_state["current"], 3)


def get_timestamp() -> datetime:
    """Return current timestamp."""
    return datetime.now()


# ─── Feature Engineering ───────────────────────────────────────────────────────

def _compute_features(history: pd.DataFrame) -> np.ndarray:
    """
    Given a history DataFrame with at least SEQUENCE_LENGTH rows,
    compute the feature matrix for TCN input.

    Required columns: voltage, current
    Derived columns:  power, voltage_rate, current_rate,
                      voltage_mean_60s, current_mean_60s,
                      voltage_std_60s, current_std_60s
    """
    df = history.copy().tail(SEQUENCE_LENGTH).reset_index(drop=True)

    if "power" not in df.columns:
        df["power"] = df["voltage"] * df["current"]
    if "voltage_rate" not in df.columns:
        df["voltage_rate"] = df["voltage"].diff().fillna(0)
    if "current_rate" not in df.columns:
        df["current_rate"] = df["current"].diff().fillna(0)
    if "voltage_mean_60s" not in df.columns:
        df["voltage_mean_60s"] = df["voltage"].rolling(window=60, min_periods=1).mean()
    if "current_mean_60s" not in df.columns:
        df["current_mean_60s"] = df["current"].rolling(window=60, min_periods=1).mean()
    if "voltage_std_60s" not in df.columns:
        df["voltage_std_60s"] = df["voltage"].rolling(window=60, min_periods=1).std().fillna(0)
    if "current_std_60s" not in df.columns:
        df["current_std_60s"] = df["current"].rolling(window=60, min_periods=1).std().fillna(0)

    # Ensure all feature columns exist
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0

    return df[FEATURE_COLUMNS].values.astype(np.float32)


# ─── Simulation-based Prediction (fallback) ───────────────────────────────────

def _sim_predict(history: pd.DataFrame) -> Dict:
    """
    Simulate a TCN prediction based on heuristics.
    Used when the real model / scaler is not available.
    """
    s = _sim_state
    phase = s["fault_phase"]
    ft    = s["fault_type"]
    timer = s["phase_timer"]

    voltage = float(history["voltage"].iloc[-1]) if len(history) > 0 else 48.0
    current = float(history["current"].iloc[-1]) if len(history) > 0 else 60.0

    # Calculate rates
    if len(history) >= 2:
        v_rate = float(history["voltage"].iloc[-1] - history["voltage"].iloc[-2])
        i_rate = float(history["current"].iloc[-1] - history["current"].iloc[-2])
    else:
        v_rate = 0.0
        i_rate = 0.0

    # Probabilities
    if phase == 1 and ft in (2, 3):
        v_prob = min(0.3 + timer * 0.025, 0.95)
    elif phase == 2 and ft in (2, 3):
        v_prob = 0.97
    elif voltage > VOLTAGE_WARNING:
        v_prob = 0.90
    else:
        v_prob = max(0.0, (voltage - 45.0) / 10.0) * 0.3

    if phase == 1 and ft in (1, 3):
        i_prob = min(0.3 + timer * 0.025, 0.95)
    elif phase == 2 and ft in (1, 3):
        i_prob = 0.97
    elif current > CURRENT_WARNING:
        i_prob = 0.90
    else:
        i_prob = max(0.0, (current - 50.0) / 60.0) * 0.3

    v_prob = float(np.clip(v_prob, 0, 1))
    i_prob = float(np.clip(i_prob, 0, 1))

    # Time-to-event estimates
    if phase == 1 and ft in (2, 3):
        tte_v = max(1, 30 - timer)
    elif v_prob > 0.5 and voltage < VOLTAGE_CRITICAL:
        tte_v = max(1, int((VOLTAGE_CRITICAL - voltage) / max(abs(v_rate), 0.01)))
    else:
        tte_v = 0

    if phase == 1 and ft in (1, 3):
        tte_i = max(1, 30 - timer)
    elif i_prob > 0.5 and current < CURRENT_CRITICAL:
        tte_i = max(1, int((CURRENT_CRITICAL - current) / max(abs(i_rate), 0.01)))
    else:
        tte_i = 0

    # Determine fault type string
    if v_prob >= 0.5 and i_prob >= 0.5:
        fault_str = "BOTH"
    elif i_prob >= 0.5:
        fault_str = "OVERCURRENT"
    elif v_prob >= 0.5:
        fault_str = "OVERVOLTAGE"
    else:
        fault_str = "NORMAL"

    will_occur = fault_str != "NORMAL"

    # Recommendations
    v_rec, v_shed, i_rec, i_shed = _generate_recommendations(
        v_prob, i_prob, voltage, current, v_rate, i_rate, tte_v, tte_i
    )

    return {
        "voltage_probability":      v_prob,
        "current_probability":      i_prob,
        "will_occur":               will_occur,
        "fault_type":               fault_str,
        "fault_type_int":           ft,
        "voltage_recommendation":   v_rec,
        "current_recommendation":   i_rec,
        "voltage_shutdown_load":    v_shed,
        "current_shutdown_load":    i_shed,
        "time_to_overvoltage":      tte_v,
        "time_to_overcurrent":      tte_i,
        "voltage_rate":             v_rate,
        "current_rate":             i_rate,
    }


# ─── Real Model Prediction ────────────────────────────────────────────────────

def _model_predict(history: pd.DataFrame) -> Dict:
    """
    Use the loaded TCN model to predict anomalies.
    Returns a dict with the same schema as _sim_predict.
    """
    model  = _load_model()
    scaler = _load_scaler()

    if model is None or scaler is None:
        return _sim_predict(history)

    try:
        features = _compute_features(history)  # shape: (SEQUENCE_LENGTH, n_features)
        if features.shape[0] < SEQUENCE_LENGTH:
            # Pad with first row
            pad = np.tile(features[0], (SEQUENCE_LENGTH - features.shape[0], 1))
            features = np.vstack([pad, features])

        # Scale
        features_scaled = scaler.transform(features)  # (60, n_feat)
        X = features_scaled[np.newaxis, ...]           # (1, 60, n_feat)

        preds = model.predict(X, verbose=0)  # expected shape depends on model architecture

        # Interpret output:
        # If model output shape is (1, 4) -> softmax over 4 fault classes
        # If model output shape is (1, 2) -> [v_prob, i_prob]
        # If model output shape is (1, 1) -> binary anomaly probability
        voltage = float(history["voltage"].iloc[-1])
        current = float(history["current"].iloc[-1])
        v_rate  = float(history["voltage"].iloc[-1] - history["voltage"].iloc[-2]) if len(history) >= 2 else 0.0
        i_rate  = float(history["current"].iloc[-1] - history["current"].iloc[-2]) if len(history) >= 2 else 0.0

        preds = np.squeeze(preds)
        if preds.ndim == 0:
            # Single scalar -> overall anomaly probability
            p = float(preds)
            v_prob, i_prob = p, p
        elif preds.shape[0] == 2:
            v_prob, i_prob = float(preds[0]), float(preds[1])
        elif preds.shape[0] == 4:
            # Softmax: [normal, overcurrent, overvoltage, both]
            normal_p = float(preds[0])
            i_prob   = float(preds[1] + preds[3])  # overcurrent or both
            v_prob   = float(preds[2] + preds[3])  # overvoltage  or both
        else:
            v_prob = float(np.max(preds))
            i_prob = float(np.max(preds))

        v_prob = float(np.clip(v_prob, 0, 1))
        i_prob = float(np.clip(i_prob, 0, 1))

        # Time-to-event
        if v_prob > 0.5 and voltage < VOLTAGE_CRITICAL:
            tte_v = max(1, int((VOLTAGE_CRITICAL - voltage) / max(abs(v_rate), 0.01)))
        else:
            tte_v = 0

        if i_prob > 0.5 and current < CURRENT_CRITICAL:
            tte_i = max(1, int((CURRENT_CRITICAL - current) / max(abs(i_rate), 0.01)))
        else:
            tte_i = 0

        if v_prob >= 0.5 and i_prob >= 0.5:
            fault_str = "BOTH"
            ft_int    = 3
        elif i_prob >= 0.5:
            fault_str = "OVERCURRENT"
            ft_int    = 1
        elif v_prob >= 0.5:
            fault_str = "OVERVOLTAGE"
            ft_int    = 2
        else:
            fault_str = "NORMAL"
            ft_int    = 0

        v_rec, v_shed, i_rec, i_shed = _generate_recommendations(
            v_prob, i_prob, voltage, current, v_rate, i_rate, tte_v, tte_i
        )

        return {
            "voltage_probability":      v_prob,
            "current_probability":      i_prob,
            "will_occur":               fault_str != "NORMAL",
            "fault_type":               fault_str,
            "fault_type_int":           ft_int,
            "voltage_recommendation":   v_rec,
            "current_recommendation":   i_rec,
            "voltage_shutdown_load":    v_shed,
            "current_shutdown_load":    i_shed,
            "time_to_overvoltage":      tte_v,
            "time_to_overcurrent":      tte_i,
            "voltage_rate":             v_rate,
            "current_rate":             i_rate,
        }

    except Exception as e:
        print(f"[sensor_reader] Model prediction failed: {e}. Falling back to simulation.")
        return _sim_predict(history)


# ─── Public Predict API ────────────────────────────────────────────────────────

def predict_anomaly(history: pd.DataFrame) -> Dict:
    """
    Main prediction entry point.

    Parameters
    ----------
    history : pd.DataFrame
        DataFrame with at least columns: timestamp, voltage, current.
        Should contain the last SEQUENCE_LENGTH rows.

    Returns
    -------
    dict with keys:
        voltage_probability      (float 0-1)
        current_probability      (float 0-1)
        will_occur               (bool)
        fault_type               (str)  "NORMAL" | "OVERCURRENT" | "OVERVOLTAGE" | "BOTH"
        fault_type_int           (int)  0 | 1 | 2 | 3
        voltage_recommendation   (str)
        current_recommendation   (str)
        voltage_shutdown_load    (str)
        current_shutdown_load    (str)
        time_to_overvoltage      (int seconds, 0 if not predicted)
        time_to_overcurrent      (int seconds, 0 if not predicted)
        voltage_rate             (float V/s)
        current_rate             (float A/s)
    """
    if len(history) < 2:
        return _sim_predict(history if len(history) > 0 else pd.DataFrame(
            {"voltage": [48.0], "current": [60.0]}
        ))

    model = _load_model()
    if model is not None:
        return _model_predict(history)
    else:
        return _sim_predict(history)


# ─── Forecasting ──────────────────────────────────────────────────────────────

def forecast_future_voltage(history: pd.DataFrame, n_steps: int = PREDICTION_HORIZON) -> np.ndarray:
    """
    Forecast voltage for the next n_steps seconds.

    Returns
    -------
    np.ndarray of shape (n_steps,) with predicted voltage values.
    """
    if len(history) < 2:
        return np.full(n_steps, 48.0)

    voltage = history["voltage"].values.astype(float)
    v_rate  = np.diff(voltage[-10:]).mean() if len(voltage) >= 10 else 0.0
    last_v  = voltage[-1]

    s = _sim_state
    phase = s["fault_phase"]
    ft    = s["fault_type"]
    timer = s["phase_timer"]

    forecast = np.zeros(n_steps)
    for i in range(n_steps):
        t = i + 1
        if phase == 1 and ft in (2, 3):
            remaining = max(0, 30 - timer)
            if t <= remaining:
                forecast[i] = last_v + v_rate * t + np.random.normal(0, 0.05)
            else:
                forecast[i] = VOLTAGE_CRITICAL + 0.5 + np.random.normal(0, 0.1)
        elif phase == 2 and ft in (2, 3):
            forecast[i] = last_v + np.random.normal(0, 0.15)
        elif phase == 3:
            recovery = last_v * (0.97 ** t) + 48.0 * (1 - 0.97 ** t)
            forecast[i] = recovery + np.random.normal(0, 0.05)
        else:
            drift = v_rate * t * 0.5
            forecast[i] = last_v + drift + np.random.normal(0, 0.1)

    return np.clip(forecast, 0, 65).astype(float)


def forecast_future_current(history: pd.DataFrame, n_steps: int = PREDICTION_HORIZON) -> np.ndarray:
    """
    Forecast current for the next n_steps seconds.

    Returns
    -------
    np.ndarray of shape (n_steps,) with predicted current values.
    """
    if len(history) < 2:
        return np.full(n_steps, 60.0)

    current = history["current"].values.astype(float)
    i_rate  = np.diff(current[-10:]).mean() if len(current) >= 10 else 0.0
    last_i  = current[-1]

    s = _sim_state
    phase = s["fault_phase"]
    ft    = s["fault_type"]
    timer = s["phase_timer"]

    forecast = np.zeros(n_steps)
    for i in range(n_steps):
        t = i + 1
        if phase == 1 and ft in (1, 3):
            remaining = max(0, 30 - timer)
            if t <= remaining:
                forecast[i] = last_i + i_rate * t + np.random.normal(0, 0.2)
            else:
                forecast[i] = CURRENT_CRITICAL + 5.0 + np.random.normal(0, 0.5)
        elif phase == 2 and ft in (1, 3):
            forecast[i] = last_i + np.random.normal(0, 0.8)
        elif phase == 3:
            recovery = last_i * (0.95 ** t) + 60.0 * (1 - 0.95 ** t)
            forecast[i] = recovery + np.random.normal(0, 0.3)
        else:
            drift = i_rate * t * 0.5
            forecast[i] = last_i + drift + np.random.normal(0, 0.5)

    return np.clip(forecast, 0, 130).astype(float)


# ─── Load Status ──────────────────────────────────────────────────────────────

def get_load_status(voltage: float) -> Dict:
    """
    Determine load shedding status based on voltage.

    Returns dict:
        heavy_load   (bool)
        medium_load  (bool)
        critical_load (bool, always True)
        mode         (str)
    """
    if voltage >= LOAD_FULL_POWER:
        return {"heavy_load": True,  "medium_load": True,  "critical_load": True,  "mode": "FULL POWER"}
    elif voltage >= LOAD_HEAVY_SHED:
        return {"heavy_load": False, "medium_load": True,  "critical_load": True,  "mode": "HEAVY LOAD SHED"}
    elif voltage >= LOAD_MEDIUM_SHED:
        return {"heavy_load": False, "medium_load": False, "critical_load": True,  "mode": "MEDIUM LOAD SHED"}
    else:
        return {"heavy_load": False, "medium_load": False, "critical_load": True,  "mode": "CRITICAL ONLY"}


# ─── Recommendation Generator ─────────────────────────────────────────────────

def _generate_recommendations(
    v_prob: float,
    i_prob: float,
    voltage: float,
    current: float,
    v_rate:  float,
    i_rate:  float,
    tte_v:   int,
    tte_i:   int,
) -> Tuple[str, str, str, str]:
    """Return (v_recommendation, v_shutdown_load, i_recommendation, i_shutdown_load)."""

    # Voltage recommendation
    if v_prob >= 0.8:
        if tte_v <= 10:
            v_rec   = f"⚠️ CRITICAL: Overvoltage imminent in ~{tte_v}s! Shed heavy loads NOW."
            v_shed  = "Heavy Load (IMMEDIATE SHED)"
        elif tte_v <= 20:
            v_rec   = f"🔶 WARNING: Overvoltage predicted in ~{tte_v}s. Activate dump load."
            v_shed  = "Heavy Load (Prepare to shed)"
        else:
            v_rec   = f"🟡 ALERT: Overvoltage risk detected (P={v_prob:.0%}). Monitor closely."
            v_shed  = "Heavy Load (Monitor)"
    elif voltage > VOLTAGE_CRITICAL:
        v_rec   = "🔴 OVERVOLTAGE ACTIVE: Shed heavy load immediately! Activate dump load."
        v_shed  = "Heavy Load + Dump Load (ACTIVE NOW)"
    elif voltage > VOLTAGE_WARNING:
        v_rec   = f"🟠 Voltage at {voltage:.1f}V (Warning). Reduce generation or increase load."
        v_shed  = "Medium Load (Warning level)"
    elif v_rate > VOLTAGE_RATE_CRIT:
        v_rec   = f"📈 Voltage rising rapidly ({v_rate:.3f} V/s). Activate dump load."
        v_shed  = "Dump Load (Rate-based)"
    elif v_rate > VOLTAGE_RATE_WARN:
        v_rec   = f"📈 Voltage rising ({v_rate:.3f} V/s). Monitor dump load readiness."
        v_shed  = "None (Monitor)"
    else:
        v_rec   = "✅ Voltage nominal. No action required."
        v_shed  = "None"

    # Current recommendation
    if i_prob >= 0.8:
        if tte_i <= 10:
            i_rec   = f"⚠️ CRITICAL: Overcurrent imminent in ~{tte_i}s! Shed loads NOW."
            i_shed  = "Heavy Load (IMMEDIATE SHED)"
        elif tte_i <= 20:
            i_rec   = f"🔶 WARNING: Overcurrent predicted in ~{tte_i}s. Prepare load shedding."
            i_shed  = "Medium Load (Prepare to shed)"
        else:
            i_rec   = f"🟡 ALERT: Overcurrent risk detected (P={i_prob:.0%}). Monitor closely."
            i_shed  = "Medium Load (Monitor)"
    elif current > CURRENT_CRITICAL:
        i_rec   = "🔴 OVERCURRENT ACTIVE: Shed loads immediately! Check for faults."
        i_shed  = "Heavy + Medium Load (ACTIVE NOW)"
    elif current > CURRENT_WARNING:
        i_rec   = f"🟠 Current at {current:.1f}A (Warning). Reduce non-critical loads."
        i_shed  = "Medium Load (Warning level)"
    elif i_rate > CURRENT_RATE_CRIT:
        i_rec   = f"📈 Current rising rapidly ({i_rate:.2f} A/s). Shed medium loads."
        i_shed  = "Medium Load (Rate-based)"
    elif i_rate > CURRENT_RATE_WARN:
        i_rec   = f"📈 Current rising ({i_rate:.2f} A/s). Monitor medium load."
        i_shed  = "None (Monitor)"
    else:
        i_rec   = "✅ Current nominal. No action required."
        i_shed  = "None"

    return v_rec, v_shed, i_rec, i_shed


# ─── Dataset Loader ───────────────────────────────────────────────────────────

def load_dataset(path: str) -> Optional[pd.DataFrame]:
    """
    Load a CSV dataset (your training/test data) for replay mode.
    Returns None if file not found.
    """
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, parse_dates=["timestamp"])
        return df
    except Exception as e:
        print(f"[sensor_reader] Could not load dataset: {e}")
        return None


# ─── Self-test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== sensor_reader.py self-test ===")
    history = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=60, freq="1s"),
        "voltage":   np.linspace(48, 50.5, 60),
        "current":   np.linspace(60, 85, 60),
    })
    result = predict_anomaly(history)
    print("\nPrediction result:")
    for k, v in result.items():
        print(f"  {k}: {v}")

    v_forecast = forecast_future_voltage(history)
    i_forecast = forecast_future_current(history)
    print(f"\nVoltage forecast (next 30s): {v_forecast[:5].round(2)} ...")
    print(f"Current forecast (next 30s): {i_forecast[:5].round(2)} ...")

    load_status = get_load_status(history["voltage"].iloc[-1])
    print(f"\nLoad status: {load_status}")
    print("\nSelf-test complete.")