import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "m1_delay/src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "m3_carbon/src"))

import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import uvicorn
import threading

# ── M1 ──────────────────────────────────────────────
m1_app = FastAPI()
m1_model = joblib.load("ml/m1_delay/artifacts/xgb_model.pkl")
m1_threshold = joblib.load("ml/m1_delay/artifacts/threshold.pkl")
m1_feature_cols = m1_model.get_booster().feature_names

class PredictRequest(BaseModel):
    vehicle_type: str
    distance_km: float
    day_of_week: int
    hour_of_day: int
    sla_tier: str
    progress_pct: float
    distance_remaining_km: float
    rain_intensity_mmhr: float
    visibility_km: float
    weather_risk_score: float
    traffic_congestion_index: float
    traffic_freeflow_speed: float
    traffic_current_speed: float
    speed_rolling_mean_5min: float
    speed_rolling_mean_15min: float
    speed_rolling_mean_30min: float
    speed_rolling_std_15min: float
    speed_rolling_min_15min: float
    vehicle_capacity_kg: float = 5000.0
    fuel_efficiency_kmpl: float = 8.0
    hub_dwell_minutes: float = 15.0
    driver_ontime_rate: float = 0.85
    driver_rating: float = 4.0
    driver_trips_total: int = 100
    behavior_score: float = 0.8
    cargo_weight_kg: float = 1000.0
    cargo_category: str = "general"
    stops: int = 0
    distance_matrix_km: float = 0.0
    duration_matrix_min: float = 0.0

@m1_app.post("/ml/m1/predict")
def predict(req: PredictRequest):
    df = pd.DataFrame([req.model_dump()])
    df = pd.get_dummies(df, columns=["vehicle_type", "sla_tier", "cargo_category"], drop_first=True)
    df.columns = df.columns.str.replace(r"[\[\]<]", "", regex=True)
    for col in m1_feature_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[m1_feature_cols]
    prob = float(m1_model.predict_proba(df)[0][1])
    return {"is_delayed": prob >= m1_threshold, "delay_prob": round(prob, 4), "threshold_used": m1_threshold}

# ── M3 ──────────────────────────────────────────────
m3_app = FastAPI()

COPERT_BASE = {"motorcycle": 0.05, "car": 0.12, "truck": 0.55}
SPEED_POLY = {
    "motorcycle": [0.00008, -0.008, 1.18],
    "car":        [0.00006, -0.009, 1.22],
    "truck":      [0.00005, -0.007, 1.20],
}

class CarbonRequest(BaseModel):
    vehicle_type: str
    distance_km: float
    avg_speed_kmh: float
    load_kg: float
    max_capacity_kg: float

@m3_app.post("/ml/m3/carbon")
def carbon(req: CarbonRequest):
    a, b, c = SPEED_POLY[req.vehicle_type]
    sc = max(0.8, a * req.avg_speed_kmh**2 + b * req.avg_speed_kmh + c)
    lc = 1.0 + 0.15 * min(req.load_kg / req.max_capacity_kg, 1.0) if req.max_capacity_kg > 0 else 1.0
    co2 = round(COPERT_BASE[req.vehicle_type] * req.distance_km * sc * lc, 4)
    return {"co2_kg": co2, "co2_per_km": round(co2 / req.distance_km, 6), "vehicle_type": req.vehicle_type, "distance_km": req.distance_km, "avg_speed_kmh": req.avg_speed_kmh}

# ── Run both ─────────────────────────────────────────
if __name__ == "__main__":
    t1 = threading.Thread(target=uvicorn.run, kwargs={"app": m1_app, "host": "0.0.0.0", "port": 8001}, daemon=True)
    t1.start()
    print("M1 → http://localhost:8001/ml/m1/predict")
    uvicorn.run(m3_app, host="0.0.0.0", port=8003)