import joblib
import pandas as pd
import numpy as np
from ray import serve
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

app = FastAPI()

class PredictRequest(BaseModel):
    # Core features — wajib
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

    # Optional dengan default — Arka tidak perlu kirim ini
    vehicle_capacity_kg: float = 5000.0
    fuel_efficiency_kmpl: float = 8.0
    hub_dwell_minutes: float = 15.0
    driver_ontime_rate: float = 0.85
    driver_rating: float = 4.0
    driver_trips_total: int = 100
    behavior_score: float = 0.8
    cargo_weight_kg: float = 1000.0
    cargo_category: str = "general"

    # Field M2 — optional, default 0
    stops: int = 0
    distance_matrix_km: float = 0.0
    duration_matrix_min: float = 0.0

@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 0.5})
@serve.ingress(app)
class M1DelayPredictor:
    def __init__(self):
        self.model = joblib.load("ml/m1_delay/artifacts/xgb_model.pkl")
        self.threshold = joblib.load("ml/m1_delay/artifacts/threshold.pkl")
        self.feature_cols = self.model.get_booster().feature_names

    @app.post("/predict")
    def predict(self, req: PredictRequest):
        df = pd.DataFrame([req.model_dump()])
        df = pd.get_dummies(df, columns=["vehicle_type", "sla_tier", "cargo_category"], drop_first=True)
        df.columns = df.columns.str.replace(r"[\[\]<]", "", regex=True)

        # Align columns to training features
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_cols]

        prob = self.model.predict_proba(df)[0][1]
        is_delayed = bool(prob >= self.threshold)

        return {
            "is_delayed": is_delayed,
            "delay_prob": round(float(prob), 4),
            "threshold_used": self.threshold,
        }