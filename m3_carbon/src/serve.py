import sys
import os
from ray import serve
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

COPERT_BASE = {"motorcycle": 0.05, "car": 0.12, "truck": 0.55}
SPEED_POLY = {
    "motorcycle": [0.00008, -0.008, 1.18],
    "car":        [0.00006, -0.009, 1.22],
    "truck":      [0.00005, -0.007, 1.20],
}

def _speed_correction(vehicle_type, avg_speed):
    a, b, c = SPEED_POLY[vehicle_type]
    return max(0.8, a * avg_speed**2 + b * avg_speed + c)

def _load_correction(load_kg, max_capacity_kg):
    if max_capacity_kg <= 0:
        return 1.0
    return 1.0 + 0.15 * min(load_kg / max_capacity_kg, 1.0)

class CarbonRequest(BaseModel):
    vehicle_type: str
    distance_km: float
    avg_speed_kmh: float
    load_kg: float
    max_capacity_kg: float

@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 0.2})
@serve.ingress(app)
class M3CarbonCalculator:
    def __init__(self):
        print("M3 Carbon Calculator ready.")

    @app.post("/carbon")
    def calculate(self, req: CarbonRequest):
        base = COPERT_BASE[req.vehicle_type]
        co2_kg = base * req.distance_km * _speed_correction(req.vehicle_type, req.avg_speed_kmh) * _load_correction(req.load_kg, req.max_capacity_kg)
        co2_kg = round(co2_kg, 4)
        return {
            "co2_kg": co2_kg,
            "co2_per_km": round(co2_kg / req.distance_km, 6) if req.distance_km > 0 else 0.0,
            "vehicle_type": req.vehicle_type,
            "distance_km": req.distance_km,
            "avg_speed_kmh": req.avg_speed_kmh,
        }