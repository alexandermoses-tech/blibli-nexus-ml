# Blibli Nexus AI — ML Models (M1 & M3)

> Built for **AI Open Innovation Challenge 2026** · Case 1: AI-Powered Green & Resilient Logistics Network  
> Team JR Bases · President University

This repository contains the two ML models I built as the ML Engineer on team JR Bases — **Model 1 (Delay Prediction)** and **Model 3 (Carbon Calculator)** — deployed as FastAPI endpoints and integrated into a six-layer event-driven logistics platform for Blibli.

---

## Model 1 — Delay Prediction (XGBoost)

Predicts whether an active shipment will breach its SLA deadline, up to 2 hours before it happens.

### How it works
- **Input:** Real-time GPS speed statistics (5/15/30-min rolling windows), weather conditions (rain intensity, visibility, weather risk score), hub dwell time, driver on-time rate, route characteristics
- **Algorithm:** XGBoost classifier with custom decision threshold (0.63) optimized via grid search
- **Output:** `is_delayed` (bool), `delay_prob` (float), `threshold_used` (float)

### Results
| Metric | Score | Target |
|--------|-------|--------|
| F1 Score | **0.825** | ≥ 0.82 ✅ |
| Precision | **0.867** | ≥ 0.85 ✅ |
| Inference latency | < 100ms | < 500ms ✅ |

> Precision was prioritized over recall — we don't want dispatchers flooded with false alarms.

### API
```bash
POST http://localhost:8001/ml/m1/predict

{
  "vehicle_type": "truck",
  "distance_km": 45,
  "day_of_week": 1,
  "hour_of_day": 14,
  "sla_tier": "standard",
  "progress_pct": 0.4,
  "distance_remaining_km": 27,
  "rain_intensity_mmhr": 12,
  "visibility_km": 3,
  "weather_risk_score": 0.8,
  "traffic_congestion_index": 0.9,
  "traffic_freeflow_speed": 60,
  "traffic_current_speed": 15,
  "speed_rolling_mean_5min": 15,
  "speed_rolling_mean_15min": 18,
  "speed_rolling_mean_30min": 22,
  "speed_rolling_std_15min": 5,
  "speed_rolling_min_15min": 10
}

→ {"is_delayed": true, "delay_prob": 0.718, "threshold_used": 0.63}
```

---

## Model 3 — Carbon Calculator (COPERT)

Estimates per-shipment CO₂ emissions in real-time, enabling Blibli's first audit-ready ESG logistics report.

### How it works
- **Framework:** COPERT EU emission model (European Environment Agency standard)
- **Formula:** `CO₂ = base_factor × distance × speed_correction × load_correction`
- **Speed correction:** Quadratic polynomial per vehicle class — captures that stop-start traffic generates more emissions per km than highway cruising
- **Load correction:** Fully loaded truck emits ~15% more than empty

### Emission factors
| Vehicle | Base factor |
|---------|-------------|
| Motorbike | 0.05 kg CO₂/km |
| Car | 0.12 kg CO₂/km |
| Truck | 0.55 kg CO₂/km |

### API
```bash
POST http://localhost:8003/ml/m3/carbon

{
  "vehicle_type": "truck",
  "distance_km": 10,
  "avg_speed_kmh": 40,
  "load_kg": 5000,
  "max_capacity_kg": 5000
}

→ {"co2_kg": 6.325, "co2_per_km": 0.6325, "vehicle_type": "truck", "distance_km": 10.0, "avg_speed_kmh": 40.0}
```

> M3 is also called by the Route Optimizer (M2) as part of its cost function — so selected routes are not just fastest, but most carbon-efficient.

---

## Running locally

```bash
# Install dependencies
pip install fastapi uvicorn xgboost scikit-learn pandas numpy joblib

# Start both endpoints (M1 on 8001, M3 on 8003)
python run_fastapi.py
```

---

## Project context

This is part of a larger 6-layer platform:

```
L1  Data Sources    — GPS simulator, ERP mock, traffic & weather APIs
L2  Ingestion       — Redpanda streaming + Prefect batch
L3  Storage         — TimescaleDB, Redis, MinIO + DeltaLake
L4  ML Layer        — M1 (this repo), M2 Route Optimizer, M3 (this repo), M4 SLA Risk Scorer
L5  Decision Engine — FastAPI + n8n + Groq LLM + Telegram notifications
L6  Visualization   — Next.js + Deck.gl, three role dashboards
```

Full platform repo: [jrbases05-art/blibli-l4-ml](https://github.com/jrbases05-art/blibli-l4-ml)

---

## Tech stack

`Python` `XGBoost` `FastAPI` `COPERT` `Pydantic` `joblib` `pandas` `scikit-learn`