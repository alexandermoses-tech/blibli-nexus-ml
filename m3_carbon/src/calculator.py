from dataclasses import dataclass

COPERT_BASE = {
    "motorcycle": 0.05,
    "car":        0.12,
    "truck":      0.55,
}

FUEL_EFFICIENCY = {
    "motorcycle": 45.0,
    "car":        15.0,
    "truck":       8.0,
}

# Speed correction polynomial coefficients per vehicle type
# Fitted to COPERT curve: minimum emission at ~80 km/h for cars,
# ~60 km/h for trucks, ~50 km/h for motorcycles
SPEED_POLY = {
    "motorcycle": [0.00008, -0.008,  1.18],
    "car":        [0.00006, -0.009,  1.22],
    "truck":      [0.00005, -0.007,  1.20],
}

def _speed_correction(vehicle_type: str, avg_speed_kmh: float) -> float:
    a, b, c = SPEED_POLY[vehicle_type]
    correction = a * avg_speed_kmh**2 + b * avg_speed_kmh + c
    return max(0.8, correction)  # floor at 0.8, never reduce by more than 20%

def _load_correction(load_kg: float, max_capacity_kg: float) -> float:
    if max_capacity_kg <= 0:
        return 1.0
    ratio = min(load_kg / max_capacity_kg, 1.0)
    return 1.0 + 0.15 * ratio

@dataclass
class CarbonEstimate:
    co2_kg: float
    co2_per_km: float
    vehicle_type: str
    distance_km: float
    avg_speed_kmh: float

def estimate(
    vehicle_type: str,
    distance_km: float,
    avg_speed_kmh: float,
    load_kg: float,
    max_capacity_kg: float,
) -> CarbonEstimate:
    if vehicle_type not in COPERT_BASE:
        raise ValueError(f"Unknown vehicle_type: {vehicle_type}")

    base      = COPERT_BASE[vehicle_type]
    speed_c   = _speed_correction(vehicle_type, avg_speed_kmh)
    load_c    = _load_correction(load_kg, max_capacity_kg)
    co2_kg    = base * distance_km * speed_c * load_c

    return CarbonEstimate(
        co2_kg=round(co2_kg, 4),
        co2_per_km=round(co2_kg / distance_km, 6) if distance_km > 0 else 0.0,
        vehicle_type=vehicle_type,
        distance_km=distance_km,
        avg_speed_kmh=avg_speed_kmh,
    )