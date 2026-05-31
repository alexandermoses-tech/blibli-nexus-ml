import json
import logging
from kafka import KafkaConsumer
from calculator import estimate

logging.basicConfig(level=logging.INFO)

consumer = KafkaConsumer(
    "trip-completions",
    bootstrap_servers="localhost:9092", 
    value_deserializer=lambda m: json.loads(m.decode('utf-8')),
    auto_offset_reset="earliest",
    group_id="m3-carbon-consumer",
)

logging.info("M3 Carbon Consumer started. Waiting for trip completions...")

for msg in consumer:
    d = msg.value
    try:
        result = estimate(
            vehicle_type=d.get("vehicle_type"),
            distance_km=float(d.get("total_distance_km", 0.0)),
            avg_speed_kmh=float(d.get("avg_speed_kmh", 0.0)),
            load_kg=float(d.get("load_kg", 0.0)),
            max_capacity_kg=float(d.get("max_capacity_kg", 0.0)),
        )
        logging.info(f"Estimated CO2: {result.co2_kg} kg for trip")
        # Nanti tambahkan logika insert ke TimescaleDB di sini
        
    except KeyError as e:
        logging.error(f"Missing expected field in payload {d}: {e}")
    except ValueError as e:
        logging.error(f"Data format error in payload {d}: {e}")
    except Exception as e:
        logging.error(f"Unexpected error processing {d}: {e}")