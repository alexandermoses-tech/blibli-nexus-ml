import requests
import pandas as pd

# M1 + M3 Training Data
print("Downloading data from ERP Mock...")
resp = requests.get("http://localhost:8001/training-data?n=3000")
data = resp.json()

df = pd.DataFrame(data["records"])
# Save ke direktori tempat script dijalankan
df.to_csv("m1_training_data.csv", index=False)

print(f"Selesai! Downloaded {len(df)} rows.")
print(f"Breach rate di data ini: {data['breach_rate']}")