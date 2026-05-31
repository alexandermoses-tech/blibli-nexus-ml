import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, precision_score

df = pd.read_csv("m1_training_data.csv")
print("Semua kolom:", df.columns.tolist())
print("Shape:", df.shape)

target = "sla_breached"

drop_cols = [
    "trip_id", "order_id",                        # identifiers
    "driver_id", "vehicle_id",                    # identifiers
    "route_id", "origin_hub_id", "destination_hub_id",  # identifiers
    "departure_time", "sla_deadline",             # time leaks
    "actual_arrival_time",                        # FATAL LEAK — tidak ada saat inferensi
    target
]

# Drop hanya kolom yang benar-benar ada di CSV
drop_cols = [c for c in drop_cols if c in df.columns]

X = df.drop(columns=drop_cols)
y = df[target]

print("Feature columns:", X.columns.tolist())
print("Class distribution:\n", y.value_counts())

# Encode semua kolom object yang tersisa
force_numeric = ["stops", "distance_matrix_km", "duration_matrix_min"]
for col in force_numeric:
    if col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
X = X.fillna(X.median(numeric_only=True))
cat_cols = X.select_dtypes(include="object").columns.tolist()
print("Encoding kolom:", cat_cols)
force_numeric = ["stops", "distance_matrix_km", "duration_matrix_min"]
for col in force_numeric:
    if col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
X.columns = X.columns.str.replace(r"[\[\]<]", "", regex=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scale_weight = (len(y_train) - y_train.sum()) / y_train.sum()

model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.03,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.7,
    gamma=1,
    scale_pos_weight=scale_weight,
    random_state=42,
    eval_metric="logloss"
)



model.fit(X_train, y_train)

from sklearn.metrics import precision_score, f1_score
import numpy as np

y_prob = model.predict_proba(X_test)[:, 1]

# Cari threshold optimal
DECISION_THRESHOLD = 0.63

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)

f1        = f1_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)

print(f"Decision Threshold: {DECISION_THRESHOLD:.2f}")

print(f"\nF1 Score:  {f1:.3f}  (Target: >= 0.82)")
print(f"Precision: {precision:.3f}  (Target: >= 0.85)")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

import joblib
import os
os.makedirs("ml/m1_delay/artifacts", exist_ok=True)
joblib.dump(model, "ml/m1_delay/artifacts/xgb_model.pkl")
joblib.dump(DECISION_THRESHOLD, "ml/m1_delay/artifacts/threshold.pkl")
print("Model saved.")