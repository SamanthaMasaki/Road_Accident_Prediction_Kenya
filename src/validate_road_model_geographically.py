
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "road_segments_historical_crash_intensity.csv"
)

REPORT_DIR = ROOT / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("GEOGRAPHICAL VALIDATION OF ROAD INTENSITY MODEL")
print("=" * 65)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)

required = [
    "median_report_latitude",
    "median_report_longitude",
    "reported_crash_intensity",
    "road_class",
    "oneway",
    "bridge",
    "tunnel",
    "maxspeed_numeric",
    "segment_length_m"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(
    subset=[
        "median_report_latitude",
        "median_report_longitude",
        "reported_crash_intensity"
    ]
).copy()

df["maxspeed_numeric"] = (
    df["maxspeed_numeric"].replace(0, np.nan)
)

# --------------------------------------------------
# 2. CREATE GEOGRAPHICAL GROUPS
# --------------------------------------------------

# Approximate one-kilometre grid cells.
# Latitude and longitude are converted to approximate
# kilometre-based grid indices.

lat_km = df["median_report_latitude"] * 111.0

lon_km = (
    df["median_report_longitude"]
    * 111.0
    * np.cos(
        np.radians(df["median_report_latitude"])
    )
)

df["geo_lat_group"] = np.floor(lat_km).astype(int)
df["geo_lon_group"] = np.floor(lon_km).astype(int)

df["geo_group"] = (
    df["geo_lat_group"].astype(str)
    + "_"
    + df["geo_lon_group"].astype(str)
)

print("\nGEOGRAPHICAL GROUPS")
print("Total road segments:", len(df))
print("Unique geographical cells:", df["geo_group"].nunique())

group_counts = df["geo_group"].value_counts()

print("\nLargest geographical groups:")
print(group_counts.head(10))

# --------------------------------------------------
# 3. SELECT A HELD-OUT GEOGRAPHICAL GROUP
# --------------------------------------------------

# Choose the largest cell with at least 20 segments
# so that the test group has a useful sample size.

eligible_groups = group_counts[group_counts >= 20]

if len(eligible_groups) == 0:
    raise ValueError(
        "No geographical cell has at least 20 segments. "
        "Use a larger geographical grid."
    )

held_out_group = eligible_groups.index[0]

test_mask = df["geo_group"] == held_out_group

train_df = df.loc[~test_mask].copy()
test_df = df.loc[test_mask].copy()

print("\nGEOGRAPHICAL SPLIT")
print("Held-out cell:", held_out_group)
print("Training records:", len(train_df))
print("Testing records:", len(test_df))

# --------------------------------------------------
# 4. DEFINE MODEL FEATURES
# --------------------------------------------------

categorical_features = [
    "road_class",
    "oneway",
    "bridge",
    "tunnel"
]

numeric_features = [
    "maxspeed_numeric",
    "segment_length_m"
]

features = categorical_features + numeric_features

X_train = train_df[features]
y_train = train_df["reported_crash_intensity"]

X_test = test_df[features]
y_test = test_df["reported_crash_intensity"]

# --------------------------------------------------
# 5. CHECK TARGET CLASS AVAILABILITY
# --------------------------------------------------

print("\nTRAINING TARGET CLASSES")
print(y_train.value_counts())

print("\nTEST TARGET CLASSES")
print(y_test.value_counts())

if y_train.nunique() < 2:
    raise ValueError(
        "Insufficient target classes in training data."
    )

# --------------------------------------------------
# 6. BUILD PIPELINE
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    )
                )
            ]),
            categorical_features
        ),
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features
        )
    ]
)

model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        ExtraTreesClassifier(
            n_estimators=600,
            max_features=0.8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    )
])

# --------------------------------------------------
# 7. TRAIN AND EVALUATE
# --------------------------------------------------

print("\nTRAINING ON OTHER GEOGRAPHICAL CELLS...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    predictions
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

print("\nGEOGRAPHICAL VALIDATION RESULTS")
print("=" * 65)

print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

results = pd.DataFrame({
    "actual": y_test.values,
    "predicted": predictions,
    "geo_group": test_df["geo_group"].values
})

results.to_csv(
    REPORT_DIR / "geographical_validation_predictions.csv",
    index=False
)

summary = {
    "validation_type": "Single held-out geographical grid cell",
    "held_out_group": str(held_out_group),
    "training_records": int(len(train_df)),
    "testing_records": int(len(test_df)),
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_accuracy),
    "macro_f1": float(macro_f1),
    "features": features,
    "interpretation": (
        "Exploratory geographical validation. "
        "One held-out grid cell does not establish "
        "generalisation across Kenya."
    )
}

import json

with open(
    REPORT_DIR / "geographical_validation_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\nRESULTS SAVED")
print("geographical_validation_predictions.csv")
print("geographical_validation_metrics.json")

print("\nGEOGRAPHICAL VALIDATION COMPLETED")
