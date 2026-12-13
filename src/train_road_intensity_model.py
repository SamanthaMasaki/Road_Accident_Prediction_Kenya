
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "road_segments_historical_crash_intensity.csv"
)

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "outputs" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "road_segment_intensity_model.joblib"
METRICS_FILE = REPORT_DIR / "road_segment_model_evaluation.json"

print("=" * 65)
print("ROAD-SEGMENT CRASH-INTENSITY MODEL TRAINING")
print("=" * 65)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)

target = "reported_crash_intensity"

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

required_columns = features + [target]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df = df.dropna(subset=[target]).copy()

X = df[features].copy()
y = df[target].copy()

print("\nDATASET")
print("Road segments:", len(df))
print("Features:", len(features))
print("Target:", target)

print("\nTARGET DISTRIBUTION")
print(y.value_counts())

# --------------------------------------------------
# 3. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDATA SPLIT")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", categorical_pipeline,
         categorical_features),
        ("numeric", numeric_pipeline,
         numeric_features)
    ]
)

# --------------------------------------------------
# 5. BUILD MODEL
# --------------------------------------------------

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            ExtraTreesClassifier(
                n_estimators=400,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

# --------------------------------------------------
# 6. TRAIN MODEL
# --------------------------------------------------

print("\nTRAINING MODEL...")
model.fit(X_train, y_train)

print("Training completed.")

# --------------------------------------------------
# 7. MAKE TEST PREDICTIONS
# --------------------------------------------------

y_pred = model.predict(X_test)

# Baseline: always predict the most common training class.
baseline_prediction = np.repeat(
    y_train.mode().iloc[0],
    len(y_test)
)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_prediction
)

# --------------------------------------------------
# 8. EVALUATE MODEL
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

balanced_accuracy = balanced_accuracy_score(
    y_test, y_pred
)

macro_precision = precision_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

labels = sorted(y.unique())

matrix = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\n" + "=" * 65)
print("MODEL EVALUATION RESULTS")
print("=" * 65)

print(f"Baseline accuracy: {baseline_accuracy:.4f}")
print(f"Model accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")
print(f"Macro precision: {macro_precision:.4f}")
print(f"Macro recall: {macro_recall:.4f}")
print(f"Macro F1-score: {macro_f1:.4f}")

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")
print("Class order:", labels)
print(matrix)

# --------------------------------------------------
# 9. SAVE TRAINED MODEL
# --------------------------------------------------

joblib.dump(model, MODEL_FILE)

print("\nMODEL SAVED:")
print(MODEL_FILE)

# --------------------------------------------------
# 10. SAVE EVALUATION RESULTS
# --------------------------------------------------

results = {
    "model_name": "Extra Trees Classifier",
    "target": target,
    "task": "Four-class historical reported crash intensity",
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "total_records": int(len(df)),
    "features": features,
    "categorical_features": categorical_features,
    "numeric_features": numeric_features,
    "baseline_accuracy": float(baseline_accuracy),
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_accuracy),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
    "class_labels": labels,
    "confusion_matrix": matrix.tolist(),
    "classification_report": report,
    "split_method": "Stratified random 80/20 split",
    "random_state": 42,
    "limitations": [
        "Predictions concern historical reported crash intensity, not accident probability.",
        "Crash reports are concentrated around Nairobi and nearby areas.",
        "Results may reflect reporting coverage and road characteristics.",
        "Random splitting does not provide an independent geographical test.",
        "Traffic exposure data was not available."
    ]
}

with open(METRICS_FILE, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\nEVALUATION FILE SAVED:")
print(METRICS_FILE)

print("\n" + "=" * 65)
print("ROAD-SEGMENT MODEL TRAINING COMPLETED")
print("=" * 65)
