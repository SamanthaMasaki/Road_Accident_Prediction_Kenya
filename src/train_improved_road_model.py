
from pathlib import Path
import json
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
    f1_score
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "road_segments_historical_crash_intensity.csv"
)

MODEL_FILE = ROOT / "models" / "improved_road_intensity_model.joblib"

REPORT_DIR = ROOT / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

# Convert zero speed limits to missing.
df["maxspeed_numeric"] = df["maxspeed_numeric"].replace(0, np.nan)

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

X = df[features].copy()
y = df["reported_crash_intensity"].copy()

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ))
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
    ("classifier", ExtraTreesClassifier(
        n_estimators=600,
        max_features=0.8,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# Holdout evaluation.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
balanced_accuracy = balanced_accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test, predictions,
    average="macro",
    zero_division=0
)

print("=" * 65)
print("IMPROVED ROAD INTENSITY MODEL")
print("=" * 65)

print(f"\nAccuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test, predictions,
    zero_division=0
))

# Cross-validation on the complete dataset.
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="f1_macro",
    n_jobs=1
)

print("\n5-FOLD CROSS-VALIDATION")
print("Fold scores:", np.round(cv_scores, 4))
print(f"Mean macro F1: {cv_scores.mean():.4f}")
print(f"Standard deviation: {cv_scores.std():.4f}")

# Refit on all available segments for future exploratory use.
model.fit(X, y)

joblib.dump(model, MODEL_FILE)

results = {
    "model": "Improved Extra Trees",
    "features": features,
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_accuracy),
    "macro_f1": float(macro_f1),
    "cross_validation_macro_f1_mean": float(cv_scores.mean()),
    "cross_validation_macro_f1_std": float(cv_scores.std()),
    "training_records": int(len(df)),
    "limitations": [
        "Predicts historical reported crash intensity categories.",
        "Does not predict calibrated accident probabilities.",
        "The data is concentrated around Nairobi and nearby areas.",
        "No traffic exposure adjustment is available.",
        "Random train-test splitting does not test geographic generalisation."
    ]
}

with open(
    REPORT_DIR / "improved_road_model_evaluation.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4)

print("\nMODEL SAVED:")
print(MODEL_FILE)

print("\nIMPROVED MODEL TRAINING COMPLETED")
