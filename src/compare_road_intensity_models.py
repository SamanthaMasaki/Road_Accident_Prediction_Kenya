
from pathlib import Path
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    RandomForestRegressor
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "road_segments_historical_crash_intensity.csv"
)

OUTPUT_FILE = (
    ROOT / "outputs" / "reports"
    / "road_model_comparison.csv"
)

df = pd.read_csv(DATA_FILE)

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

X = df[features]
y = df["reported_crash_intensity"]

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
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        )
    ]
)

models = {
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=400,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "HistGradient Boosting": HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42
    )
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "macro_f1": "f1_macro"
}

results = []

print("=" * 65)
print("ROAD INTENSITY MODEL COMPARISON")
print("=" * 65)

for name, classifier in models.items():

    print(f"\nEvaluating {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    results.append({
        "model": name,
        "accuracy_mean": scores["test_accuracy"].mean(),
        "accuracy_std": scores["test_accuracy"].std(),
        "balanced_accuracy_mean":
            scores["test_balanced_accuracy"].mean(),
        "macro_f1_mean": scores["test_macro_f1"].mean(),
        "macro_f1_std": scores["test_macro_f1"].std()
    })

    print(
        f"Macro F1: "
        f"{scores['test_macro_f1'].mean():.4f}"
    )

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "macro_f1_mean",
    ascending=False
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

comparison.to_csv(OUTPUT_FILE, index=False)

print("\nFINAL COMPARISON")
print(comparison.to_string(index=False))

print("\nSaved:", OUTPUT_FILE)
print("\nCOMPARISON COMPLETED")
