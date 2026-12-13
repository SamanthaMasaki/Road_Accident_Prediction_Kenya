
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "ma3route_cleaned.csv"

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "evaluated_monthly_report_forecast_model.joblib"
)

CONFIG_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "reports"
    / "notebook9_evaluation_configuration.json"
)


# --------------------------------------------------
# MODEL FEATURES
# --------------------------------------------------

FEATURE_COLUMNS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_mean_12",
    "rolling_std_3",
    "month",
    "month_sin",
    "month_cos",
    "time_index",
]


# --------------------------------------------------
# LOAD CONFIGURATION
# --------------------------------------------------

def load_configuration():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        configuration = json.load(file)

    if configuration["features"] != FEATURE_COLUMNS:
        raise ValueError(
            "Model configuration features do not match "
            "the forecasting engine."
        )

    return configuration


# --------------------------------------------------
# CREATE MONTHLY HISTORICAL SERIES
# --------------------------------------------------

def load_monthly_counts():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    accidents = pd.read_csv(DATA_PATH)

    accidents["crash_datetime"] = pd.to_datetime(
        accidents["crash_datetime"],
        errors="coerce"
    )

    accidents = accidents.dropna(
        subset=["crash_datetime"]
    )

    if accidents.empty:
        raise ValueError(
            "No valid accident dates were found."
        )

    accidents["year_month"] = (
        accidents["crash_datetime"].dt.to_period("M")
    )

    monthly_counts = (
        accidents.groupby("year_month")
        .size()
        .rename("reported_crash_count")
        .to_frame()
    )

    monthly_counts.index = (
        monthly_counts.index.to_timestamp()
    )

    complete_index = pd.date_range(
        start=monthly_counts.index.min(),
        end=monthly_counts.index.max(),
        freq="MS"
    )

    monthly_counts = monthly_counts.reindex(
        complete_index,
        fill_value=0
    )

    monthly_counts.index.name = "month"

    return monthly_counts[
        "reported_crash_count"
    ].astype(float)


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

def create_features(series):

    features = pd.DataFrame(
        index=series.index
    )

    features["lag_1"] = series.shift(1)
    features["lag_2"] = series.shift(2)
    features["lag_3"] = series.shift(3)
    features["lag_6"] = series.shift(6)
    features["lag_12"] = series.shift(12)

    features["rolling_mean_3"] = (
        series.shift(1)
        .rolling(window=3)
        .mean()
    )

    features["rolling_mean_6"] = (
        series.shift(1)
        .rolling(window=6)
        .mean()
    )

    features["rolling_mean_12"] = (
        series.shift(1)
        .rolling(window=12)
        .mean()
    )

    features["rolling_std_3"] = (
        series.shift(1)
        .rolling(window=3)
        .std()
    )

    features["month"] = features.index.month

    features["month_sin"] = np.sin(
        2 * np.pi * features["month"] / 12
    )

    features["month_cos"] = np.cos(
        2 * np.pi * features["month"] / 12
    )

    features["time_index"] = np.arange(
        len(features)
    )

    return features



def generate_forecast(target_month=None):

    monthly_counts = load_monthly_counts()
    configuration = load_configuration()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "predict"):
        raise TypeError(
            "The saved model does not support prediction."
        )

    historical_end = monthly_counts.index.max()

    # Default: forecast the month immediately after the data.
    if target_month is None:
        target_month = historical_end + pd.offsets.MonthBegin(1)
    else:
        target_month = (
            pd.Timestamp(target_month)
            .to_period("M")
            .to_timestamp()
        )

    if target_month <= historical_end:
        raise ValueError(
            f"Select a month after {historical_end.strftime('%B %Y')}."
        )

    # Determine how many months ahead the requested forecast is.
    forecast_dates = pd.date_range(
        start=historical_end + pd.offsets.MonthBegin(1),
        end=target_month,
        freq="MS"
    )

    extended_series = monthly_counts.copy()

    forecast_path = []
    final_prediction_input = None
    prediction = None

    # Recursive multi-step forecasting.
    for forecast_date in forecast_dates:

        extended_series.loc[forecast_date] = np.nan

        future_features = create_features(extended_series)

        prediction_input = future_features.loc[
            [forecast_date],
            FEATURE_COLUMNS
        ]

        if prediction_input.isna().any().any():
            raise ValueError(
                f"Missing forecast features for "
                f"{forecast_date.strftime('%B %Y')}."
            )

        prediction = float(
            model.predict(prediction_input)[0]
        )

        # Report counts cannot be negative.
        prediction = max(0, prediction)

        # Save the prediction so it becomes an input
        # for the following month's forecast.
        extended_series.loc[forecast_date] = prediction

        forecast_path.append({
            "forecast_month": forecast_date.strftime("%B %Y"),
            "predicted_reported_crash_count": prediction,
            "rounded_prediction": int(round(prediction))
        })

        final_prediction_input = prediction_input.copy()

    horizon = len(forecast_dates)

    result = {
        "forecast_month": target_month.strftime("%B %Y"),
        "forecast_month_date": target_month.strftime("%Y-%m-%d"),
        "predicted_reported_crash_count": prediction,
        "rounded_prediction": int(round(prediction)),
        "forecast_horizon_months": horizon,
        "forecast_method": (
            "Recursive multi-step Ridge Regression"
            if horizon > 1
            else "One-step-ahead Ridge Regression"
        ),
        "model": "Ridge Regression with StandardScaler",
        "historical_start": str(monthly_counts.index.min().date()),
        "historical_end": str(historical_end.date()),
        "historical_observations": int(len(monthly_counts)),
        "source": "Ma3Route reported crash dataset",
        "features": final_prediction_input.iloc[0].to_dict(),
        "forecast_path": forecast_path,
        "holdout_mae": configuration["holdout_metrics"]["MAE"],
        "holdout_rmse": configuration["holdout_metrics"]["RMSE"],
        "holdout_wape_percent": configuration["holdout_metrics"]["WAPE_percent"],
        "forecast_interpretation": (
            "Forecast of reported crash records only. "
            "It is not a count of all actual crashes "
            "or a road-level accident probability. "
            "Multi-step forecasts use previous predicted "
            "values and become increasingly uncertain."
        )
    }

    return result


# --------------------------------------------------
# HISTORICAL DATA FOR DASHBOARD CHARTS
# --------------------------------------------------

def get_historical_data():

    monthly_counts = load_monthly_counts()

    return monthly_counts.rename(
        "reported_crash_count"
    ).reset_index()


# --------------------------------------------------
# TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("MONTHLY ACCIDENT FORECASTING ENGINE")
    print("=" * 60)

    result = generate_forecast()

    print("\nFORECAST RESULT")

    for key, value in result.items():

        if key != "features":
            print(f"{key}: {value}")

    print("\nFORECAST FEATURES")

    for feature, value in result["features"].items():
        print(f"{feature}: {value}")

    print("\nENGINE TEST COMPLETED SUCCESSFULLY.")
