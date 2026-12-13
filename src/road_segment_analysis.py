
# ============================================================
# ROAD SEGMENT HISTORICAL CRASH ANALYSIS
# Project: AI-Powered Road Accident Prediction and Risk
# Mapping System for Kenya
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DATA = ROOT / "data" / "processed"

INPUT_FILE = (
    PROCESSED_DATA / "reported_crash_feature_dataset.csv"
)

OUTPUT_FILE = (
    PROCESSED_DATA / "road_segment_historical_report_summary.csv"
)

YEARLY_OUTPUT_FILE = (
    PROCESSED_DATA / "road_segment_yearly_report_counts.csv"
)

print("=" * 65)
print("ROAD SEGMENT HISTORICAL CRASH ANALYSIS")
print("=" * 65)

# ------------------------------------------------------------
# 2. CHECK INPUT FILE
# ------------------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input dataset not found: {INPUT_FILE}"
    )

print("\nInput dataset found:")
print(INPUT_FILE)

# ------------------------------------------------------------
# 3. LOAD FEATURE DATASET
# ------------------------------------------------------------

accidents = pd.read_csv(INPUT_FILE)

print("\nORIGINAL DATASET")
print("-" * 65)
print("Records:", len(accidents))
print("Features:", len(accidents.columns))

# ------------------------------------------------------------
# 4. CHECK REQUIRED COLUMNS
# ------------------------------------------------------------

required_columns = [
    "crash_id",
    "osm_id",
    "crash_datetime",
    "road_class",
    "maxspeed_numeric",
    "is_oneway",
    "is_bridge",
    "is_tunnel",
    "distance_to_road_m"
]

missing_columns = [
    column
    for column in required_columns
    if column not in accidents.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )

# ------------------------------------------------------------
# 5. PREPARE DATA
# ------------------------------------------------------------

accidents["osm_id"] = (
    accidents["osm_id"]
    .astype("string")
    .str.strip()
)

accidents["crash_datetime"] = pd.to_datetime(
    accidents["crash_datetime"],
    errors="coerce"
)

# Remove records without a usable road ID or crash ID
accidents = accidents.dropna(
    subset=["crash_id", "osm_id"]
).copy()

# Derive calendar year from the crash timestamp
accidents["analysis_year"] = (
    accidents["crash_datetime"].dt.year
)

if accidents["crash_id"].duplicated().any():
    raise ValueError(
        "Duplicate crash IDs detected. Investigate before aggregation."
    )

print("\nDATA PREPARATION")
print("-" * 65)
print("Usable accident records:", len(accidents))
print("Unique crash IDs:", accidents["crash_id"].nunique())
print("Unique matched road segments:", accidents["osm_id"].nunique())
print("Missing crash dates:", accidents["crash_datetime"].isna().sum())

# ------------------------------------------------------------
# 6. HELPER FUNCTION FOR ROAD ATTRIBUTES
# ------------------------------------------------------------

def most_common_value(series):
    """Return the most frequently occurring non-missing value."""
    values = series.dropna()

    if values.empty:
        return np.nan

    modes = values.mode()

    if modes.empty:
        return np.nan

    return modes.iloc[0]


# ------------------------------------------------------------
# 7. AGGREGATE ACCIDENTS BY ROAD SEGMENT
# ------------------------------------------------------------

print("\nAGGREGATING ACCIDENT REPORTS BY ROAD SEGMENT")
print("-" * 65)

aggregation_rules = {
    "reported_crash_count": (
        "crash_id", "nunique"
    ),

    "first_reported_crash": (
        "crash_datetime", "min"
    ),

    "last_reported_crash": (
        "crash_datetime", "max"
    ),

    "active_calendar_years": (
        "analysis_year", "nunique"
    ),

    "road_class": (
        "road_class", most_common_value
    ),

    "maxspeed_numeric": (
        "maxspeed_numeric", "median"
    ),

    "is_oneway": (
        "is_oneway", most_common_value
    ),

    "is_bridge": (
        "is_bridge", most_common_value
    ),

    "is_tunnel": (
        "is_tunnel", most_common_value
    ),

    "median_distance_to_road_m": (
        "distance_to_road_m", "median"
    ),

    "median_report_latitude": (
        "latitude", "median"
    ),

    "median_report_longitude": (
        "longitude", "median"
    )
}

# Add available road names and references
if "name" in accidents.columns:
    aggregation_rules["road_name"] = (
        "name", most_common_value
    )

if "ref" in accidents.columns:
    aggregation_rules["road_reference"] = (
        "ref", most_common_value
    )

# Aggregate text-derived crash indicators
keyword_columns = [
    "contains_fatality_words",
    "contains_pedestrian_words",
    "contains_matatu_words",
    "contains_motorcycle_words"
]

for column in keyword_columns:
    if column in accidents.columns:
        aggregation_rules[f"{column}_report_count"] = (
            column, "sum"
        )

road_segments = (
    accidents
    .groupby("osm_id")
    .agg(**aggregation_rules)
    .reset_index()
)

# ------------------------------------------------------------
# 8. ADD REPORT-COUNT CATEGORIES
# ------------------------------------------------------------

road_segments["reported_crash_intensity"] = pd.cut(
    road_segments["reported_crash_count"],
    bins=[0, 1, 5, 20, np.inf],
    labels=[
        "1 report",
        "2-5 reports",
        "6-20 reports",
        "More than 20 reports"
    ],
    include_lowest=True
)

# These categories describe historical report counts,
# NOT calibrated accident probabilities or safety levels.

# ------------------------------------------------------------
# 9. CREATE YEARLY ROAD-SEGMENT REPORT COUNTS
# ------------------------------------------------------------

print("\nCREATING YEARLY ROAD-SEGMENT REPORT COUNTS")
print("-" * 65)

yearly_counts = (
    accidents
    .dropna(subset=["analysis_year"])
    .groupby(["osm_id", "analysis_year"])
    .agg(
        reported_crash_count=("crash_id", "nunique")
    )
    .reset_index()
)

yearly_counts = yearly_counts.sort_values(
    ["osm_id", "analysis_year"]
)

# ------------------------------------------------------------
# 10. SORT HISTORICAL ROAD-SEGMENT SUMMARY
# ------------------------------------------------------------

road_segments = road_segments.sort_values(
    "reported_crash_count",
    ascending=False
).reset_index(drop=True)

# Add a descriptive ranking based only on observed reports
road_segments["historical_report_rank"] = (
    road_segments["reported_crash_count"]
    .rank(method="min", ascending=False)
    .astype(int)
)

# ------------------------------------------------------------
# 11. SAVE OUTPUT DATASETS
# ------------------------------------------------------------

road_segments.to_csv(
    OUTPUT_FILE,
    index=False
)

yearly_counts.to_csv(
    YEARLY_OUTPUT_FILE,
    index=False
)

# ------------------------------------------------------------
# 12. VALIDATE RESULTS
# ------------------------------------------------------------

print("\nROAD-SEGMENT ANALYSIS RESULTS")
print("=" * 65)

print("Original usable crash records:", len(accidents))
print("Road segments generated:", len(road_segments))
print("Yearly road-segment records:", len(yearly_counts))

print(
    "Total aggregated reported crashes:",
    road_segments["reported_crash_count"].sum()
)

print(
    "Duplicate road IDs:",
    road_segments["osm_id"].duplicated().sum()
)

print(
    "Missing road IDs:",
    road_segments["osm_id"].isna().sum()
)

print("\nHISTORICAL REPORT INTENSITY DISTRIBUTION")
print("-" * 65)

print(
    road_segments["reported_crash_intensity"]
    .value_counts()
    .sort_index()
)

# Ensure the aggregation accounts for every usable crash record
assert (
    road_segments["reported_crash_count"].sum()
    == accidents["crash_id"].nunique()
), "Aggregated crash count does not match source records."

assert road_segments["osm_id"].is_unique, (
    "Duplicate road segment IDs found."
)

assert road_segments["osm_id"].notna().all(), (
    "Missing road segment IDs found."
)

# ------------------------------------------------------------
# 13. DISPLAY TOP REPORTED ROAD SEGMENTS
# ------------------------------------------------------------

display_columns = [
    "osm_id",
    "road_name",
    "road_class",
    "reported_crash_count",
    "first_reported_crash",
    "last_reported_crash",
    "reported_crash_intensity"
]

display_columns = [
    column
    for column in display_columns
    if column in road_segments.columns
]

print("\nTOP 15 ROAD SEGMENTS BY REPORTED CRASH COUNT")
print("-" * 65)

print(
    road_segments[display_columns]
    .head(15)
    .to_string(index=False)
)

# ------------------------------------------------------------
# 14. OUTPUT FILE CONFIRMATION
# ------------------------------------------------------------

print("\nOUTPUT FILES SAVED")
print("=" * 65)

print("Road-segment summary:")
print(OUTPUT_FILE)

print("\nYearly road-segment report counts:")
print(YEARLY_OUTPUT_FILE)

print("\nSUCCESS: ROAD-SEGMENT HISTORICAL ANALYSIS COMPLETED.")
