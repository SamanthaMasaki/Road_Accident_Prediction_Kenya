
# ============================================================
# ROAD SEGMENT GEOGRAPHICAL MAPPING
# Project: AI-Powered Road Accident Prediction and Risk
# Mapping System for Kenya
# ============================================================

from pathlib import Path
import geopandas as gpd
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DATA = ROOT / "data" / "processed"

ROAD_FILE = PROCESSED_DATA / "roads_accident_area.gpkg"

SUMMARY_FILE = (
    PROCESSED_DATA / "road_segment_historical_report_summary.csv"
)

OUTPUT_FILE = (
    PROCESSED_DATA / "road_segments_historical_crash_intensity.gpkg"
)

CSV_OUTPUT = (
    PROCESSED_DATA / "road_segments_historical_crash_intensity.csv"
)

print("=" * 70)
print("ROAD SEGMENT GEOGRAPHICAL MAPPING")
print("=" * 70)

# ------------------------------------------------------------
# 2. CHECK INPUT FILES
# ------------------------------------------------------------

for file_path in [ROAD_FILE, SUMMARY_FILE]:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required input file not found: {file_path}"
        )

print("\nInput files verified.")

# ------------------------------------------------------------
# 3. LOAD HISTORICAL ROAD-SEGMENT SUMMARY
# ------------------------------------------------------------

print("\nLOADING HISTORICAL REPORT SUMMARY")
print("-" * 70)

road_summary = pd.read_csv(
    SUMMARY_FILE,
    dtype={"osm_id": "string"}
)

road_summary["osm_id"] = (
    road_summary["osm_id"].str.strip()
)

print("Road segments in summary:", len(road_summary))
print("Unique OSM IDs:", road_summary["osm_id"].nunique())

if road_summary["osm_id"].duplicated().any():
    raise ValueError(
        "Duplicate OSM IDs found in historical summary."
    )

# ------------------------------------------------------------
# 4. INSPECT ROAD GEOPACKAGE
# ------------------------------------------------------------

print("\nINSPECTING ROAD GEOPACKAGE")
print("-" * 70)

available_layers = gpd.list_layers(ROAD_FILE)

print(available_layers)

if "roads_accident_area" not in available_layers["name"].tolist():
    raise ValueError(
        "Expected roads_accident_area layer not found."
    )

# ------------------------------------------------------------
# 5. LOAD ROAD GEOMETRIES
# ------------------------------------------------------------

print("\nLOADING ROAD GEOMETRIES")
print("-" * 70)

roads = gpd.read_file(
    ROAD_FILE,
    layer="roads_accident_area"
)

print("Road geometry records:", len(roads))
print("Coordinate reference system:", roads.crs)

required_geometry_columns = [
    "osm_id",
    "geometry"
]

for column in required_geometry_columns:
    if column not in roads.columns:
        raise ValueError(
            f"Required geometry column missing: {column}"
        )

# ------------------------------------------------------------
# 6. STANDARDISE OSM IDENTIFIERS
# ------------------------------------------------------------

roads["osm_id"] = (
    roads["osm_id"]
    .astype("string")
    .str.strip()
)

if roads["osm_id"].duplicated().any():
    raise ValueError(
        "Duplicate OSM IDs found in road geometry data."
    )

# ------------------------------------------------------------
# 7. MATCH HISTORICAL REPORTS TO ROAD GEOMETRIES
# ------------------------------------------------------------

print("\nMATCHING ROAD SEGMENTS")
print("-" * 70)

matched_roads = roads.merge(
    road_summary,
    on="osm_id",
    how="inner",
    validate="one_to_one"
)

print("Matched road segments:", len(matched_roads))
print(
    "Unmatched historical road segments:",
    len(road_summary) - len(matched_roads)
)

# ------------------------------------------------------------
# 8. VERIFY GEOMETRIES
# ------------------------------------------------------------

print("\nGEOMETRY QUALITY CHECK")
print("-" * 70)

print(
    "Missing geometries:",
    matched_roads.geometry.isna().sum()
)

print(
    "Empty geometries:",
    matched_roads.geometry.is_empty.sum()
)

print(
    "Invalid geometries:",
    (~matched_roads.geometry.is_valid).sum()
)

# Remove only missing and empty geometries.
matched_roads = matched_roads[
    matched_roads.geometry.notna()
    & ~matched_roads.geometry.is_empty
].copy()

# ------------------------------------------------------------
# 9. CREATE REPORT INTENSITY CATEGORIES
# ------------------------------------------------------------

matched_roads["reported_crash_intensity"] = pd.cut(
    matched_roads["reported_crash_count"],
    bins=[0, 1, 5, 20, np.inf],
    labels=[
        "1 report",
        "2-5 reports",
        "6-20 reports",
        "More than 20 reports"
    ],
    include_lowest=True
)

# These categories describe historical reported crashes,
# not calibrated road safety or accident probabilities.

# ------------------------------------------------------------
# 10. CALCULATE ROAD LENGTH
# ------------------------------------------------------------

print("\nCALCULATING ROAD SEGMENT LENGTHS")
print("-" * 70)

if matched_roads.crs is None:
    raise ValueError(
        "Road geometries have no CRS. Cannot calculate lengths."
    )

# Reproject to UTM Zone 37S for approximate metric lengths
metric_roads = matched_roads.to_crs("EPSG:32737")

matched_roads["segment_length_m"] = (
    metric_roads.geometry.length
)

print(
    "Median segment length (m):",
    round(matched_roads["segment_length_m"].median(), 2)
)

# ------------------------------------------------------------
# 11. CREATE FINAL MAPPING DATASET
# ------------------------------------------------------------

print("\nPREPARING FINAL MAPPING DATASET")
print("-" * 70)

print("Matched road segments:", len(matched_roads))

# ------------------------------------------------------------
# 12. SAVE GEOGRAPHICAL OUTPUT
# ------------------------------------------------------------

print("\nSAVING GEOGRAPHICAL DATASETS")
print("-" * 70)

if OUTPUT_FILE.exists():
    OUTPUT_FILE.unlink()

matched_roads.to_file(
    OUTPUT_FILE,
    layer="road_segment_crash_intensity",
    driver="GPKG",
    index=False
)

# Save a CSV version without geometry
matched_roads.drop(
    columns="geometry"
).to_csv(
    CSV_OUTPUT,
    index=False
)

# ------------------------------------------------------------
# 13. FINAL VALIDATION
# ------------------------------------------------------------

print("\nFINAL VALIDATION")
print("=" * 70)

print("Final mapped road segments:", len(matched_roads))

print(
    "Total historical reported crashes:",
    matched_roads["reported_crash_count"].sum()
)

print(
    "Duplicate OSM IDs:",
    matched_roads["osm_id"].duplicated().sum()
)

print(
    "Missing geometries:",
    matched_roads.geometry.isna().sum()
)

print("\nOUTPUT FILES")
print("-" * 70)
print("GeoPackage:", OUTPUT_FILE)
print("CSV:", CSV_OUTPUT)

print("\nSUCCESS: ROAD SEGMENT GEOGRAPHICAL MAPPING COMPLETED.")
