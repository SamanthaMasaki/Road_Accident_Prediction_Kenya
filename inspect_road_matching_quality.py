
from pathlib import Path
import pandas as pd
import pyogrio

ROOT = Path(__file__).resolve().parent

FILE = ROOT / "data" / "processed" / "accidents_roads_integrated.csv"

print("=" * 75)
print("ROAD MATCHING QUALITY ASSESSMENT")
print("=" * 75)

# ---------------------------------------------------------
# 1. LOAD INTEGRATED ACCIDENT DATA
# ---------------------------------------------------------

df = pd.read_csv(FILE, low_memory=False)

print("\n1. DATA OVERVIEW")
print("-" * 75)

print("Total crash records:", len(df))
print("Unique crash IDs:", df["crash_id"].nunique())
print("Unique matched road IDs:", df["osm_id"].nunique())

# ---------------------------------------------------------
# 2. ROAD MATCHING DISTANCE
# ---------------------------------------------------------

print("\n2. DISTANCE TO MATCHED ROAD (METRES)")
print("-" * 75)

print(df["distance_to_road_m"].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
).to_string())

distance_groups = pd.cut(
    df["distance_to_road_m"],
    bins=[-1, 5, 10, 25, 50, 100, float("inf")],
    labels=[
        "0-5 metres",
        "5-10 metres",
        "10-25 metres",
        "25-50 metres",
        "50-100 metres",
        "Over 100 metres"
    ]
)

print("\nDistance group counts:")
print(distance_groups.value_counts(sort=False).to_string())

print("\nDistance group percentages:")
print(
    (distance_groups.value_counts(normalize=True, sort=False) * 100)
    .round(2)
    .to_string()
)

# ---------------------------------------------------------
# 3. CRASHES PER MATCHED ROAD
# ---------------------------------------------------------

print("\n3. CRASH RECORDS PER MATCHED ROAD")
print("-" * 75)

crashes_per_road = (
    df.groupby("osm_id")
    .agg(
        crash_records=("crash_id", "nunique"),
        road_class=("fclass", "first"),
        road_name=("name", "first"),
        distance_mean_m=("distance_to_road_m", "mean"),
        distance_max_m=("distance_to_road_m", "max")
    )
    .reset_index()
)

print("Unique matched roads:", len(crashes_per_road))
print("\nCrash records per road summary:")
print(
    crashes_per_road["crash_records"]
    .describe(percentiles=[0.50, 0.75, 0.90, 0.95, 0.99])
    .to_string()
)

print("\nTop 15 roads by number of matched crash records:")
print(
    crashes_per_road
    .sort_values("crash_records", ascending=False)
    .head(15)
    .to_string(index=False)
)

# ---------------------------------------------------------
# 4. ROAD CLASS DISTRIBUTION
# ---------------------------------------------------------

print("\n4. CRASH RECORDS BY ROAD CLASS")
print("-" * 75)

print(
    df["fclass"]
    .value_counts(dropna=False)
    .head(20)
    .to_string()
)

# ---------------------------------------------------------
# 5. CHECK ROAD GEOPACKAGE STRUCTURE
# ---------------------------------------------------------

print("\n5. ROAD GEOPACKAGE STRUCTURE")
print("-" * 75)

gpkg = ROOT / "data" / "processed" / "roads_accident_area.gpkg"

info = pyogrio.read_info(
    gpkg,
    layer="roads_accident_area"
)

print("Road layer feature count:", info["features"])
print("Geometry type:", info["geometry_type"])
print("Coordinate reference system:", info["crs"])
print("Road layer fields:", info["fields"])

roads_sample = pyogrio.read_dataframe(
    gpkg,
    layer="roads_accident_area",
    max_features=5
)

print("\nFirst 5 road records:")
print(roads_sample.drop(columns="geometry").to_string(index=False))

# ---------------------------------------------------------
# 6. SAVE ROAD-LEVEL SUMMARY
# ---------------------------------------------------------

output = ROOT / "outputs" / "reports" / "road_matching_quality_summary.csv"

crashes_per_road.to_csv(output, index=False)

print("\n6. OUTPUT")
print("-" * 75)
print("Saved:", output)

print("\nASSESSMENT COMPLETED")
print("=" * 75)
