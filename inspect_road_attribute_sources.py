
from pathlib import Path
import pandas as pd
import pyogrio
import json

ROOT = Path(__file__).resolve().parent

ROAD_FILE = ROOT / "data/processed/roads_accident_area.gpkg"
CRASH_FILE = ROOT / "data/processed/accidents_roads_integrated.csv"
FEATURE_FILE = ROOT / "data/processed/reported_crash_feature_dataset.csv"
NOTEBOOK_FILE = ROOT / "notebooks/06_feature_engineering_and_dataset_preparation.ipynb"

print("=" * 75)
print("ROAD ATTRIBUTE SOURCE INVESTIGATION")
print("=" * 75)

# ---------------------------------------------------------
# 1. INSPECT ROAD GEOPACKAGE
# ---------------------------------------------------------

print("\n1. ROAD GEOPACKAGE")

layers = pyogrio.list_layers(ROAD_FILE)
print("Layers:", layers)

road_layer = layers[0][0]

info = pyogrio.read_info(ROAD_FILE, layer=road_layer)

print("\nRoad layer fields:")
print(info["fields"])

roads = pyogrio.read_dataframe(
    ROAD_FILE,
    layer=road_layer,
    read_geometry=False
)

print("\nRoad dataset shape:")
print(roads.shape)

print("\nFirst 5 road records:")
print(roads.head().to_string(index=False))

# Inspect available road attributes
for column in ["oneway", "bridge", "tunnel", "maxspeed", "fclass"]:
    if column in roads.columns:
        print(f"\n{column.upper()} VALUE COUNTS:")
        print(roads[column].value_counts(dropna=False).head(15))

# ---------------------------------------------------------
# 2. COMPARE ROAD IDs
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("2. ROAD ID MATCHING")

crashes = pd.read_csv(CRASH_FILE, low_memory=False)

print("Crash records:", len(crashes))
print("Unique crash road IDs:", crashes["osm_id"].nunique())
print("Unique road network IDs:", roads["osm_id"].nunique())

crash_ids = set(crashes["osm_id"].dropna().astype(str))
road_ids = set(roads["osm_id"].dropna().astype(str))

matched_ids = crash_ids.intersection(road_ids)

print("Crash road IDs found in road network:", len(matched_ids))
print("Crash road IDs absent from road network:", len(crash_ids - road_ids))

# ---------------------------------------------------------
# 3. CHECK DERIVED FEATURE DATASET
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("3. ENGINEERED FEATURE DATASET")

features = pd.read_csv(FEATURE_FILE, low_memory=False)

for column in [
    "road_class",
    "maxspeed_numeric",
    "is_oneway",
    "is_bridge",
    "is_tunnel",
    "distance_to_road_m"
]:
    if column in features.columns:
        print(f"\n{column}:")
        print("Non-missing:", features[column].notna().sum())
        print("Missing:", features[column].isna().sum())
        print("Examples:")
        print(features[column].dropna().head(10).tolist())

# ---------------------------------------------------------
# 4. INSPECT NOTEBOOK 6 FEATURE ENGINEERING CODE
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("4. NOTEBOOK 6 FEATURE ENGINEERING CODE")

if NOTEBOOK_FILE.exists():

    with open(NOTEBOOK_FILE, "r", encoding="utf-8") as file:
        notebook = json.load(file)

    search_terms = [
        "is_bridge",
        "is_tunnel",
        "is_oneway",
        "maxspeed_numeric",
        "bridge",
        "tunnel",
        "oneway"
    ]

    for index, cell in enumerate(notebook.get("cells", [])):

        if cell.get("cell_type") != "code":
            continue

        source = "".join(cell.get("source", []))

        if any(term in source for term in search_terms):

            print(f"\n--- CELL {index + 1} ---")
            print(source[:5000])

else:
    print("Notebook 6 not found.")

print("\n" + "=" * 75)
print("INVESTIGATION COMPLETED")
print("=" * 75)
