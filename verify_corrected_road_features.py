
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

FILE = ROOT / "data/processed/reported_crash_feature_dataset.csv"

print("=" * 75)
print("CORRECTED ROAD FEATURE VERIFICATION")
print("=" * 75)

if not FILE.exists():
    raise FileNotFoundError(FILE)

data = pd.read_csv(FILE, low_memory=False)

print("\nDATASET OVERVIEW")
print("----------------")
print("Shape:", data.shape)
print("Total crash records:", len(data))

print("\nREQUIRED COLUMNS")
print("----------------")

required_columns = [
    "osm_id",
    "road_class",
    "maxspeed_numeric",
    "is_oneway",
    "is_bridge",
    "is_tunnel",
    "distance_to_road_m"
]

for column in required_columns:
    print(f"{column}: {'FOUND' if column in data.columns else 'MISSING'}")

print("\nROAD ATTRIBUTE VALUE COUNTS")
print("----------------------------")

for column in [
    "is_oneway",
    "is_bridge",
    "is_tunnel"
]:

    print(f"\n{column.upper()}")

    if column in data.columns:
        print(data[column].value_counts(dropna=False))
    else:
        print("COLUMN NOT FOUND")

print("\nMISSING VALUE SUMMARY")
print("---------------------")

for column in required_columns:

    if column in data.columns:

        missing = data[column].isna().sum()

        percentage = (
            missing / len(data) * 100
            if len(data) > 0 else 0
        )

        print(
            f"{column}: {missing:,} missing "
            f"({percentage:.2f}%)"
        )

print("\nROAD ID VALIDATION")
print("------------------")

if "osm_id" in data.columns:

    print("Unique road IDs:", data["osm_id"].nunique())
    print("Missing road IDs:", data["osm_id"].isna().sum())

    print("\nCrash records grouped by road ID:")
    print(
        data.groupby("osm_id")
        .size()
        .describe()
    )

print("\nSAMPLE RECORDS")
print("--------------")

sample_columns = [
    column for column in required_columns
    if column in data.columns
]

print(
    data[sample_columns]
    .head(10)
    .to_string(index=False)
)

print("\n" + "=" * 75)
print("VERIFICATION COMPLETED")
print("=" * 75)
