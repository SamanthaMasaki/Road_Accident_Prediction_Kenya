
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "road_segments_historical_crash_intensity.csv"
)

print("=" * 65)
print("ROAD-SEGMENT MODEL DATA INSPECTION")
print("=" * 65)

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

df = pd.read_csv(DATA_FILE)

print("\n1. DATASET SIZE")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n2. AVAILABLE COLUMNS")
for column in df.columns:
    print(f"- {column}: {df[column].dtype}")

print("\n3. TARGET VARIABLE DISTRIBUTION")
if "reported_crash_intensity" in df.columns:
    print(df["reported_crash_intensity"].value_counts(dropna=False))
else:
    print("Target variable not found.")

print("\n4. MISSING VALUES")
missing = df.isnull().sum()
print(missing[missing > 0].sort_values(ascending=False))

print("\n5. POTENTIAL ROAD CHARACTERISTICS")
candidate_features = [
    "fclass",
    "road_class",
    "oneway",
    "bridge",
    "tunnel",
    "maxspeed_numeric",
    "is_oneway",
    "is_bridge",
    "is_tunnel",
    "segment_length_m",
]

for column in candidate_features:
    if column in df.columns:
        print(f"\n{column}")
        print("Unique values:", df[column].nunique())
        print(df[column].value_counts(dropna=False).head(10))

print("\n6. SAMPLE RECORDS")
print(df.head(5).to_string(index=False))

print("\n7. DUPLICATE ROAD SEGMENTS")
print(df["osm_id"].duplicated().sum())

print("\n" + "=" * 65)
print("INSPECTION COMPLETED")
print("=" * 65)
