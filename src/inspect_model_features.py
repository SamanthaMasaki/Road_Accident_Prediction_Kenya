
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FILE = (
    ROOT / "data" / "processed"
    / "road_segments_historical_crash_intensity.csv"
)

df = pd.read_csv(FILE)

print("=" * 65)
print("ROAD MODEL FEATURE INVESTIGATION")
print("=" * 65)

columns_to_inspect = [
    "road_class",
    "fclass",
    "oneway",
    "bridge",
    "tunnel",
    "maxspeed",
    "maxspeed_numeric",
    "is_oneway",
    "is_bridge",
    "is_tunnel",
    "segment_length_m",
    "active_calendar_years",
    "first_reported_crash",
    "last_reported_crash",
    "median_distance_to_road_m"
]

for col in columns_to_inspect:

    if col not in df.columns:
        continue

    print(f"\n{'-' * 55}")
    print("FEATURE:", col)
    print("Missing:", df[col].isna().sum())
    print("Unique:", df[col].nunique())

    if df[col].nunique() <= 25:
        print(df[col].value_counts(dropna=False).head(25))
    else:
        print(df[col].describe())

print("\n" + "=" * 65)
print("FEATURE INVESTIGATION COMPLETED")
print("=" * 65)
