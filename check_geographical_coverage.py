
import pandas as pd

file_path = "data/raw/ma3route_crashes_algorithmcode.csv"

df = pd.read_csv(file_path)

# Convert coordinates to numeric values
df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

# Convert crash dates
df["crash_datetime"] = pd.to_datetime(
    df["crash_datetime"],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

print("\n" + "=" * 60)
print("MA3ROUTE GEOGRAPHICAL COVERAGE")
print("=" * 60)

# 1. Missing coordinates
print("\n1. MISSING COORDINATES")
print("Missing latitude:", df["latitude"].isna().sum())
print("Missing longitude:", df["longitude"].isna().sum())

# 2. Duplicate records
print("\n2. DUPLICATE RECORDS")
print("Duplicate crash IDs:", df["crash_id"].duplicated().sum())
print("Duplicate coordinate pairs:",
      df.duplicated(subset=["latitude", "longitude"]).sum())

# 3. Coordinate ranges
print("\n3. COORDINATE RANGES")
print("Minimum latitude:", df["latitude"].min())
print("Maximum latitude:", df["latitude"].max())
print("Minimum longitude:", df["longitude"].min())
print("Maximum longitude:", df["longitude"].max())

# 4. Rough Kenya bounding-box screening
kenya_area = df[
    df["latitude"].between(-5, 5) &
    df["longitude"].between(33.5, 42.5)
]

print("\n4. ROUGH KENYA BOUNDING-BOX CHECK")
print("Records inside screening bounds:", len(kenya_area))
print("Records outside screening bounds:", len(df) - len(kenya_area))

# 5. Records by year
print("\n5. CRASH RECORDS BY YEAR")
print(df["crash_datetime"].dt.year.value_counts().sort_index())

# 6. Unique crash IDs
print("\n6. UNIQUE CRASH IDENTIFIERS")
print("Unique crash IDs:", df["crash_id"].nunique())

print("\nGeographical inspection complete.")
