
import pandas as pd
from pathlib import Path

# Project folders
raw_folder = Path("data/raw")
processed_folder = Path("data/processed")

processed_folder.mkdir(parents=True, exist_ok=True)

# Load original data
df = pd.read_csv(
    raw_folder / "ma3route_crashes_algorithmcode.csv"
)

print("Original records:", len(df))

# Convert date and time
df["crash_datetime"] = pd.to_datetime(
    df["crash_datetime"],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

# Convert coordinates to numeric
df["latitude"] = pd.to_numeric(
    df["latitude"], errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"], errors="coerce"
)

# Remove records with invalid essential fields
df = df.dropna(
    subset=["crash_id", "crash_datetime", "latitude", "longitude"]
)

# Remove duplicate crash IDs only
df = df.drop_duplicates(
    subset=["crash_id"],
    keep="first"
)

# Create useful time features
df["year"] = df["crash_datetime"].dt.year
df["month"] = df["crash_datetime"].dt.month
df["day"] = df["crash_datetime"].dt.day
df["hour"] = df["crash_datetime"].dt.hour
df["day_of_week"] = df["crash_datetime"].dt.day_name()

# Save cleaned data
output_file = processed_folder / "ma3route_cleaned.csv"

df.to_csv(output_file, index=False)

print("\nCLEANING SUMMARY")
print("Remaining records:", len(df))
print("Missing values:")
print(df.isnull().sum())

print("\nSaved cleaned dataset to:", output_file)
