
import pandas as pd

file_path = "data/raw/ma3route_crashes_algorithmcode.csv"

df = pd.read_csv(file_path)

# Count records at each exact coordinate pair
location_counts = (
    df.groupby(["latitude", "longitude"])
    .size()
    .reset_index(name="crash_records")
    .sort_values("crash_records", ascending=False)
)

# Identify locations with multiple records
repeated_locations = location_counts[
    location_counts["crash_records"] > 1
]

print("\n" + "=" * 60)
print("REPEATED CRASH LOCATION ANALYSIS")
print("=" * 60)

print("\nTotal crash records:", len(df))
print("Unique coordinate pairs:", len(location_counts))
print("Locations with multiple records:", len(repeated_locations))
print("Records at repeated locations:",
      repeated_locations["crash_records"].sum())

print("\nTOP 10 MOST FREQUENT CRASH LOCATIONS:")
print(repeated_locations.head(10).to_string(index=False))

# Inspect dates at the most frequently repeated location
if not repeated_locations.empty:
    top_location = repeated_locations.iloc[0]

    matching_records = df[
        (df["latitude"] == top_location["latitude"]) &
        (df["longitude"] == top_location["longitude"])
    ].copy()

    matching_records["crash_datetime"] = pd.to_datetime(
        matching_records["crash_datetime"],
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    print("\nDATES AT THE MOST FREQUENT LOCATION:")
    print(
        matching_records[
            ["crash_id", "crash_datetime", "n_crash_reports"]
        ].sort_values("crash_datetime").to_string(index=False)
    )

print("\nAnalysis complete. No records have been deleted.")
