
import pandas as pd
from pathlib import Path

folder = Path("data/raw")

# 1. Kenya accidents database
kenya = pd.read_csv(folder / "kenya accidents database.csv")

# The sample dates indicate MM/DD/YYYY, despite the column name.
kenya_dates = pd.to_datetime(
    kenya["Date DD/MM/YYYY"],
    format="%m/%d/%Y",
    errors="coerce"
)

print("\n1. KENYA ACCIDENTS DATABASE")
print("Earliest date:", kenya_dates.min())
print("Latest date:", kenya_dates.max())
print("\nRecords by year:")
print(kenya_dates.dt.year.value_counts().sort_index())
print("Invalid dates:", kenya_dates.isna().sum())


# 2. Ma3Route crash dataset
ma3route = pd.read_csv(folder / "ma3route_crashes_algorithmcode.csv")

ma3route_dates = pd.to_datetime(
    ma3route["crash_datetime"],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

print("\n2. MA3ROUTE CRASH DATA")
print("Earliest date:", ma3route_dates.min())
print("Latest date:", ma3route_dates.max())
print("\nRecords by year:")
print(ma3route_dates.dt.year.value_counts().sort_index())
print("Invalid dates:", ma3route_dates.isna().sum())


# 3. Rainfall dataset
rainfall = pd.read_csv(
    folder / "kenya-rainfall-by-admin-monthly-series.csv"
)

print("\n3. RAINFALL DATA")
print("Earliest year:", rainfall["year"].min())
print("Latest year:", rainfall["year"].max())
print("\nRecords by year:")
print(rainfall["year"].value_counts().sort_index())

print("\nCounties/areas represented:")
print("Number of unique areas:", rainfall["name"].nunique())
print(sorted(rainfall["name"].unique()))
