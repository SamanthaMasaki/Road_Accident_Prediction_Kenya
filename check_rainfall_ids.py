
import pandas as pd

# Load rainfall data
df = pd.read_csv(
    "data/raw/kenya-rainfall-by-admin-monthly-series.csv"
)

print("RAINFALL GEOGRAPHICAL ID CHECK")
print("==============================")

# Check the number of unique areas at each level
print("\nUnique areas by administrative level:")
print(
    df.groupby(["level", "level_name"])["shape_id"]
    .nunique()
)

# Check county names and IDs
counties = df[df["level"] == 1][
    ["shape_id", "name"]
].drop_duplicates()

print("\nCOUNTIES:")
print("Number of counties:", len(counties))
print(counties.sort_values("name").to_string(index=False))

# Check sub-counties and IDs
subcounties = df[df["level"] == 2][
    ["shape_id", "name"]
].drop_duplicates()

print("\nSUB-COUNTIES:")
print("Number of sub-counties:", len(subcounties))
print(subcounties.head(20).to_string(index=False))

# Check whether one ID maps to multiple names
print("\nIDs linked to multiple names:")
print(
    df.groupby("shape_id")["name"]
    .nunique()
    .loc[lambda x: x > 1]
)

# Check monthly records per area
print("\nRecords per county area:")
print(counties.merge(
    df[df["level"] == 1].groupby("shape_id").size().rename("records"),
    on="shape_id"
)["records"].value_counts())

print("\nRecords per sub-county area:")
print(subcounties.merge(
    df[df["level"] == 2].groupby("shape_id").size().rename("records"),
    on="shape_id"
)["records"].value_counts())
