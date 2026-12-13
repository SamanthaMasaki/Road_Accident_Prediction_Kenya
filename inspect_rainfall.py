
import pandas as pd
from pathlib import Path

# Load rainfall dataset
file_path = Path("data/raw/kenya-rainfall-by-admin-monthly-series.csv")
df = pd.read_csv(file_path)

print("RAINFALL DATASET OVERVIEW")
print("=========================")

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nAdministrative levels:")
print(df["level"].value_counts(dropna=False))

print("\nLevel names:")
print(df["level_name"].value_counts(dropna=False))

print("\nNumber of unique geographical areas:")
print(df["name"].nunique())

print("\nSample geographical areas:")
print(sorted(df["name"].dropna().unique())[:40])

print("\nYear coverage:")
print(df["year"].value_counts().sort_index())

print("\nFirst 10 records:")
print(df.head(10).to_string(index=False))
