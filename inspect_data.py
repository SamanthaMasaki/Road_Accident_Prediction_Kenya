
import pandas as pd
from pathlib import Path

# Folder containing the original datasets
data_folder = Path("data/raw")

# Find all CSV files
csv_files = list(data_folder.glob("*.csv"))

if not csv_files:
    print("No CSV files found in data/raw.")
else:
    for file in csv_files:
        print("\n" + "=" * 70)
        print("DATASET:", file.name)
        print("=" * 70)

        try:
            df = pd.read_csv(file, low_memory=False)

            print("\nDataset dimensions:")
            print("Rows:", df.shape[0])
            print("Columns:", df.shape[1])

            print("\nColumn names:")
            print(df.columns.tolist())

            print("\nFirst three records:")
            print(df.head(3).to_string())

            print("\nMissing values per column:")
            print(df.isnull().sum().to_string())

        except Exception as error:
            print("Could not read this file:", error)
