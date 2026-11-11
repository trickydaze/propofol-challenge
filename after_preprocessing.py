import pandas as pd
import numpy as np
from pathlib import Path

root = Path("data/processed")

for name in [
    "eeg_features.csv",
    "clinical_features.csv",
    "multimodal_features.csv"
]:
    df = pd.read_csv(root / name)

    print(f"\n{name}")
    print("Shape:", df.shape)
    print("Duplicate IDs:", df.episode_id.duplicated().sum())
    print("Missing cells:", df.isna().sum().sum())
    print("All-missing columns:", df.isna().all().sum())
    print("Constant columns:", (df.nunique(dropna=True) <= 1).sum())

    print("\nTop 10 missing columns:")
    print(
        (df.isna().mean() * 100)
        .sort_values(ascending=False)
        .head(10)
        .round(2)
    )