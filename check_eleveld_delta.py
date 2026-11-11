
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import mannwhitneyu

ROOT = Path("data/training")
PROCESSED = Path("data/processed")

episodes = pd.read_csv(ROOT / "episodes.csv")
clinical = pd.read_csv(PROCESSED / "clinical_features.csv")

# Join dose information with extracted Eleveld features
df = clinical[[
    "episode_id",
    "eleveld_channel_0_index_delta"
]].merge(
    episodes[["episode_id", "index_dose_mg"]],
    on="episode_id",
    validate="one_to_one"
)

df["dose_group"] = np.where(
    df["index_dose_mg"] > 0,
    "Positive dose",
    "Zero dose"
)

feature = "eleveld_channel_0_index_delta"

# Summary statistics
summary = df.groupby("dose_group")[feature].agg(
    ["count", "mean", "median", "std", "min", "max"]
)

print("\nEleveld channel 0 index delta by dose group:")
print(summary.round(4))

# Nonparametric comparison (exploratory)
positive = df.loc[df.dose_group == "Positive dose", feature].dropna()
zero = df.loc[df.dose_group == "Zero dose", feature].dropna()

statistic, pvalue = mannwhitneyu(
    positive, zero, alternative="two-sided"
)

print(f"\nMann-Whitney U: {statistic:.2f}")
print(f"Exploratory p-value: {pvalue:.6g}")

# Correlation with index dose
rho = df[["index_dose_mg", feature]].corr(
    method="spearman"
).iloc[0, 1]

print(f"Spearman correlation with index dose: {rho:.4f}")

# Visual comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].boxplot(
    [zero, positive],
    tick_labels=["Zero dose", "Positive dose"],
    showfliers=False
)
axes[0].set_ylabel("Eleveld channel 0 index delta")
axes[0].set_title("Index-state change by dose group")

axes[1].scatter(
    df["index_dose_mg"],
    df[feature],
    alpha=0.35,
    s=12
)
axes[1].set_xlabel("Index propofol dose (mg)")
axes[1].set_ylabel("Eleveld channel 0 index delta")
axes[1].set_title("Relationship with administered dose")

plt.tight_layout()
plt.show()
