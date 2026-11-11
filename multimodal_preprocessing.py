
# preprocess_multimodal.py
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from eeg_preprocessing import stats, channel_names

ROOT = Path("data/training")
OUT = Path("data/processed")

eeg = pd.read_csv(OUT / "eeg_features.csv")
clinical = pd.read_csv(OUT / "clinical_features.csv")

assert eeg.episode_id.is_unique
assert clinical.episode_id.is_unique
assert set(eeg.episode_id) == set(clinical.episode_id)

modalities = ["ecg", "pleth", "resp", "numerics"]
rows = []

with h5py.File(ROOT / "signals.h5", "r") as h5:
    for eid in eeg.episode_id:
        ep = h5[f"episodes/{eid}"]
        row = {"episode_id": eid}

        for modality in modalities:
            if modality not in ep:
                row[f"{modality}_available"] = 0
                continue

            g = ep[modality]
            t = g["time_s"][:]
            x = g["values"][:]

            if x.ndim == 1:
                x = x[:, None]

            names = channel_names(g, x.shape[1])
            row[f"{modality}_available"] = int(
                len(t) > 0 and np.isfinite(x).any()
            )

            for j, name in enumerate(names):
                key = f"{modality}_{name}"
                row.update(stats(t, x[:, j], key))

                # Recent five-second summary
                mask = (
                    np.isfinite(t)
                    & np.isfinite(x[:, j])
                    & (t >= -5)
                    & (t < 0)
                )
                row[f"{key}_recent5_mean"] = (
                    np.mean(x[mask, j])
                    if mask.any() else np.nan
                )

        rows.append(row)

physio = pd.DataFrame(rows)

multimodal = clinical.merge(
    eeg.drop(columns=["recording_id"], errors="ignore"),
    on="episode_id", validate="one_to_one"
).merge(
    physio, on="episode_id", validate="one_to_one"
)

assert multimodal.episode_id.is_unique
assert len(multimodal) == 1324

multimodal.to_csv(
    OUT / "multimodal_features.csv", index=False
)

print("Multimodal features:", multimodal.shape)
print("Missing cells:", int(multimodal.isna().sum().sum()))
import pandas as pd

clinical = pd.read_csv("data/processed/clinical_features.csv")
multimodal = pd.read_csv("data/processed/multimodal_features.csv")

eleveld_cols = [
    c for c in clinical.columns
    if c.startswith("eleveld_")
]

print("Clinical shape:", clinical.shape)
print("Multimodal shape:", multimodal.shape)
print("Eleveld columns:", len(eleveld_cols))

print("\nNew Eleveld features:")
print(clinical.filter(regex=r"_index_delta$").head())

print("\nMissing Eleveld values:")
print(clinical[eleveld_cols].isna().sum().sum())

print("\nEpisode IDs identical:",
      set(clinical.episode_id) == set(multimodal.episode_id))