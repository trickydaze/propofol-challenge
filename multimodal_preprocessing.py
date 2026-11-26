
# multimodal_preprocessing.py

from pathlib import Path
import h5py
import numpy as np
import pandas as pd

from eeg_preprocessing import stats, channel_names


def preprocess_multimodal(
    data_dir,
    eeg_features,
    clinical_features,
    output_path=None,
    signals_filename="signals.h5"
):
    """
    Combine EEG, clinical, ECG, PLETH, RESP and
    numerics features for training or test data.
    """

    data_dir = Path(data_dir)

    # Accept DataFrames or CSV paths
    eeg = (
        pd.read_csv(eeg_features)
        if not isinstance(eeg_features, pd.DataFrame)
        else eeg_features.copy()
    )

    clinical = (
        pd.read_csv(clinical_features)
        if not isinstance(clinical_features, pd.DataFrame)
        else clinical_features.copy()
    )

    assert eeg.episode_id.is_unique
    assert clinical.episode_id.is_unique
    assert set(eeg.episode_id) == set(clinical.episode_id)

    modalities = ["ecg", "pleth", "resp", "numerics"]
    rows = []

    with h5py.File(
        data_dir / signals_filename, "r"
    ) as h5:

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

                    # Original training feature extraction
                    row.update(stats(t, x[:, j], key))

                    # Original recent five-second mean
                    mask = (
                        np.isfinite(t)
                        & np.isfinite(x[:, j])
                        & (t >= -5)
                        & (t < 0)
                    )

                    row[f"{key}_recent5_mean"] = (
                        np.mean(x[mask, j])
                        if mask.any()
                        else np.nan
                    )

            rows.append(row)

    physio = pd.DataFrame(rows)

    multimodal = clinical.merge(
        eeg.drop(
            columns=["recording_id"],
            errors="ignore"
        ),
        on="episode_id",
        validate="one_to_one"
    ).merge(
        physio,
        on="episode_id",
        validate="one_to_one"
    )

    assert multimodal.episode_id.is_unique
    assert len(multimodal) == len(eeg)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        multimodal.to_csv(
            output_path,
            index=False
        )

    print("Multimodal features:", multimodal.shape)
    print(
        "Missing cells:",
        int(multimodal.isna().sum().sum())
    )

    return multimodal


if __name__ == "__main__":

    preprocess_multimodal(
        data_dir="data/training",
        eeg_features="data/processed/eeg_features.csv",
        clinical_features="data/processed/clinical_features.csv",
        output_path="data/processed/multimodal_features.csv"
    )
