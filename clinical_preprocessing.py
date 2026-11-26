
# clinical_preprocessing.py

from pathlib import Path
import h5py
import numpy as np
import pandas as pd

from eeg_preprocessing import channel_names

# ============================================================
# 1. ELEVELD FEATURE EXTRACTION
# ============================================================

def extract_eleveld(group):
    t = np.asarray(group["time_s"][:], dtype=float)
    x = np.asarray(group["values"][:], dtype=float)

    if x.ndim == 1:
        x = x[:, None]

    names = channel_names(group, x.shape[1])
    features = {}

    for j, name in enumerate(names):
        key = f"eleveld_{name}"
        values = x[:, j]

        # Pre-index Eleveld values (strictly before t=0)
        pre_mask = (
            np.isfinite(t)
            & np.isfinite(values)
            & (t < 0)
        )

        pre_t = t[pre_mask]
        pre_x = values[pre_mask]

        features[f"{key}_pre_n"] = len(pre_x)
        features[f"{key}_pre_available"] = int(
            len(pre_x) > 0
        )

        if len(pre_x):
            features[f"{key}_pre_mean"] = float(
                np.mean(pre_x)
            )
            features[f"{key}_pre_std"] = float(
                np.std(pre_x)
            )
            features[f"{key}_pre_min"] = float(
                np.min(pre_x)
            )
            features[f"{key}_pre_max"] = float(
                np.max(pre_x)
            )
            features[f"{key}_pre_last"] = float(
                pre_x[np.argmax(pre_t)]
            )
        else:
            for suffix in [
                "pre_mean",
                "pre_std",
                "pre_min",
                "pre_max",
                "pre_last"
            ]:
                features[f"{key}_{suffix}"] = np.nan

        # Pre-index slope
        if len(pre_x) >= 3 and np.ptp(pre_t) > 0:
            features[f"{key}_pre_slope"] = float(
                np.polyfit(pre_t, pre_x, 1)[0]
            )
        else:
            features[f"{key}_pre_slope"] = np.nan

        # Index row at t=0
        index_mask = (
            np.isfinite(t)
            & np.isfinite(values)
            & np.isclose(t, 0, atol=1e-6)
        )

        index_values = values[index_mask]

        index_value = (
            float(index_values[-1])
            if len(index_values)
            else np.nan
        )

        features[f"{key}_index"] = index_value
        features[f"{key}_index_available"] = int(
            np.isfinite(index_value)
        )

        # Difference between index and last pre-index state
        pre_last = features[f"{key}_pre_last"]

        features[f"{key}_index_delta"] = (
            index_value - pre_last
            if np.isfinite(index_value)
            and np.isfinite(pre_last)
            else np.nan
        )

    return features


# ============================================================
# 2. CLINICAL PREPROCESSING
# ============================================================

def preprocess_clinical(
    data_dir,
    output_path=None,
    episodes_filename="episodes.csv",
    recordings_filename="recordings_info.csv",
    history_filename="propofol_history.csv",
    signals_filename="signals.h5"
):
    data_dir = Path(data_dir)

    # --------------------------------------------------------
    # Load input files
    # --------------------------------------------------------

    episodes = pd.read_csv(
        data_dir / episodes_filename
    )

    info = pd.read_csv(
        data_dir / recordings_filename
    )

    history = pd.read_csv(
        data_dir / history_filename
    )

    # --------------------------------------------------------
    # Clinical metadata: documented baseline fields only
    # --------------------------------------------------------

    baseline = [
        "ASA",
        "age",
        "sex",
        "height",
        "weight",
        "bmi",
        "drugs_bblocker",
        "drugs_opioids",
        "drugs_neuroleptics",
        "drugs_benzodiazepines",
        "drugs_antiepileptics",
        "conditions_OHS",
        "conditions_SAS",
        "conditions_oHE",
        "conditions_CHF",
        "handedness",
        "care_type",
        "endoscopy_type"
    ]

    keep = ["recording_id"] + [
        c for c in baseline
        if c in info.columns
    ]

    clinical = episodes.merge(
        info[keep],
        on="recording_id",
        validate="many_to_one"
    )

    # --------------------------------------------------------
    # Propofol history: pre-index administrations only
    # --------------------------------------------------------

    if "time_s" not in history.columns:
        raise ValueError(
            "Inspect propofol_history.csv time column"
        )

    history = history[
        pd.to_numeric(
            history.time_s,
            errors="coerce"
        ) < 0
    ].copy()

    # Numeric dose columns only.
    # Exclude identifiers and time columns.

    dose_cols = [
        c for c in history.columns
        if c not in [
            "episode_id",
            "recording_id",
            "time_s"
        ]
        and pd.api.types.is_numeric_dtype(history[c])
        and (
            "dose" in c.lower()
            or c.lower().endswith("_mg")
        )
    ]

    hist_rows = []

    for eid, g in history.groupby("episode_id"):
        row = {"episode_id": eid}

        row["history_n_administrations"] = len(g)
        row["history_last_time_s"] = g.time_s.max()

        for col in dose_cols:
            row[f"history_{col}_sum"] = g[col].sum()

            row[f"history_{col}_last"] = (
                g.sort_values("time_s")[col].iloc[-1]
            )

        hist_rows.append(row)

    if hist_rows:
        clinical = clinical.merge(
            pd.DataFrame(hist_rows),
            on="episode_id",
            how="left",
            validate="one_to_one"
        )

    # --------------------------------------------------------
    # Eleveld feature extraction
    # --------------------------------------------------------

    eleveld_rows = []

    with h5py.File(
        data_dir / signals_filename,
        "r"
    ) as h5:

        for eid in episodes.episode_id:
            row = {"episode_id": eid}

            ep = h5[f"episodes/{eid}"]

            if "eleveld" in ep:
                row.update(
                    extract_eleveld(ep["eleveld"])
                )

            eleveld_rows.append(row)

    clinical = clinical.merge(
        pd.DataFrame(eleveld_rows),
        on="episode_id",
        validate="one_to_one"
    )

    # --------------------------------------------------------
    # Categorical preprocessing for CatBoost
    # --------------------------------------------------------

    for c in clinical.select_dtypes(
        include=["object"]
    ).columns:

        if c not in [
            "episode_id",
            "recording_id"
        ]:
            clinical[c] = (
                clinical[c]
                .fillna("Unknown")
                .astype(str)
            )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    assert clinical.episode_id.is_unique
    assert len(clinical) == len(episodes)

    # --------------------------------------------------------
    # Save output
    # --------------------------------------------------------

    if output_path is not None:
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        clinical.to_csv(
            output_path,
            index=False
        )

    print(
        "Clinical + PK features:",
        clinical.shape
    )
    print(
        "History dose columns:",
        dose_cols
    )

    return clinical


# ============================================================
# 3. DEFAULT TRAINING EXECUTION
# ============================================================

if __name__ == "__main__":
    preprocess_clinical(
        data_dir="data/training",
        output_path="data/processed/clinical_features.csv"
    )
