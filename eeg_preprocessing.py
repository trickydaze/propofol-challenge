

from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.signal import welch

PROJECT_ROOT = Path(__file__).resolve().parent

ROOT = PROJECT_ROOT / "data" / "training"
OUT = PROJECT_ROOT / "data" / "processed"

OUT.mkdir(parents=True, exist_ok=True)

def stats(t, x, prefix):
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(t) & np.isfinite(x) & (t < 0)
    t, x = t[valid], x[valid]
    result = {
        f"{prefix}_n": len(x),
        f"{prefix}_available": int(len(x) > 0)
    }
    if not len(x):
        return result
    result.update({
        f"{prefix}_mean": np.mean(x),
        f"{prefix}_std": np.std(x),
        f"{prefix}_min": np.min(x),
        f"{prefix}_max": np.max(x),
        f"{prefix}_last": x[np.argmax(t)],
        f"{prefix}_slope": (
            np.polyfit(t, x, 1)[0]
            if len(x) >= 3 and np.ptp(t) > 0 else np.nan
        )
    })
    return result

def channel_names(group, n):
    raw = group.attrs.get("columns", [])
    if isinstance(raw, (bytes, str)):
        raw = [raw]
    names = [
        v.decode() if isinstance(v, bytes) else str(v)
        for v in raw
    ]
    return names if len(names) == n else [
        f"channel_{i}" for i in range(n)
    ]

def extract_eeg(group, prefix):
    t = group["time_s"][:]
    x = group["values"][:]
    features = {}
    if x.ndim == 1:
        x = x[:, None]

    for j, name in enumerate(channel_names(group, x.shape[1])):
        key = f"{prefix}_{name}"
        features.update(stats(t, x[:, j], key))

        # Raw EEG spectral features only
        if prefix != "eeg":
            continue

        valid = np.isfinite(t) & np.isfinite(x[:, j]) & (t < 0)
        tv, signal = t[valid], x[valid, j]
        if len(signal) < 250:
            continue

        dt = np.diff(tv)
        dt = dt[dt > 0]
        if not len(dt):
            continue
        fs = 1 / np.median(dt)

        if not 100 <= fs <= 500:
            continue

        # Long gaps can invalidate the spectral estimate.
        if np.max(np.diff(tv)) > 2 / fs:
            continue

        signal = signal - np.mean(signal)
        freq, psd = welch(
            signal, fs=fs, nperseg=min(512, len(signal))
        )

        bands = {
            "delta": (0.5, 4),
            "theta": (4, 8),
            "alpha": (8, 13),
            "beta": (13, 30),
            "gamma": (30, 45)
        }
        for band, (low, high) in bands.items():
            mask = (freq >= low) & (freq < high)
            features[f"{key}_{band}_power"] = (
                np.trapz(psd[mask], freq[mask])
                if mask.sum() >= 2 else np.nan
            )

        features[f"{key}_rms"] = np.sqrt(np.mean(signal**2))
        features[f"{key}_line_length"] = np.mean(
            np.abs(np.diff(signal))
        )

    return features


def preprocess_eeg(
    data_dir,
    episodes_filename="episodes.csv",
    signals_filename="signals.h5",
    output_path=None
):
    data_dir = Path(data_dir)

    episodes = pd.read_csv(
        data_dir / episodes_filename
    )

    rows = []

    with h5py.File(
        data_dir / signals_filename, "r"
    ) as h5:

        for eid in episodes.episode_id:
            row = {"episode_id": eid}
            ep = h5[f"episodes/{eid}"]

            for modality in ["eeg", "peeg"]:
                if modality in ep:
                    row.update(
                        extract_eeg(ep[modality], modality)
                    )

            rows.append(row)

    features = pd.DataFrame(rows)

    assert features.episode_id.is_unique
    assert len(features) == len(episodes)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )
        features.to_csv(output_path, index=False)

    print("EEG features:", features.shape)

    return features


if __name__ == "__main__":
    preprocess_eeg(
        data_dir=ROOT,
        output_path=OUT / "eeg_features.csv"
    )

