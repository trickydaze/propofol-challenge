
import h5py
import numpy as np
import pandas as pd

FILE = "data/training/signals.h5"

with h5py.File(FILE, "r") as f:
    print("TOP-LEVEL KEYS:")
    print(list(f.keys()))

    print("\nHDF5 STRUCTURE:")
    count = 0

    def inspect(name, obj):
        global count
        count += 1
        if count > 80:
            return

        if isinstance(obj, h5py.Dataset):
            print(
                f"DATASET: {name}\n"
                f"  Shape: {obj.shape}\n"
                f"  Dtype: {obj.dtype}\n"
                f"  Attributes: {dict(obj.attrs)}"
            )
        elif isinstance(obj, h5py.Group):
            print(f"GROUP: {name}")

    f.visititems(inspect)

print("\nInspection complete.")





SIGNALS = [
    "eeg", "ecg", "pleth", "resp",
    "eleveld", "numerics", "peeg"
]

results = []

with h5py.File(FILE, "r") as f:
    episodes = f["episodes"]

    print("Number of HDF5 episodes:", len(episodes))

    for episode_id in episodes.keys():
        group = episodes[episode_id]

        for signal in SIGNALS:
            row = {
                "episode_id": episode_id,
                "signal": signal,
                "available": signal in group
            }

            if signal not in group:
                results.append(row)
                continue

            sg = group[signal]

            if "time_s" not in sg or "values" not in sg:
                row["error"] = "Missing time_s or values"
                results.append(row)
                continue

            t = np.asarray(sg["time_s"][:])
            x = np.asarray(sg["values"][:])

            row["n_samples"] = len(t)
            row["n_channels"] = (
                x.shape[1] if x.ndim == 2 else 1
            )

            row["shape_matches"] = (
                len(t) == x.shape[0]
            )

            if len(t):
                row["start_s"] = float(t[0])
                row["end_s"] = float(t[-1])
                row["duration_s"] = float(t[-1] - t[0])

            if len(t) > 1:
                dt = np.diff(t)
                row["strictly_increasing"] = bool(
                    np.all(dt > 0)
                )
                positive_dt = dt[dt > 0]

                row["estimated_hz"] = (
                    float(1 / np.median(positive_dt))
                    if len(positive_dt) else np.nan
                )

            row["missing_pct"] = (
                float(np.isnan(x).mean() * 100)
                if x.size else np.nan
            )
            row["infinite_count"] = int(
                np.isinf(x).sum()
            )

            # Diagnostic only; time origin must be
            # confirmed from the challenge README.
            row["has_positive_timestamps"] = bool(
                np.any(t > 0)
            ) if len(t) else False

            results.append(row)

df = pd.DataFrame(results)
df.to_csv("dose_i_audit/signal_quality_audit.csv", index=False)

print("\nSIGNAL SUMMARY")
summary = df.groupby("signal").agg(
    episodes=("episode_id", "nunique"),
    available=("available", "sum"),
    median_samples=("n_samples", "median"),
    median_duration_s=("duration_s", "median"),
    median_hz=("estimated_hz", "median"),
    median_missing_pct=("missing_pct", "median"),
    earliest_start_s=("start_s", "min"),
    latest_end_s=("end_s", "max")
)

print(summary.to_string())
summary.to_csv("dose_i_audit/signal_summary.csv")

print("\nTIMING WARNINGS")
print(
    df.groupby("signal")["has_positive_timestamps"]
    .sum()
)

print("\nCompleted. Reports saved.")


MODALITIES = [
    "eeg", "ecg", "pleth", "resp",
    "eleveld", "numerics", "peeg"
]

rows = []

with h5py.File(FILE, "r") as f:
    for episode_id, episode in f["episodes"].items():
        for modality in MODALITIES:
            if modality not in episode:
                continue

            g = episode[modality]
            t = g["time_s"][:]
            x = g["values"][:]

            if x.ndim == 1:
                x = x[:, None]

            for ch in range(x.shape[1]):
                values = x[:, ch]
                finite = np.isfinite(values)

                rows.append({
                    "episode_id": episode_id,
                    "modality": modality,
                    "channel": ch,
                    "n_samples": len(values),
                    "missing_pct": (100 * (1 - finite.mean())if len(finite) > 0 else 100.0),
                    "all_missing": not finite.any(),
                    "start_s": t[0] if len(t) else np.nan,
                    "end_s": t[-1] if len(t) else np.nan,
                    "coverage_s": (
                        t[-1] - t[0] if len(t) > 1 else 0
                    ),
                    "recent_5s_available": bool(
                        np.any(finite & (t >= -5) & (t <= 0))
                    )
                })

df = pd.DataFrame(rows)
df.to_csv("dose_i_audit/channel_missingness.csv", index=False)

summary = df.groupby(
    ["modality", "channel"]
).agg(
    episodes=("episode_id", "nunique"),
    fully_missing=("all_missing", "sum"),
    mean_missing_pct=("missing_pct", "mean"),
    median_coverage_s=("coverage_s", "median"),
    recent_5s_available=("recent_5s_available", "sum")
).reset_index()

summary.to_csv("dose_i_audit/channel_summary.csv", index=False)

print(summary.to_string(index=False))
print("\nSaved channel_missingness.csv and channel_summary.csv")


