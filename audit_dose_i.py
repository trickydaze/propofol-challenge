
#!/usr/bin/env python3
"""
DOSE-I dataset audit: Tasks 2, 3 and 4.

Outputs:
  file_inventory.csv
  column_dictionary.csv
  episode_audit.json
  leakage_flags.csv
  grouped_cv_splits.csv
  cv_summary.csv
  baseline_scores.json

Usage:
  python audit_dose_i.py --data /path/to/DOSE-I
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

EXPECTED_EPISODES = 1324
EXPECTED_RECORDINGS = 169
N_SPLITS = 5

TABLE_EXTENSIONS = {".csv", ".parquet", ".tsv"}
OTHER_EXTENSIONS = {
    ".npy", ".npz", ".edf", ".fif", ".h5", ".hdf5",
    ".json", ".yaml", ".yml", ".txt", ".mat", ".pkl"
}

# These are heuristic warnings, not confirmed leakage.
FUTURE_PATTERNS = [
    r"future", r"post.index", r"after.index",
    r"target", r"label", r"outcome", r"ground.truth",
    r"moaas.*(future|next|target)",
    r"(future|next|target).*moaas"
]

POSSIBLE_TARGETS = [
    "target_moaas", "future_moaas", "moaas_target",
    "moaas_future", "label_moaas", "y_moaas"
]

POSSIBLE_CURRENT = [
    "current_moaas", "pre_index_moaas",
    "baseline_moaas", "last_moaas", "moaas_at_t"
]

POSSIBLE_DIRECTION = [
    "direction", "direction_label", "moaas_direction",
    "change_direction", "target_direction"
]


def find_column(df, candidates):
    lookup = {str(c).lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if pd.isna(value):
        return None
    return value


def load_table(path):
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".tsv":
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def inventory_files(data_dir, output_dir):
    print("\n[1] INVENTORYING FILES")

    files = []
    columns = []

    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        if output_dir == path or output_dir in path.parents:
            continue

        rel = str(path.relative_to(data_dir))
        ext = path.suffix.lower()

        row = {
            "file": rel,
            "extension": ext,
            "size_mb": round(path.stat().st_size / 1048576, 3),
            "rows": None,
            "columns": None,
            "shape": None,
            "status": "not inspected"
        }

        try:
            if ext in TABLE_EXTENSIONS:
                df = load_table(path)
                row["rows"] = len(df)
                row["columns"] = len(df.columns)
                row["shape"] = str(df.shape)
                row["status"] = "inspected"

                for col in df.columns:
                    s = df[col]
                    columns.append({
                        "file": rel,
                        "column": str(col),
                        "dtype": str(s.dtype),
                        "missing_n": int(s.isna().sum()),
                        "missing_pct": round(
                            100 * s.isna().mean(), 2
                        ) if len(s) else None,
                        "unique_n": int(s.nunique(dropna=True)),
                        "sample_values": str(
                            s.dropna().astype(str).unique()[:3].tolist()
                        )[:250],
                        "possible_link_key": bool(
                            re.search(
                                r"(^id$|_id$|episode|recording|subject|patient)",
                                str(col), re.I
                            )
                        ),
                        "units": "verify from documentation"
                    })

            elif ext in {".npy", ".npz"}:
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
                if ext == ".npy":
                    row["shape"] = str(arr.shape)
                else:
                    row["shape"] = str({
                        k: arr[k].shape for k in arr.files
                    })
                    arr.close()
                row["status"] = "shape inspected"

            elif ext in OTHER_EXTENSIONS:
                row["status"] = "located; inspect with format-specific reader"

        except Exception as exc:
            row["status"] = f"ERROR: {str(exc)[:180]}"

        files.append(row)

    pd.DataFrame(files).to_csv(
        output_dir / "file_inventory.csv", index=False
    )
    pd.DataFrame(columns).to_csv(
        output_dir / "column_dictionary.csv", index=False
    )

    print(f"Found {len(files)} files")
    print(f"Documented {len(columns)} table columns")
    return files


def locate_episodes(data_dir):
    matches = sorted(
        p for p in data_dir.rglob("episodes.csv")
        if p.is_file()
    )
    if not matches:
        raise FileNotFoundError(
            "episodes.csv not found. Check the dataset directory."
        )
    if len(matches) > 1:
        raise ValueError(
            "Multiple episodes.csv files found:\n" +
            "\n".join(str(p) for p in matches) +
            "\nSelect a more specific --data directory."
        )
    return matches[0]


def audit_episodes(df, output_dir):
    print("\n[2] AUDITING EPISODES AND TARGETS")

    report = {
        "n_episodes": len(df),
        "expected_episodes": EXPECTED_EPISODES,
        "episode_count_matches": len(df) == EXPECTED_EPISODES,
        "columns": list(df.columns),
        "missing_by_column": {
            str(c): int(df[c].isna().sum()) for c in df.columns
        }
    }

    required = ["episode_id", "recording_id"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing essential columns: {missing}")

    report["unique_episode_ids"] = int(df.episode_id.nunique())
    report["duplicate_episode_ids"] = int(
        df.episode_id.duplicated().sum()
    )
    report["missing_recording_ids"] = int(
        df.recording_id.isna().sum()
    )
    report["n_recordings"] = int(df.recording_id.nunique())
    report["expected_recordings"] = EXPECTED_RECORDINGS
    report["recording_count_matches"] = (
        report["n_recordings"] == EXPECTED_RECORDINGS
    )

    if "index_dose_mg" in df.columns:
        dose = pd.to_numeric(df["index_dose_mg"], errors="coerce")
        report["dose"] = {
            "positive": int((dose > 0).sum()),
            "zero": int((dose == 0).sum()),
            "negative": int((dose < 0).sum()),
            "missing_or_non_numeric": int(dose.isna().sum())
        }

    target = find_column(df, POSSIBLE_TARGETS)
    current = find_column(df, POSSIBLE_CURRENT)
    direction = find_column(df, POSSIBLE_DIRECTION)

    report["detected_target_column"] = target
    report["detected_current_column"] = current
    report["detected_direction_column"] = direction

    if target:
        y = pd.to_numeric(df[target], errors="coerce")
        report["target_distribution"] = {
            str(k): int(v)
            for k, v in y.value_counts(dropna=False).items()
        }
        report["target_outside_0_to_5"] = int(
            (y.notna() & ~y.between(0, 5)).sum()
        )
        report["labelled_episodes"] = int(y.notna().sum())
    else:
        report["labelled_episodes"] = None
        report["warning"] = (
            "Target column not recognised automatically. "
            "Inspect the data dictionary or separate labels file."
        )

    if current and target:
        a = pd.to_numeric(df[current], errors="coerce")
        b = pd.to_numeric(df[target], errors="coerce")
        delta = b - a

        report["derived_direction_counts"] = {
            "decrease": int((delta < 0).sum()),
            "unchanged": int((delta == 0).sum()),
            "increase": int((delta > 0).sum())
        }

        if direction:
            report["direction_values"] = (
                df[direction].value_counts(dropna=False)
                .astype(int).to_dict()
            )
            report["direction_mapping_verified"] = False
            report["direction_note"] = (
                "Compare encoded direction labels with sign(target-current). "
                "The official class encoding must be checked manually."
            )

    with open(output_dir / "episode_audit.json", "w") as f:
        json.dump(to_jsonable(report), f, indent=2)

    print("Episodes:", report["n_episodes"])
    print("Recordings:", report["n_recordings"])
    print("Detected target:", target)
    print("Detected current MOAA/S:", current)
    print("Detected direction:", direction)

    return report


def audit_leakage(df, output_dir):
    print("\n[3] SCREENING POTENTIAL LEAKAGE")

    rows = []

    for col in df.columns:
        name = str(col)
        matched = [
            p for p in FUTURE_PATTERNS
            if re.search(p, name, re.I)
        ]

        if matched:
            rows.append({
                "column": name,
                "reason": ", ".join(matched),
                "status": "REVIEW",
                "confirmed_leakage": False,
                "decision": "Not approved until timing/provenance checked"
            })

    # Known target columns are excluded regardless of naming.
    for col in [find_column(df, POSSIBLE_TARGETS),
                find_column(df, POSSIBLE_DIRECTION)]:
        if col and col not in [r["column"] for r in rows]:
            rows.append({
                "column": col,
                "reason": "target or target-derived label",
                "status": "EXCLUDE",
                "confirmed_leakage": True,
                "decision": "Never use as a predictor"
            })

    pd.DataFrame(
        rows,
        columns=[
            "column", "reason", "status",
            "confirmed_leakage", "decision"
        ]
    ).to_csv(output_dir / "leakage_flags.csv", index=False)

    print(f"Flagged {len(rows)} columns for review")
    print(
        "Important: future projected PK values are not automatically "
        "leakage if computed only from permitted information."
    )
    print(
        "A filename/column-name audit cannot prove signal timestamps "
        "or feature provenance."
    )


def make_grouped_cv(df, output_dir):
    print("\n[4] CREATING GROUPED CROSS-VALIDATION")

    if df["recording_id"].isna().any():
        raise ValueError("Missing recording_id values")

    if df["episode_id"].isna().any():
        raise ValueError("Missing episode_id values")

    if df["episode_id"].duplicated().any():
        raise ValueError("Duplicate episode IDs")

    groups = df["recording_id"].astype(str)
    if groups.nunique() < N_SPLITS:
        raise ValueError("Not enough recordings for five folds")

    # Deterministic ordering makes the output reproducible.
    ordered = df.sort_values(
        ["recording_id", "episode_id"],
        key=lambda s: s.astype(str)
    ).reset_index(drop=True)

    groups = ordered["recording_id"].astype(str)
    cv = GroupKFold(n_splits=N_SPLITS)

    assignment = ordered[
        ["episode_id", "recording_id"]
    ].copy()
    assignment["fold"] = -1

    summary = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(ordered, groups=groups)
    ):
        train_groups = set(groups.iloc[train_idx])
        val_groups = set(groups.iloc[val_idx])

        overlap = train_groups & val_groups
        assert not overlap, f"Leakage in fold {fold}"

        assignment.loc[val_idx, "fold"] = fold

        summary.append({
            "fold": fold,
            "train_episodes": len(train_idx),
            "val_episodes": len(val_idx),
            "train_recordings": len(train_groups),
            "val_recordings": len(val_groups),
            "overlapping_recordings": len(overlap)
        })

    assert (assignment["fold"] >= 0).all()

    assignment.to_csv(
        output_dir / "grouped_cv_splits.csv", index=False
    )
    pd.DataFrame(summary).to_csv(
        output_dir / "cv_summary.csv", index=False
    )

    print(pd.DataFrame(summary).to_string(index=False))
    return assignment


def recording_dose_balanced_mae(
    df, y_true, y_pred,
    dose_column="index_dose_mg"
):
    """
    Provisional recording/dose-balanced MAE.

    Computes MAE within each recording and dose stratum,
    averages recordings equally within each stratum,
    then averages the two dose strata equally.

    This must be compared with the official scoring script
    before being described as the exact challenge metric.
    """
    if len(df) != len(y_true) or len(df) != len(y_pred):
        raise ValueError("Prediction length mismatch")

    work = pd.DataFrame({
        "recording_id": df["recording_id"].to_numpy(),
        "dose": pd.to_numeric(
            df[dose_column], errors="coerce"
        ).to_numpy(),
        "actual": np.asarray(y_true, dtype=float),
        "predicted": np.asarray(y_pred, dtype=float)
    })

    if work.isna().any().any():
        raise ValueError("Missing values in scoring inputs")

    work["stratum"] = np.where(
        work["dose"] > 0, "positive", "zero"
    )
    work["abs_error"] = (
        work["actual"] - work["predicted"]
    ).abs()

    per_recording = (
        work.groupby(["stratum", "recording_id"])["abs_error"]
        .mean()
        .reset_index()
    )

    per_stratum = (
        per_recording.groupby("stratum")["abs_error"]
        .mean()
    )

    if set(per_stratum.index) != {"positive", "zero"}:
        raise ValueError("Both dose strata are required")

    return {
        "balanced_mae": float(per_stratum.mean()),
        "positive_mae": float(per_stratum["positive"]),
        "zero_mae": float(per_stratum["zero"]),
        "ordinary_mae": float(work["abs_error"].mean())
    }


def baseline_check(df, report, output_dir):
    print("\n[5] CHECKING BASELINE SCORING")

    target = report["detected_target_column"]
    current = report["detected_current_column"]

    result = {
        "status": "not calculated",
        "note": "No recognised target/current MOAA/S pair"
    }

    if (
        target and current
        and "index_dose_mg" in df.columns
    ):
        y = pd.to_numeric(df[target], errors="coerce")
        pred = pd.to_numeric(df[current], errors="coerce")
        valid = (
            y.notna() & pred.notna()
            & df["recording_id"].notna()
            & pd.to_numeric(
                df["index_dose_mg"], errors="coerce"
            ).notna()
        )

        subset = df.loc[valid]
        if len(subset) and (
            (subset["index_dose_mg"] > 0).any()
            and (subset["index_dose_mg"] == 0).any()
        ):
            result = recording_dose_balanced_mae(
                subset, y.loc[valid], pred.loc[valid]
            )
            result["status"] = "calculated"
            result["baseline"] = "last observed MOAA/S"
            result["n_scored"] = len(subset)

    with open(output_dir / "baseline_scores.json", "w") as f:
        json.dump(to_jsonable(result), f, indent=2)

    print(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", required=True,
        help="Path to the downloaded DOSE-I folder"
    )
    parser.add_argument(
        "--output", default="dose_i_audit",
        help="Directory for audit reports"
    )
    args = parser.parse_args()

    data_dir = Path(args.data).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()

    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    inventory_files(data_dir, output_dir)

    episode_path = locate_episodes(data_dir)
    print("\nUsing episode table:", episode_path)

    df = pd.read_csv(episode_path)

    report = audit_episodes(df, output_dir)
    audit_leakage(df, output_dir)
    make_grouped_cv(df, output_dir)
    baseline_check(df, report, output_dir)

    print("\nAUDIT FINISHED")
    print("Reports saved in:", output_dir)
    print(
        "\nNote: Official labels, time provenance, PK permissions, "
        "signal window alignment and scoring equivalence still "
        "require verification against challenge documentation."
    )


if __name__ == "__main__":
    main()
