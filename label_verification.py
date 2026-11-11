
import pandas as pd

episodes = pd.read_csv("data/training/episodes.csv")
labels = pd.read_csv("data/training/labels.csv")
info = pd.read_csv("data/training/recordings_info.csv")
history = pd.read_csv("data/training/propofol_history.csv")

# 1. Validate episode-to-label linkage
assert episodes.episode_id.is_unique
assert labels.episode_id.is_unique
assert set(episodes.episode_id) == set(labels.episode_id)

data = episodes.merge(
    labels, on="episode_id", validate="one_to_one"
)
print("Joined episodes:", len(data))
print("\nTarget MOAA/S distribution:")
print(data.target_moaas.value_counts().sort_index())
print("\nDirection distribution:")
print(data.direction_of_change.value_counts())
print("\nTarget offset statistics:")
print(data.target_offset_s.describe())

# 2. Check encoded direction
print("\nTarget change vs direction:")
print(pd.crosstab(
    data.target_change,
    data.direction_of_change
))

# 3. Inspect predefined recording folds
assert info.recording_id.is_unique
print("\nProvided CV folds:")
print(info.cv_fold.value_counts().sort_index())

folds = data.merge(
    info[["recording_id", "cv_fold"]],
    on="recording_id",

    validate="many_to_one"
)
assert folds.cv_fold.notna().all()
assert folds.groupby("recording_id").cv_fold.nunique().max() == 1

print("\nEpisodes per official fold:")
print(folds.cv_fold.value_counts().sort_index())

# 4. Check historical dose timing
print("\nPropofol history timing:")
print(history.time_s.describe())
print("Positive historical timestamps:",
      (history.time_s > 0).sum())

# 5. Save joined metadata (labels are for training only)
data.to_csv("dose_i_audit/training_episodes_with_labels.csv", index=False)
folds[["episode_id", "recording_id", "cv_fold"]].to_csv(
    "official_cv_splits.csv", index=False
)

print("\nChecks complete.")
