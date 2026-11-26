# DOSE-I challenge data

Each row in `episodes.csv` defines one prediction episode at time `t`. The input covers the 30 seconds before `t`. The label is a MOAA/S assessment approximately 60 seconds after `t`.

An episode has either a positive `index_dose_mg` or an `index_dose_mg` of 0 mg. An episode with 0 mg may contain completed Propofol administrations before `t`, including within the input window.

Source: DOSE-I v2. Data DOI: `10.5281/zenodo.18483292`. Version used: `local DOSE-I v2; version DOI not resolved offline`. Extraction code version: `1.0`.

## Check downloaded files

From the project root, run:

```bash
python scripts/verify_data.py
```

This checks whether the downloaded challenge files are complete and unchanged.

Install the Python dependencies if needed:

```bash
python -m pip install -r scripts/requirements.txt
```

## Files

- `episodes.csv`: index time, index dose, prior-dose summaries, and signal availability. Columns in order: `episode_id`, `recording_id`, `index_time`, `index_dose_mg`, `cumulative_prior_propofol_mg`, `time_since_previous_propofol_s`, `eeg_1_available`, `eeg_2_available`, `ecg_available`, `pleth_available`, `resp_available`, `eleveld_available`.
- `recordings_info.csv`: baseline recording information and a five-fold recording-wise `cv_fold` assignment. Recording counts by fold: {0: 33, 1: 34, 2: 34, 3: 34, 4: 34}.
- `labels.csv`: target MOAA/S, target offset, and direction of change.
- `propofol_history.csv`: grouped administrations before `t`, with time relative to `t`.
- `signals.h5`: signals, numerics, pEEG, and Eleveld data for each episode. Artifact annotations are not distributed; participants can detect artifacts themselves.
- `SHA256SUMS.txt`: hashes checked by `scripts/verify_data.py`.

## Time and signals

Biosignals, numerics, and pEEG use seconds relative to `t`. Their input interval is `[-30,0)`, and values at `t` are not included. Eleveld is separate: it uses native rows `-29` through `0` relative to its index row.

Signals keep their source sample times. They are not resampled, padded, interpolated, or forward-filled. Missing values remain `NaN`, and missing modalities are marked in `episodes.csv`. Artifact annotations are not included; biosignals are unchanged.

Each HDF5 signal group contains `time_s` and a two-dimensional `values` array. The `columns` and `units` attributes describe the array. Signal channels are EEG_1, EEG_2, ECG, PLETH, and RESP. Training ECG uses source `Intellivue/ECG_II` and is published as `Intellivue/ECG`. The `numerics` group contains ECG_HR, RR, PLETH_SAT_O2, PLETH_HR, PLETH_PERF_REL, NIBP_SYS, NIBP_DIA, and NIBP_MEAN.

EEG values are in µV. 

## pEEG

The pEEG timestamp marks the centre of the calculation window. Each value is shifted by its `forward_support_s` to the time when the complete window was available. The stored pEEG `time_s` is the time when the complete calculation window was available, relative to the episode index. Only values in `[-30,0)` are included. Source missing values remain `NaN`.

Applied forward-support groups in seconds (rounded upward for the 1-second source grid): {"4": ["abs_theta", "abs_alpha", "abs_beta1", "abs_beta2", "abs_gamma", "rel_theta", "rel_alpha", "rel_beta1", "rel_beta2", "rel_gamma", "MF", "SEF95", "WSMF30", "WSMF49", "PE31", "PE32", "PE61", "SFS", "CFS", "PFS", "WSMF_Klimpel"], "5": ["abs_delta2", "rel_delta2"], "7": ["abs_delta1", "rel_delta1"], "8": ["MF_Jordan", "SEF95_Jordan", "WSMF30_16", "WSMF49_16", "WSMF_Klimpel_16"], "11": ["abs_subdelta", "rel_subdelta", "sync_theta", "sync_alpha", "sync_beta1", "sync_beta2", "sync_gamma"], "12": ["sync_delta2"], "14": ["sync_delta1"], "18": ["sync_subdelta"]}.

Parameters omitted because their support remains unresolved: [].

Parameter availability:

```text
abs_subdelta: 1282/1324
abs_delta1: 1314/1324
abs_delta2: 1323/1324
abs_theta: 1324/1324
abs_alpha: 1324/1324
abs_beta1: 1324/1324
abs_beta2: 1324/1324
abs_gamma: 1324/1324
rel_subdelta: 1282/1324
rel_delta1: 1314/1324
rel_delta2: 1323/1324
rel_theta: 1324/1324
rel_alpha: 1324/1324
rel_beta1: 1324/1324
rel_beta2: 1324/1324
rel_gamma: 1324/1324
sync_subdelta: 1240/1324
sync_delta1: 1293/1324
sync_delta2: 1317/1324
sync_theta: 1323/1324
sync_alpha: 1323/1324
sync_beta1: 1323/1324
sync_beta2: 1323/1324
sync_gamma: 1323/1324
MF: 1299/1324
SEF95: 1299/1324
WSMF30: 1299/1324
WSMF49: 1299/1324
PE31: 1299/1324
PE32: 1299/1324
PE61: 1299/1324
SFS: 1299/1324
CFS: 1299/1324
PFS: 1299/1324
WSMF_Klimpel: 1299/1324
MF_Jordan: 1246/1324
SEF95_Jordan: 1246/1324
WSMF30_16: 1246/1324
WSMF49_16: 1246/1324
WSMF_Klimpel_16: 1246/1324
```

The pEEG source also contains copied vital signs and event labels. These columns are not stored in the pEEG group: Intellivue/ECG_HR, Intellivue/PLETH_HR, Intellivue/RR, Intellivue/PLETH_SAT_O2, Propofol, MOAAS, SOC, Endoscopy.

## Eleveld

Eleveld is supplied on its native 1-Hz grid. The row at `time_s = 0` is the Eleveld grid row corresponding to the episode index. For positive-dose episodes, it includes the deterministic update from the known index dose. Up to 30 rows ending at that row are stored in the `eleveld` group.

## Recording information and folds

Included baseline fields: ASA, age, sex, height, weight, bmi, drugs_bblocker, drugs_opioids, drugs_neuroleptics, drugs_benzodiazepines, drugs_antiepileptics, conditions_OHS, conditions_SAS, conditions_oHE, conditions_CHF, handedness, care_type, endoscopy_type.

Recording-level summaries and fields that use later procedure data are excluded. The five CV folds keep each recording in one fold. They are suggested validation folds, not a test set.

## Load one episode

```python
from load_data import load_challenge_data

# Pass the directory containing the requested participant files.
data = load_challenge_data("/path/to/train", split="train")
episode = data.load_episode("episode_0001")
eeg = episode["signals"]["eeg"]
```

Participants normally only need `scripts/load_data.py`. Add the downloaded
`scripts/` directory to `PYTHONPATH` before importing it.
