# UpKeep

UpKeep is an early-warning system for wind turbines. It uses turbine sensor readings to predict what component temperatures should normally be and identify unusual behaviour.

The system aims to detect potential problems with components such as gearbox and generator bearings before a fault occurs. It uses green, yellow and red health statuses and provides explanations for warnings.

## Project goals

- Predict normal component temperatures using wind speed, power output and ambient temperature.
- Detect unusual temperature behaviour using prediction residuals.
- Identify abnormal patterns using an anomaly detection model.
- Measure the relationship between high-gust periods and component wear.
- Display turbine health and warnings through a Streamlit dashboard.

## Technology

- Python 3.11
- pandas and pyarrow
- LightGBM
- scikit-learn
- joblib
- Streamlit and Plotly
- python-dotenv
- pytest

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/wcs-ai-2026/UpKeep.git
cd UpKeep
```

### 2. Create a virtual environment

```bash
python3.11 -m venv .venv
```

### 3. Activate the virtual environment

On macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the temporary stubs

The project currently includes temporary implementations in `src/upkeep/stubs.py`. These allow team members to build and test other parts of the system before all the real components are ready.

To check that the stubs can be imported, run:

```bash
python -c "from src.upkeep.stubs import make_features, NormalModel, explain, score_reading; print('UpKeep stubs imported successfully')"
```

The stubs return sample data and fixed model predictions. They are not the final predictive models.

## Dataset

UpKeep uses the CARE to Compare wind turbine dataset.

The dataset is downloaded separately from Zenodo. Place the downloaded raw files in:

```text
data/raw/
```

The raw dataset must not be committed to GitHub.

The team also uses a smaller seed sample in `data/seed/` so development can begin without downloading the full dataset.
### How to download the dataset

1. Open the [CARE to Compare dataset on Zenodo](https://zenodo.org/records/15846963).
2. Find `CARE_To_Compare.zip` under the Files section.
3. Download the ZIP file (approximately 5.5 GB).
4. Extract the downloaded files into `data/raw/`.

Do not upload the raw dataset to GitHub.

## How the models are trained and what they predict

UpKeep uses two kinds of models. First, a separate LightGBM model per turbine
part predicts what each sensor reading should look like under normal
operation. Second, an Isolation Forest looks at the residuals (actual minus
expected) from those LightGBM models together, and gives one combined
anomaly score.

All models are trained per dataset (datasets 0, 10 and 25) and only on the
`train` split of the cleaned readings, so the calibration and held-out
windows stay unseen during fitting.

### Gearbox bearing temperature

Predicts `gearbox_bearing_temp`.

Features used: wind_speed_avg, grid_power_avg, ambient_temp, gust_factor,
turbulence, wind_jump, gusts_last_24h, gusts_last_7d, temp_1h_ago, hour_of_day.

Trained by `train_lgbm_gearbox.py`, straight from the cleaned CSV, no feature
parquet needed. Saved as `models_saved/lgbm_gearbox_bearing_temp_<dataset>.joblib`.

### Generator bearing 1 and generator bearing 2 temperature

Predicts `generator_bearing_1_temp` and `generator_bearing_2_temp` (two
separate models, same setup).

Features used: the same set as above minus temp_1h_ago (that one is actually
the gearbox's lag feature), plus each target's own lag feature
(`generator_bearing_1_temp_1h_ago` or `generator_bearing_2_temp_1h_ago`).

Trained by `train_lgbm_generator.py`, which merges the cleaned readings with
the engineered features parquet on `row_id` to get these lag columns. Saved
as `models_saved/lgbm_generator_bearing_1_temp_<dataset>.joblib` and the
`_2_` equivalent.

### Gearbox oil temperature (bonus, third part)

Predicts `gearbox_oil_temp`, same feature list and setup as the gearbox
bearing model. Trained by `train_lgbm_gearbox_oil.py`. This part is extra,
outside the three official monitored parts used for health scoring.

All LightGBM models use the locked settings from DECISIONS.md:
`n_estimators=300, learning_rate=0.05, random_state=42`.

### Isolation Forest (combined anomaly score)

Trained by `train_iforest.py`. It does not look at sensor readings directly.
Instead, it takes the out-of-sample residuals (actual minus expected) from
the three official part models (gearbox bearing, generator bearing 1,
generator bearing 2) together as its three input columns, and learns what a
normal combination of residuals looks like.

Settings: `n_estimators=200, random_state=42`. Its raw score is calibrated
using the 1st and 99th percentile of the training residuals' scores, so the
output `anomaly_score` is a value between 0 and 1.

Saved as `models_saved/iforest_<dataset>.joblib`. This anomaly score is
informational only. It is shown alongside each reading but does not affect
the health colour (green/yellow/red) decision, which is driven separately by
`src/upkeep/health/levels.py`.

## Evaluating advance warnings

Run `python src/run_eval.py` to write `eval_results.csv` and one row per Farm A
fault to `fault_eval_results.csv`. The fault list in `Data/fault_events.csv`
combines dates and fault types from `Data/event_info.csv` with turbine IDs
from the cleaned datasets. Eval uses the event's start row ID to align its
source date with the replay timeline.

The warning report reads `Data/live/eval/health_<dataset_id>.jsonl` from replay
in evaluation mode with the prediction split. Use `--health-dir` for a
different replay output directory. The default window starts seven days
before the fault and ends just before the fault starts. Set `--window-days`
to change it. The first yellow or red reading in that window determines the
lead time. The report leaves the warning result blank when coverage is
incomplete and no warning was observed. The eligible and scored reading
counts show coverage within the available held-out data.

The included report is a preview from linear models fitted on the training
split, using the existing noise calibration and provisional health thresholds.

## Full scorecard (all models + health levels)

One command scores every model and the green/yellow/red health levels:

```bash
python src/full_eval.py                         # datasets 0, 10 and 25
python src/full_eval.py --datasets 0 3 10 25 72 # any other datasets
```

It writes the scorecard tables to `eval/scorecard/` (`model_accuracy.csv`,
`iforest_separation.csv`, `health_summary.csv`, `health_faults.csv`,
`health_colour_mix.csv` and `notes.csv`). Steps:

1. Loads `Data/cln/<n>_cln.csv` and the features in
   `Data/processed/features_<n>.parquet` (built if missing).
2. Trains the baseline and linear models on the train split and writes their
   predictions to `predictions/`. LightGBM is never retrained; its locked
   predictions are used as they are.
3. Model accuracy (MAE, RMSE, bias) on the held-out rows, before and after
   the fault starts.
4. Isolation Forest: anomaly scores in healthy time vs the warning window (AUC).
5. Health levels for each model that has saved models in `models_saved/`:
   noise levels, replay of the held-out rows into `Data/live/full_eval/<model>/`,
   faults warned, lead time, false reds and the share of time in each colour.

Health levels for LightGBM need the locked models from the shared Drive
folder in `models_saved/`; without them that part is skipped and `notes.csv`
says so. Use `--skip-health` to score model accuracy only, and
`python src/full_eval.py --help` for the other options.

## Project structure

```text
UpKeep/
├── README.md
├── CONTRACTS.md
├── SENSORS.md
├── FEATURES.md
├── requirements.txt
├── .env.example
├── data/
│   ├── raw/
│   ├── seed/
│   ├── processed/
│   └── live/
├── src/
│   └── upkeep/
│       ├── stubs.py
│       ├── data/
│       ├── features/
│       ├── models/
│       ├── health/
│       ├── explain/
│       └── stream/
├── predictions/
├── eval/
├── app/
└── tests/
```

## Development guidelines

- Create a separate Git branch for each Jira ticket.
- Do not push directly to `main`.
- Submit changes through pull requests.
- Keep the `main` branch working.
- Never commit raw datasets, saved models or real `.env` files.
- Use the shared contracts when connecting different parts of the system.

## Important notes

UpKeep provides early warnings to support maintenance decisions. It does not control turbines or replace human maintenance decisions.
