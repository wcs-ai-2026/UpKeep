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

## Trained models and noise files

Saved models are not in GitHub (`models_saved/` is gitignored). Download the 15
locked model files (datasets 0, 10 and 25) from the team's shared Drive folder
into `models_saved/`. Then generate the noise files, which the health colours
need:

```bash
PYTHONPATH=src python -m upkeep.health.noise --datasets 0 10 25
```

This writes `models_saved/lgbm_noise_0.json`, `lgbm_noise_10.json` and
`lgbm_noise_25.json` in about a minute. It only uses each dataset's training
split, never the locked test rows. With the pinned requirements your values
should match the T-16 entry in `DECISIONS.md` (tiny differences between machines
are possible; see the Nov 15 pinning note there). Values in degC:

| Dataset | Gearbox bearing | Generator bearing 1 | Generator bearing 2 |
|---|---|---|---|
| 0 | 0.730 | 1.261 | 2.151 |
| 10 | 0.799 | 2.052 | 1.244 |
| 25 | 0.785 | 1.602 | 1.915 |

Without the noise files every turbine shows as unknown instead of green, yellow
or red.

## Running the live pipeline (replay)

The replay plays saved readings through the live pipeline as if they were
arriving in real time. Each reading is scored by `score_reading()`
(`src/upkeep/stream/live.py`) and written as one line of JSON.

Whole wind farm, as the dashboard would show it (writes `Data/live/health.jsonl`):

```bash
PYTHONPATH=src python -m upkeep.stream.replay --datasets 0 10 25 --mode farm
```

One file per dataset, for evaluation (writes `Data/live/eval/health_A-<n>.jsonl`):

```bash
PYTHONPATH=src python -m upkeep.stream.replay --datasets 0 10 25 --mode evaluation
```

Useful options:

| Option | What it does |
|---|---|
| `--split prediction` / `train` / `all` | Which rows to replay. Default `prediction` (the locked test period) |
| `--start 2023-03-01 --end 2023-04-01` | Only readings in this date window (start included, end excluded) |
| `--limit 500` | Stop after this many readings |
| `--speed 0.5` | Wait this many seconds between readings (for a live-looking demo) |
| `--no-explain` | Leave out Karim's explanations (on by default for yellow/red) |
| `--no-anomaly` | Leave out the Isolation Forest `anomaly_score` (on by default) |
| `--output` / `--output-dir` | Where to write (farm / evaluation mode) |

Output files are overwritten on each run. The command prints a summary with
colour counts per turbine and latency figures.

Every line follows the health format in `CONTRACTS.md`: `health` (green,
yellow, red or `null` when nothing could be scored), `health_score`, the
`residuals` per part in degC, `anomaly_score`, `reasons` and `sentence` for
yellow/red alerts, `fault_event` / `days_to_fault` (display and evaluation
only), and `latency_ms` (time to score that reading). A value that cannot be
computed, such as a residual when a sensor is missing, is written as `null`,
never guessed.

Colours use the thresholds validated in SCRUM-46 (`VALIDATED_CONFIG` in
`src/upkeep/health/levels.py`): yellow at 3 and red at 5 times a part's normal
noise level, held for 3 hours.

Speed: a month of all three turbines (11,010 readings, March 2023, full
pipeline) replays in about 50 seconds on an M1 laptop, about 4.3 ms per
reading.

Known limits:

- Only datasets 0, 10 and 25 have seed data and trained models.
- Explanations only list parts at least 5 degC from expected, so a smaller
  alert can have no reasons yet (the summary counts these as
  `alerts_without_reasons`).
- The Streamlit pages in `app/` do not read `health.jsonl` yet: the farm page
  uses the temporary stubs, and the turbine page reads the files in
  `predictions/`.

## Running the dashboard

```bash
streamlit run app/farm.py
streamlit run app/turbine.py
```

## Running the tests

```bash
PYTHONPATH=src python -m pytest -q
```

Tests that need the seed data or the trained models are skipped when those
files are missing, so download the models and generate the noise files first
for a full run.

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
