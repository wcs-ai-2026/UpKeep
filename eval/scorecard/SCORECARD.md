# UpKeep scorecard: all models + health levels

Generated 2026-12-01 by `python src/full_eval.py` (SCRUM-67).

- Datasets: A-0, A-10, A-25
- Models: baseline, linear, lgbm (plus Isolation Forest)
- Only the held-out `prediction` rows are scored. Models never trained on them.
- Warning window: 7 days before each fault.
- Health thresholds: UNTUNED placeholder (yellow at z >= 3, red at z >= 5, held for 3 h).

## Headline: most accurate model per part (before the fault)

Lower MAE is better. Target: under 2 deg C.

| part | model | mae_c | readings |
|---|---|---|---|
| gearbox_bearing | lgbm | 0.764 | 2388 |
| generator_bearing_1 | lgbm | 1.990 | 2388 |
| generator_bearing_2 | lgbm | 1.708 | 2388 |

## 1. Model accuracy (deg C)

`before_fault` = normal running, which is what the models should predict well.
`after_fault_start` = the fault has begun; a bigger error here is expected and useful.

| model | part | dataset | period | readings | mae_c | rmse_c | bias_c | meets_2c_target |
|---|---|---|---|---|---|---|---|---|
| baseline | gearbox_bearing | A-0 | before_fault | 158 | 7.329 | 8.937 | -6.455 | False |
| baseline | gearbox_bearing | A-0 | after_fault_start | 2207 | 8.077 | 9.233 | -0.049 |  |
| baseline | gearbox_bearing | A-10 | before_fault | 288 | 6.962 | 8.267 | -3.370 | False |
| baseline | gearbox_bearing | A-10 | after_fault_start | 980 | 6.900 | 8.343 | 3.224 |  |
| baseline | gearbox_bearing | A-25 | before_fault | 1942 | 7.060 | 8.370 | 1.447 | False |
| baseline | gearbox_bearing | A-25 | after_fault_start | 0 |  |  |  |  |
| baseline | gearbox_bearing | all | before_fault | 2388 | 7.066 | 8.396 | 0.343 | False |
| baseline | gearbox_bearing | all | after_fault_start | 3187 | 7.715 | 8.969 | 0.957 |  |
| baseline | generator_bearing_1 | A-0 | before_fault | 158 | 7.991 | 9.214 | -5.516 | False |
| baseline | generator_bearing_1 | A-0 | after_fault_start | 2206 | 14.933 | 18.377 | 6.530 |  |
| baseline | generator_bearing_1 | A-10 | before_fault | 288 | 8.334 | 10.096 | -7.587 | False |
| baseline | generator_bearing_1 | A-10 | after_fault_start | 980 | 9.291 | 12.611 | 3.390 |  |
| baseline | generator_bearing_1 | A-25 | before_fault | 1942 | 13.811 | 16.951 | 3.621 | False |
| baseline | generator_bearing_1 | A-25 | after_fault_start | 0 |  |  |  |  |
| baseline | generator_bearing_1 | all | before_fault | 2388 | 12.766 | 15.861 | 1.665 | False |
| baseline | generator_bearing_1 | all | after_fault_start | 3186 | 13.198 | 16.815 | 5.564 |  |
| baseline | generator_bearing_2 | A-0 | before_fault | 158 | 9.195 | 10.400 | -6.135 | False |
| baseline | generator_bearing_2 | A-0 | after_fault_start | 2207 | 17.748 | 20.620 | 9.648 |  |
| baseline | generator_bearing_2 | A-10 | before_fault | 288 | 5.983 | 7.155 | -4.398 | False |
| baseline | generator_bearing_2 | A-10 | after_fault_start | 980 | 7.568 | 9.773 | 4.803 |  |
| baseline | generator_bearing_2 | A-25 | before_fault | 1942 | 12.980 | 15.682 | 5.286 | False |
| baseline | generator_bearing_2 | A-25 | after_fault_start | 0 |  |  |  |  |
| baseline | generator_bearing_2 | all | before_fault | 2388 | 11.886 | 14.606 | 3.363 | False |
| baseline | generator_bearing_2 | all | after_fault_start | 3187 | 14.617 | 17.995 | 8.158 |  |
| linear | gearbox_bearing | A-0 | before_fault | 73 | 2.064 | 2.421 | -0.834 | False |
| linear | gearbox_bearing | A-0 | after_fault_start | 2195 | 1.861 | 2.474 | -0.416 |  |
| linear | gearbox_bearing | A-10 | before_fault | 288 | 2.338 | 2.947 | -0.106 | False |
| linear | gearbox_bearing | A-10 | after_fault_start | 974 | 2.146 | 3.099 | -0.186 |  |
| linear | gearbox_bearing | A-25 | before_fault | 1600 | 1.367 | 1.757 | 0.007 | True |
| linear | gearbox_bearing | A-25 | after_fault_start | 0 |  |  |  |  |
| linear | gearbox_bearing | all | before_fault | 1961 | 1.536 | 2.003 | -0.041 | True |
| linear | gearbox_bearing | all | after_fault_start | 3169 | 1.949 | 2.682 | -0.345 |  |
| linear | generator_bearing_1 | A-0 | before_fault | 73 | 2.524 | 2.772 | -1.039 | False |
| linear | generator_bearing_1 | A-0 | after_fault_start | 2194 | 2.077 | 2.614 | -0.166 |  |
| linear | generator_bearing_1 | A-10 | before_fault | 288 | 1.538 | 2.015 | 0.062 | True |
| linear | generator_bearing_1 | A-10 | after_fault_start | 974 | 2.232 | 3.000 | -0.461 |  |
| linear | generator_bearing_1 | A-25 | before_fault | 1600 | 2.196 | 2.860 | -0.655 | False |
| linear | generator_bearing_1 | A-25 | after_fault_start | 0 |  |  |  |  |
| linear | generator_bearing_1 | all | before_fault | 1961 | 2.112 | 2.749 | -0.564 | False |
| linear | generator_bearing_1 | all | after_fault_start | 3168 | 2.125 | 2.739 | -0.257 |  |
| linear | generator_bearing_2 | A-0 | before_fault | 73 | 2.947 | 3.455 | -1.869 | False |
| linear | generator_bearing_2 | A-0 | after_fault_start | 2195 | 3.319 | 4.332 | 0.871 |  |
| linear | generator_bearing_2 | A-10 | before_fault | 288 | 1.065 | 1.359 | -0.368 | True |
| linear | generator_bearing_2 | A-10 | after_fault_start | 974 | 1.347 | 1.890 | -0.217 |  |
| linear | generator_bearing_2 | A-25 | before_fault | 1600 | 1.995 | 2.584 | 0.230 | True |
| linear | generator_bearing_2 | A-25 | after_fault_start | 0 |  |  |  |  |
| linear | generator_bearing_2 | all | before_fault | 1961 | 1.894 | 2.483 | 0.064 | True |
| linear | generator_bearing_2 | all | after_fault_start | 3169 | 2.713 | 3.755 | 0.537 |  |
| lgbm | gearbox_bearing | A-0 | before_fault | 158 | 1.028 | 1.552 | 0.354 | True |
| lgbm | gearbox_bearing | A-0 | after_fault_start | 2207 | 1.226 | 2.092 | -0.419 |  |
| lgbm | gearbox_bearing | A-10 | before_fault | 288 | 1.166 | 1.735 | 0.544 | True |
| lgbm | gearbox_bearing | A-10 | after_fault_start | 980 | 1.004 | 1.832 | -0.251 |  |
| lgbm | gearbox_bearing | A-25 | before_fault | 1942 | 0.683 | 0.927 | 0.213 | True |
| lgbm | gearbox_bearing | A-25 | after_fault_start | 0 |  |  |  |  |
| lgbm | gearbox_bearing | all | before_fault | 2388 | 0.764 | 1.105 | 0.262 | True |
| lgbm | gearbox_bearing | all | after_fault_start | 3187 | 1.157 | 2.015 | -0.368 |  |
| lgbm | generator_bearing_1 | A-0 | before_fault | 158 | 1.488 | 1.940 | 0.053 | True |
| lgbm | generator_bearing_1 | A-0 | after_fault_start | 2206 | 1.624 | 2.197 | -0.156 |  |
| lgbm | generator_bearing_1 | A-10 | before_fault | 288 | 1.496 | 2.027 | -0.253 | True |
| lgbm | generator_bearing_1 | A-10 | after_fault_start | 980 | 2.164 | 3.099 | -0.407 |  |
| lgbm | generator_bearing_1 | A-25 | before_fault | 1942 | 2.104 | 2.902 | -0.811 | False |
| lgbm | generator_bearing_1 | A-25 | after_fault_start | 0 |  |  |  |  |
| lgbm | generator_bearing_1 | all | before_fault | 2388 | 1.990 | 2.755 | -0.686 | True |
| lgbm | generator_bearing_1 | all | after_fault_start | 3186 | 1.790 | 2.509 | -0.233 |  |
| lgbm | generator_bearing_2 | A-0 | before_fault | 158 | 1.514 | 2.000 | 0.520 | True |
| lgbm | generator_bearing_2 | A-0 | after_fault_start | 2207 | 3.096 | 4.058 | 1.336 |  |
| lgbm | generator_bearing_2 | A-10 | before_fault | 288 | 1.177 | 1.582 | -0.184 | True |
| lgbm | generator_bearing_2 | A-10 | after_fault_start | 980 | 1.372 | 1.968 | -0.158 |  |
| lgbm | generator_bearing_2 | A-25 | before_fault | 1942 | 1.802 | 2.480 | 0.184 | True |
| lgbm | generator_bearing_2 | A-25 | after_fault_start | 0 |  |  |  |  |
| lgbm | generator_bearing_2 | all | before_fault | 2388 | 1.708 | 2.359 | 0.162 | True |
| lgbm | generator_bearing_2 | all | after_fault_start | 3187 | 2.566 | 3.549 | 0.877 |  |

## 2. Isolation Forest: higher scores before faults?

AUC compares the warning window with healthy time: 0.5 = coin flip, 1.0 = perfect.
It is blank when one of the two groups has no readings.

| dataset | healthy_readings | healthy_mean_score | warning_window_readings | warning_window_mean_score | fault_readings | fault_mean_score | auc_warning_vs_healthy | status |
|---|---|---|---|---|---|---|---|---|
| A-0 | 0 |  | 73 | 0.129 | 2194 | 0.368 |  | ok |
| A-10 | 0 |  | 288 | 0.245 | 974 | 0.258 |  | ok |
| A-25 | 1600 | 0.251 | 0 |  | 0 |  |  | ok |
| all | 1600 | 0.251 | 361 | 0.221 | 3168 | 0.334 | 0.440 | ok |

## 3. Health levels (green / yellow / red)

In-scope faults are gearbox and generator bearing faults, which the temperature models
are built to catch. False reds are red episodes (reds under 12 h apart count once) that
start in healthy time.

| model | faults_total | faults_judged | faults_warned | in_scope_faults_judged | in_scope_faults_warned | median_days_early | false_red_episodes | healthy_turbine_months | false_reds_per_turbine_month |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 2 | 2 | 0 | 2 | 0 |  | 0 | 0.443 | 0.000 |
| linear | 2 | 1 | 0 | 1 | 0 |  | 0 | 0.365 | 0.000 |

### Each fault

| model | dataset_id | fault_type | in_scope | eligible_readings | scored_readings | warning_detected | first_warning_health | lead_time_hours | status |
|---|---|---|---|---|---|---|---|---|---|
| baseline | A-0 | Generator bearing failure | True | 158 | 158 | False |  |  | complete |
| baseline | A-10 | Gearbox failure | True | 288 | 288 | False |  |  | complete |
| linear | A-0 | Generator bearing failure | True | 158 | 73 |  |  |  | partial_predictions |
| linear | A-10 | Gearbox failure | True | 288 | 288 | False |  |  | complete |

### Share of time in each colour (%)

| model | dataset_id | period | readings | pct_green | pct_yellow | pct_red | pct_unscored |
|---|---|---|---|---|---|---|---|
| baseline | A-0 | fault | 2207 | 98.60 | 1.40 | 0.00 | 0.00 |
| baseline | A-0 | warning_window | 158 | 100.00 | 0.00 | 0.00 | 0.00 |
| baseline | A-10 | fault | 980 | 99.39 | 0.61 | 0.00 | 0.00 |
| baseline | A-10 | warning_window | 288 | 100.00 | 0.00 | 0.00 | 0.00 |
| baseline | A-25 | healthy | 1942 | 100.00 | 0.00 | 0.00 | 0.00 |
| linear | A-0 | fault | 2207 | 99.46 | 0.00 | 0.00 | 0.54 |
| linear | A-0 | warning_window | 158 | 46.20 | 0.00 | 0.00 | 53.80 |
| linear | A-10 | fault | 980 | 99.39 | 0.00 | 0.00 | 0.61 |
| linear | A-10 | warning_window | 288 | 100.00 | 0.00 | 0.00 | 0.00 |
| linear | A-25 | healthy | 1942 | 82.39 | 0.00 | 0.00 | 17.61 |

## Notes and limits

- Health levels skipped for lgbm: 9 saved model(s) missing in models_saved/ (e.g. lgbm_gearbox_bearing_0.joblib).
- The linear model cannot use readings with a missing input, so it scores fewer readings
  than LightGBM (compare the `readings` column). The baseline uses no inputs at all.
- The Isolation Forest AUC for `all` compares readings from different turbines, because the
  healthy time and the warning windows come from different datasets.
- The held-out period is short (about 1 to 3 weeks per dataset), and for fault datasets it
  often starts less than the warning window before the fault, so check the coverage columns.
- With few faults, every count here is a very small sample.
