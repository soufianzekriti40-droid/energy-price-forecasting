# Architecture

> Status: Phases 1 and 2 (data pipeline, features, first model) are complete. Phase 3 (error analysis, explanations, model improvement, logbook) is built except for the final test on 2026. Phases 4 to 6 (RAG explainer, API, Docker, write-up) are not built yet. Last update: 2026-12-27.

## Goal

Forecast German day-ahead electricity prices (EUR/MWh) with a reproducible ML pipeline, and add a RAG-based explainer that answers plain-language questions about the data, the model's performance and its predictions. The explainer answers from artifacts the pipeline itself produces, so the ML half and the AI half form one system.

## Data flow

What exists today (Phase 1):

```
configs/config.yaml  (controls every stage)

SMARD ------------+   data/raw/smard/<series>/<resolution>/<week>.json
                  +-> ingestion -> data/raw/ -> cleaning -> data/interim/hourly.parquet -> validation -> reports/validation.json
Open-Meteo -------+   data/raw/open_meteo/<location>/<year>.json
```

Built in Phases 2 and 3:

```
hourly.parquet -> features -> baselines + gradient boosting -> reports/model_comparison.csv
                                   |
                                   +-> mlruns/ (logbook: settings, errors, code and data version)
                                   |
                                   +-> saved predictions, models and features
                                         -> error analysis -> reports/error_analysis_<period>.md
                                         -> SHAP           -> reports/explanations_<period>.md
```

Planned (Phases 4 and 5):

```
reports/ -> chunk and embed -> search index
user question -> retrieve from the index -> LLM answer with citations
```

## Design principles

1. **Config drives code.** Dates, series, locations, variables, limits and validation rules live in `configs/config.yaml`; features, split and model settings in `configs/modeling.yaml` (decision 025).
2. **Every stage reads one folder and writes another.** Each stage can be run, tested and debugged alone.
3. **Raw data is never edited.** Everything after ingestion can be rebuilt from `data/raw/`.
4. **Data and models are not versioned in Git.** The repo holds code, configs and documents; the pipeline regenerates the rest.
5. **UTC everywhere inside the pipeline.** Local time (Europe/Berlin) is only used for human-facing features such as hour of day. This avoids the 23 and 25 hour days of daylight saving.
6. **Gaps stay visible.** Cleaning never fills missing values; validation reports them; the model stage decides what to do with them.
7. **Fail loudly.** Inputs in the wrong time zone, a quarter-hourly series without an averaging rule, or a validation error stop the pipeline instead of passing quietly.
8. **Forecasts are features, realized values are not.** The price of day D is set around midday on D-1, so only information available then may feed the model (decision 007). One assumption is open: the official wind and solar forecasts may be published only after the auction (decision 032).

## Components built (Phases 1 to 3)

### Ingestion (`src/energy_forecast/ingestion/`)
- **Purpose:** download raw data and store it untouched.
- **Input:** source endpoints, date range, series and locations from the config.
- **Output:** `data/raw/smard/<series>/<resolution>/<week timestamp>.json` (9 series, one file per week) and `data/raw/open_meteo/<location>/<year>.json` (5 locations, one file per year).
- **SMARD:** found through an index file per series; the day-ahead price is downloaded in quarter-hour resolution, the other eight series in hourly resolution.
- **Open-Meteo:** archive API (reanalysis); temperature, wind speed at 10 m and 100 m, shortwave radiation; UTC timestamps, wind in m/s.
- **Caching:** a file counts as final only if it was written at least `settle_hours` (48) after the end of its period; otherwise it is downloaded again. This works however long the pipeline was not run (decision 011).
- **Shared helpers (`utils/`):** `get_json` (timeout, retries with growing waits), `save_json_atomic` and `save_parquet_atomic` (write to a temporary file, then rename), `needs_download` (the settle rule).
- **Run:** `uv run python -m energy_forecast.ingestion.run`

### Cleaning (`src/energy_forecast/cleaning/`)
- **Purpose:** turn thousands of raw files into one table with one row per hour.
- **Input:** `data/raw/`.
- **Output:** `data/interim/hourly.parquet`: index `hour_utc`, 29 columns (the price, 8 other SMARD series, and 20 weather columns named `<variable>_<location>`), about 61,000 rows from 2020-01-01 00:00 Berlin time to the last hour any source covers.
- **Rules:** the hourly price is the mean of four quarter-hours, and an incomplete hour stays empty (decision 013). Weather files must be in UTC. Radiation is relabelled one hour earlier to line up with SMARD's hour labels, verified against realized solar generation (correlation 0.957 at that shift, decision 020). A quarter-hourly series without `to_hourly: mean` is refused.
- **Run:** `uv run python -m energy_forecast.cleaning.run`

### Validation (`src/energy_forecast/validation/`)
- **Purpose:** decide automatically whether the table can be trusted.
- **Input:** `data/interim/hourly.parquet`.
- **Output:** `reports/validation.json` (all findings) and an exit code (0 passed, 1 failed).
- **Rules:** UTC timeline with every hour exactly once; empty stretches judged by position (middle of the table: error beyond 48 hours; start: beyond 3; end: beyond 168); values inside loose sanity ranges per column prefix; a warning for columns without a rule.
- **Not covered:** the price pattern around 2025-10-01 (the hourly table no longer shows it), and the question which forecast version some SMARD filters deliver (decision 009).
- **Run:** `uv run python -m energy_forecast.validation.run`

### Features (`src/energy_forecast/features/`)
- **Purpose:** turn the hourly table into model inputs, using only what is known at midday on the day before (for wind and solar forecasts this is an assumption, decision 032).
- **Input:** the hourly table.
- **Output:** one row per hour: calendar in Berlin time (with holidays), forecasts of load, wind and solar, residual load (load minus wind and solar) and its change against the day before, the price at the same local hour 1 and 7 days earlier, and optionally weather. Kept in memory, not saved.
- **Rule:** price lags count in local days, not in hours, so they can never reach into the target day, not even on the 25-hour day in October. Lags below one day are refused (decision 029).

### Models (`src/energy_forecast/models/`)
- **Purpose:** compare forecasting methods fairly.
- **Input:** the features and the split by time: training from 2023, validation 2025, test 2026 (unseen until the final comparison).
- **Monthly retraining:** each month is predicted by a model trained on everything from 2023 up to the end of the month before.
- **Output:** `data/processed/predictions.parquet` (one row per judged hour: period, actual price, one column per method) and `reports/model_comparison.csv` with MAE and RMSE per method, all judged on the same hours. For the main model (without weather) also `models/gradient_boosting.joblib` (one entry per month) and its inputs, `data/processed/features.parquet`.
- **Methods:** two baselines (same hour yesterday, same hour last week) and gradient boosting. The main model averages two gradient boosting models: one predicts the price, the other the change against the same hour yesterday (decision 031). Both parts, and a version with weather, are reported for comparison.
- **Logbook:** every training run adds one entry to an MLflow logbook in `mlruns/`: settings, errors of all methods, the Git commit and a fingerprint of the data (decision 030). `--note "..."` gives the run a name.
- **Run:** `uv run python -m energy_forecast.models.train`

### Evaluation (`src/energy_forecast/evaluation/`)
- **Purpose:** show in which situations the model is wrong, and which inputs drive its predictions.
- **Input:** the files saved by the training step. The model is not trained again.
- **Periods:** one set of reports for the validation year (`valid`) and one for the test year (`test`).
- **Error analysis:** `reports/error_analysis_<period>.md` (error by price band, hour, month, day type, and the worst days) and `reports/error_analysis_<period>.png`. Run: `uv run python -m energy_forecast.evaluation.run`
- **Explanations (SHAP):** `data/processed/shap_values.parquet` (the base value and one contribution per feature for every hour), `reports/explanations_<period>.md` (feature importance and the worst days) and `reports/shap_importance_<period>.png`. Run: `uv run python -m energy_forecast.evaluation.explain`
- **Limit:** SHAP explains the model, not the market (decision 028).

### Exploration (`notebooks/01_eda.py`)
A percent-format script (runs cell by cell in VS Code) with five plots and written findings: yearly price levels, negative prices, daily and seasonal patterns, links to wind, solar and load, the load forecast check, and the expensive week of December 2026. Solid findings go into `docs/`.

### Engineering layer
Tests with pytest (129 at this point), linting and formatting with Ruff, pre-commit hooks, GitHub Actions CI on every push, and a branch-per-feature workflow with pull requests. Every decision is logged in `docs/decisions.md`.

## Planned components

- **Final test (Phase 3):** one comparison on 2026, and a model card.
- **RAG explainer (Phase 4 to 5):** chunk and embed the reports, retrieve relevant passages, answer with citations, and measure answer quality on a test set of questions.
- **API and Docker (Phase 5).**

## Data facts and limitations

- SMARD's day-ahead price is quarter-hourly from 2025-10-01 only. Before that, the quarter-hour series repeats each hourly price four times (decision 005). The model works at hourly resolution, which averages away patterns inside the hour.
- Known permanent gaps in SMARD's own data: the price on 2026-11-21 and the load forecast on 2020-01-31. Some recent gaps close by themselves after a fresh download (decision 022).
- Weather comes from reanalysis: it describes the weather that occurred, not the forecast available the day before, so weather features are slightly optimistic (decision 010). A planned experiment compares it with Open-Meteo's historical forecasts.
- Filter 411 (load forecast) is unverified; it looks plausible (correlation 0.96 with realized load, mean error 3.7% of load). It is not known whether the wind and solar forecast filters deliver day-ahead or intraday versions (decision 009).
- The table has no gas, coal or CO2 prices and no data from neighbouring countries, which professional forecasts use. The model will be weaker than commercial forecasts.
- The cache decides by file modification time only: copying the data folder resets those times, and changed parameters are not noticed (decision 012).

## Data sources and attribution

| Source | Used for | License / terms |
|---|---|---|
| SMARD (Bundesnetzagentur) | Day-ahead prices, generation, load and forecasts | CC BY 4.0, attribution: "Bundesnetzagentur \| SMARD.de" |
| Open-Meteo | Historical weather (archive API) | CC BY 4.0, attribution required; free tier for non-commercial use |

## Open questions

- Which forecast version (day-ahead or intraday) do the SMARD filters 123, 125, 3791 and 411 deliver?
- How much do the results change with real weather forecasts instead of reanalysis?
- Which gaps in SMARD's data are permanent and which only late publication?
- How should the model stage treat the rows without a price, and the few gaps in the features?
- Which embedding model and vector store suit the RAG layer, and how do we measure whether its answers are correct?
