# Architecture

> Status: first draft (Phase 0). This document grows with the project. Sections marked *planned* are not built yet.

## Goal

Forecast German day-ahead electricity prices (EUR/MWh) with a reproducible ML pipeline, and add a RAG-based explainer that answers plain-language questions about the data, the model's performance and its predictions. The explainer answers from artifacts the pipeline itself produces, so the ML half and the AI half form one system.

## Data flow

```
configs/config.yaml  (controls every stage)
        |
SMARD ----------+
                +--> ingestion --> data/raw --> cleaning --> data/interim --> validation
Open-Meteo -----+                                                               |
                                                                                v
                              features --> data/processed --> training --> models/
                                                                  |             |
                                                    MLflow (tracks every run)   |
                                                                  v             v
                                           evaluation + SHAP --> reports/ (metrics, model card, EDA findings)
                                                                  |
                                                                  v
                          RAG: chunk --> embed --> vector store --> retrieve --> LLM answer
                                                                  ^                  |
                                             user question -------+      cites the reports it used
```

## Design principles

1. **Config drives code.** Dates, paths, locations and model parameters live in `configs/config.yaml`, not in the code.
2. **Every stage reads one folder and writes another.** Each stage can be run, tested and debugged on its own.
3. **Raw data is immutable.** Nothing edits `data/raw/`. Every later step can be rebuilt from it.
4. **Data and models are not versioned in Git.** The repo holds code and configs, and the pipeline regenerates the rest.
5. **Reports are the bridge to RAG.** The pipeline writes artifacts to `reports/`, and the RAG layer answers from them.

## Components

### Ingestion (*Phase 1*)
- **Purpose:** download raw data from the sources and store it untouched.
- **Input:** source endpoints and the date range from the config.
- **Output:** raw files in `data/raw/`.
- **Parameters:** start and end date, series to fetch, weather locations.
- **Notes:** skips files already downloaded and retries on failure, so re-runs are fast and safe.

### Cleaning (*Phase 1*)
- **Purpose:** put all sources on one consistent hourly timeline.
- **Input:** `data/raw/`.
- **Output:** one merged table in `data/interim/`.
- **Parameters:** time zone, target resolution.
- **Notes:** handles time zones, daylight saving days (23 and 25 hours), mixed resolutions and missing values.

### Validation (*Phase 1*)
- **Purpose:** fail loudly if the data breaks the rules, instead of training on bad data.
- **Input:** `data/interim/`.
- **Output:** a pass/fail result and a validation report.
- **Notes:** schema checks such as expected columns, types, no duplicate timestamps, plausible value ranges and tolerated gaps.

### Features (*Phase 2*)
- **Purpose:** turn the clean table into model inputs.
- **Input:** validated data.
- **Output:** model-ready data in `data/processed/`.
- **Notes:** calendar features, lagged values, weather features and generation and load. Features must only use information available at the time of the forecast, to avoid leakage.

### Training and tracking (*Phase 2-3*)
- **Purpose:** train a baseline and better models, and record every experiment.
- **Input:** `data/processed/`.
- **Output:** saved models in `models/` and run records in MLflow.
- **Notes:** the split is chronological, never random, because this is a time series.

### Evaluation and reports (*Phase 3*)
- **Purpose:** measure how good the model is, where it fails and why.
- **Input:** model and test data.
- **Output:** metrics, plots, SHAP feature importance, error analysis and a model card in `reports/`.

### RAG explainer (*Phase 4-5*)
- **Purpose:** answer questions such as "Which features drive the predictions?" or "Where does the model perform worst?".
- **Input:** documents in `reports/` and a user question.
- **Output:** an answer with citations to the report passages used.
- **Notes:** chunking, embeddings and a vector store index the reports. Retrieval selects relevant chunks and an LLM writes the answer from them only.

### Engineering layer (*all phases*)
- Tests with pytest, linting and formatting with Ruff, pre-commit hooks and GitHub Actions CI.
- Branch-per-feature workflow with pull requests.
- Docker for reproducible runs (*Phase 5*).

## Data sources and attribution

| Source | Used for | License / terms |
|---|---|---|
| SMARD (Bundesnetzagentur) | Day-ahead prices, generation, load | CC BY 4.0, attribution: "Bundesnetzagentur \| SMARD.de" |
| Open-Meteo | Historical weather | CC BY 4.0, attribution required, free tier for non-commercial use |

SMARD data is published as static JSON files, found through an index file per series, and needs no API key. Open-Meteo's archive API needs no key either. Terms and endpoints should be re-checked before relying on them.

## Open questions

- When exactly did German day-ahead prices change from hourly to quarter-hourly in the data, and how should the pipeline handle the switch?
- Which SMARD series (filter IDs) do we need beyond the price, and do they use the same regions?
- Which weather locations represent wind and solar conditions in Germany best?
- Which embedding model and vector store suit the RAG layer?
- How do we measure whether the RAG answers are correct?
