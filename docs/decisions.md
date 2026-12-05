# Design decisions

Log of decisions and reasons. One entry per decision, newest at the bottom.

## 001: Local development in VS Code, not Colab
Pipeline project needs a package, tests, CI and Docker. Notebooks are for EDA only.

## 002: Target is day-ahead price (Germany)
Harder than load, but gives a richer error analysis and explainability story.

## 003: Data sources: SMARD + Open-Meteo
No API keys needed, so the repo is reproducible by anyone. Verify access and terms in Phase 1.

## 004: Model at hourly resolution
SMARD's quarter-hour price series is back-filled with hourly values (each hour repeated four times) before the switch to 15-minute day-ahead prices. The model uses hourly prices: exact before the switch, the mean of four quarter-hours after. Raw 15-minute data is kept in data/raw/.

## 005: Data checks before building
Observed with a probe on 2026-12: chunks from 2018 to 2025-08 have four identical values per hour; chunks from 2026-01 have four different values. Exact switch date to be determined and recorded. Validation must detect this pattern.
