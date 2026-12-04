# Design decisions

Log of decisions and reasons. One entry per decision, newest at the bottom.

## 001: Local development in VS Code, not Colab
Pipeline project needs a package, tests, CI and Docker. Notebooks are for EDA only.

## 002: Target is day-ahead price (Germany)
Harder than load, but gives a richer error analysis and explainability story.

## 003: Data sources: SMARD + Open-Meteo
No API keys needed, so the repo is reproducible by anyone. Verify access and terms in Phase 1.
