# Model card: day-ahead electricity price, Germany

Last update: 2026-12-27

## What it does
Predicts the 24 hourly day-ahead prices (EUR/MWh) of the German-Luxembourg market for the next day. It averages two gradient boosting models: one predicts the price, the other the change against the same hour yesterday. Both are retrained every month on data since 2023.

## Inputs
Calendar in Berlin time, the official forecasts of load, wind and solar, the residual load derived from them and its change against the day before, and the price at the same hour one and seven days earlier.

## Results
Mean absolute error (MAE) in EUR/MWh:

| Period | Model | Same hour yesterday | Improvement | Mean price |
|---|---|---|---|---|
| Validation, 2025 (settings chosen here) | 11.40 | 25.97 | 56 % | 89 |
| **Test, 1 January to 25 December 2026 (used once)** | **20.90** | **35.51** | **41 %** | 131 |

The test result is the one to quote. Its rules were fixed before it was run (decision 033).

## Where it fails
- **Rising price levels.** In 2026 it predicted 13 EUR/MWh too low on average, and up to 28 too low in October. In August the improvement over the baseline was only 19 %.
- **Price spikes.** In hours at 250 EUR/MWh and more it was 56 too low on average in 2026. On the worst day, 2026-12-03, it predicted 336 on average; the price was 558.
- **Causes it cannot see.** Gas, coal and CO2 prices, power plant outages and neighbouring countries are not among the inputs.

## Assumption
The official wind and solar forecasts may be published only after the auction. The results assume that a forecast of similar quality is available in the morning (decision 032).

## Use
A portfolio and learning project. Not suited for trading or for decisions with financial consequences.
