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

## 005: Resolution switch on 2025-10-01
Probe of SMARD quarter-hour data: until 2025-09-30 each hourly day-ahead price is repeated four times. From 2025-10-01 00:00 (Europe/Berlin) the four values per hour differ, i.e. real 15-minute prices. The pipeline stores this switch date in the config, and validation checks that the pattern matches it.

## 006: Never rely on row counts
A week containing the autumn DST change (2025-10-26) has 676 quarter-hour points instead of 672, because that day has 25 hours. The pipeline works from timestamps (UTC), never from fixed row counts.

## 007: Forecasts are features, realized values are not
The day-ahead price for day D is set around midday on D-1. Forecasts of load, wind and solar for day D are known by then and may be used as features. Realized values for day D are not, and would leak the future. Realized values of earlier days are allowed (lags) and are used for analysis.

## 008: Units and resolution of the supporting series
In SMARD's quarter-hour series, load and generation values are about a quarter of the hourly ones (inferred from magnitudes: energy per interval). Resampling to hourly is therefore a sum for these and a mean for prices. To avoid conversion work, supporting series are downloaded in hourly resolution; only the price keeps quarter-hour. To be confirmed on real files in the cleaning step.

## 009: Open questions on the forecast series
Filter 411 (load forecast) is unverified; compare with realized load in EDA. SMARD offers day-ahead and intraday forecasts: find out which version filters 123, 125, 3791 and 411 deliver, since an intraday forecast is issued after the price is set.

## 010: Weather from the reanalysis archive first
Baseline weather comes from Open-Meteo's archive API (reanalysis), which covers 2020 onwards. Known limitation: it describes the weather that actually occurred, not the forecast available at prediction time, so results are slightly optimistic. Planned experiment: repeat with the Historical Forecast API (available from 2021 or 2022) and measure the difference. Probe on 2026-12-07: temperature_2m, wind_speed_10m, wind_speed_100m and shortwave_radiation are all available in UTC and m/s, complete up to the previous day. The documentation mentions a lag of about five days for the main dataset, so the newest days may come from a different source; check for a jump at that boundary in EDA.

## 011: A cached file is final only if written after its period ended
The first rule (always re-download the newest two chunks) failed silently if the pipeline was not run for several weeks: a chunk downloaded mid-week stayed partial forever. New rule: a file counts as final only if its modification time is at least `settle_hours` (48) after the end of its week; otherwise it is downloaded again. Limitation: relies on file modification times, so copying the data folder resets them. To be applied to the weather module as well..

## 012: The file cache does not notice changed parameters
Cached files are judged only by their modification time. If variables, coordinates or `end_date` (inside a finished year) change in the config, existing files are not refreshed. After such a change, delete `data/raw/open_meteo` (or `data/raw/smard`) and run again. Possible improvement: store the request parameters next to the data and compare them.

## 013: Hourly price is the mean of four quarter-hours, incomplete hours stay empty
The price is read at quarter-hour resolution and averaged to hours. Before 2025-10-01 the four values are identical, so the mean returns the original hourly price; afterwards it is a real average. An hour with fewer than four values becomes NaN instead of an average of fewer values. Gaps are not filled during cleaning; validation reports them.

## 014: Weather files must be in UTC, and the reader checks it
A weather response in another time zone would shift the data by one or two hours without any error. The reader refuses any file whose time zone is not UTC/GMT. Open: radiation is the mean of the preceding hour; its alignment with SMARD's hourly stamps is checked against realized solar generation when the table is joined.

## 015: Gaps found in the price series
On 2026-12-10 the hourly price had two blocks of empty hours: the whole of 2026-11-21 (Berlin time, 24 hours) inside the history, and the days not yet published or downloaded at the end. The first is a null in SMARD's own files, cause unknown. Cleaning leaves gaps empty; validation reports them and the model stage drops rows without a target. Open: is 2026-11-21 empty in the other series as well, and does a re-download fill it?

## 016: The hourly table has a complete UTC timeline
`data/interim/hourly.parquet` has one row for every UTC hour from the start date (midnight Berlin time, converted to UTC) to the last hour any source has data. Hours without data stay empty; nothing is filled in. Inputs must be in UTC, on whole hours, with unique column names, otherwise the build stops. A quarter-hourly series needs `to_hourly: mean` in the config.

## 017: Extensions planned after the core works
Not part of Phases 1 to 3: prices of neighbouring zones (SMARD offers them; verify the filter IDs first), judging forecasts by simulated battery earnings as well as by error, and probabilistic forecasts (ranges). Open: which of them are worth the time once the baseline model exists.

## 018: Inventory of gaps in the hourly table (2026-12-13)
The table has 60,936 rows (every UTC hour from 2020-01-01 00:00 Berlin to 2026-12-13 23:00 Berlin) and 29 columns. Gaps, each a block of 24 consecutive hours, i.e. one whole Berlin calendar day: price_day_ahead on 2026-11-21; load_forecast on 2020-01-31; solar_forecast and wind_onshore_forecast on 2026-12-11. wind_offshore_forecast has none. The four realized series are empty for the last 10 hours (not yet published). All 20 weather columns are empty for 24 hours, apparently 1 at the start and 23 at the end (the archive stops the day before). This answers the open question in 015: the missing price day is not missing in the other series. Validation rule: report every gap, tolerate gaps at the ends of the table, fail on a gap in the middle longer than a configurable limit; the model stage drops rows without a price.

## 019: The missing price day 2026-11-21 is confirmed in SMARD's own data
Test on 2026-12-13: the price file of that week was deleted and downloaded again; after rebuilding the table the price still had 24 empty hours. The gap is not caused by our cache.

## 020: Radiation is relabelled one hour earlier
Test on 2026-12-25: correlation between the mean radiation of the five locations and realized solar generation, by shift in hours: -3: 0.8136, -2: 0.9204, -1: 0.9574, 0: 0.9174, 1: 0.8083, 2: 0.6485, 3: 0.4605. The best fit is -1: SMARD stamps the start of an hour, while Open-Meteo stamps radiation with the end of the hour it averages. The cleaning step moves each radiation value to the earlier stamp (`label_shift_hours` in the config). Effect: the last hour of each radiation column is empty. Open: temperature and wind are assumed to be instantaneous values and are not shifted; verify.

## 021: Validation rules and what they do not cover
`validate` checks the hourly table for: a UTC timeline with every hour once; empty stretches, judged by position (middle: error beyond 48 hours; start: beyond 3; end: beyond 168); and value ranges by column prefix. Ranges are deliberately loose sanity bounds, not market rules; the load bound (25,000 and up) is set so that a series at a quarter of its size, the unit trap of decision 008, fails. The report goes to reports/validation.json and the process exits with code 1 on any error. Not covered: the price pattern around 2025-10-01 (the hourly table no longer shows it) and the question which forecast version filters 123, 125, 3791 and 411 deliver (decision 009).

## 022: Some gaps close by themselves, and the settle rule is what lets them
On 2026-12-13 solar_forecast and wind_onshore_forecast had a 24-hour hole on 2026-12-11 (decision 018). In the validation run of 2026-12-25 it is gone, after the weeks that had not settled at their first download were fetched again. So a gap in recent data may only be late publication; the gaps that remain after the settle period (price on 2026-11-21, load_forecast on 2020-01-31) are the ones to treat as permanent. Also seen on 2026-12-25: realized solar is about 12 hours behind the other realized series, and the load forecast reaches one day further ahead than the wind and solar forecasts (relevant to the open question in decision 009). The validation report passed with 0 errors; all findings are 'info'.

## 023: Exploration notebook as a percent-format script
notebooks/01_eda.py uses `# %%` cell markers instead of an .ipynb file, so that Git shows readable changes and pull requests can be reviewed. VS Code runs it cell by cell; it can be converted to .ipynb later if needed. Findings are written into the notes cell at the end and, when they are solid, into docs/.

## 024: The forecasting task and the split
The model predicts the hourly prices of a day at midday on the day before. Allowed inputs: calendar features in Berlin time, forecasts for the target hour (load, wind, solar, residual load), and prices at least 24 hours earlier (same hour yesterday, same hour last week). The feature builder refuses lags shorter than 24 hours; realized values and the target itself are never features. Split by time: training until 2024-12-31, validation 2025, test 2026 (Berlin midnights); the test period stays unseen until the final comparison (report_test: false). Every method is judged on the same hours (price and all lags present). Metrics: MAE and RMSE, not MAPE, because prices can be zero or negative. Caveats: the forecasts of the target day may be intraday versions (decision 009); lags work by UTC time, so on the two daylight saving days 'same hour yesterday' is off by one local hour.

## 025: One config file per stage
Settings of the modelling stage live in configs/modeling.yaml, so that config.yaml does not keep growing and a mistake in one file cannot break the other stages. Paths and the time zone still come from config.yaml.

## 026: First model: gradient boosting, trained on 2023-2024
The first model is scikit-learn's HistGradientBoostingRegressor: it handles tables with mixed features and empty values, trains in seconds and needs no extra system library. Compared on the validation year 2025 (MAE in EUR/MWh, without weather): squared error 17.27 when trained from 2020 and 14.37 from 2023; absolute error 15.79 from 2020 and 13.57 from 2023. Chosen: absolute error, training from 2023. A likely reason is that the price level of the crisis years 2021-2022 does not fit later years; this has not been tested separately. The baseline (same hour yesterday) is at 25.97. Adding the weather columns gives 13.24, a small gain that is optimistic because it uses the weather that occurred, not a weather forecast; the version without weather is therefore the main model. Because these choices were made on 2025, the 2025 error is slightly optimistic too; the honest number comes from the test year 2026.

## 027: Error analysis works on saved predictions, and what it found
Training writes its predictions to data/processed/predictions.parquet and the evaluation stage only reads that file, so an analysis can be repeated or extended without training again. Findings on the validation year 2025 (model without weather): the model beats the baseline in every price band, hour and month. Its weak point is price spikes: hours at 250 EUR/MWh and more are 0.9 % of the hours but 8.4 % of the total error, and there the model predicts 123 too low on average. The hardest hour is 19:00 (MAE 19.0), the easiest hours are at night (about 10). The bias changes sign over the year (about +8 in March and April, between -8 and -10 in June, September and October). Bias inside price bands must be read with care, because the bands are formed by the actual price: every imperfect forecast is too low in the highest band.

## 028: SHAP explains the model, not the market
Training saves the main model (without weather) and its features; the explanation step splits every prediction into a base value plus one contribution per feature. A test checks that they add up exactly to the prediction. Findings on 2025: residual load dominates (mean contribution 27.1 EUR/MWh), then the price 24 hours earlier (8.6) and 168 hours earlier (5.9); is_weekend adds nothing beyond weekday. Load, wind and solar look small only because residual load already contains them. On the worst day, 2025-01-15 (predicted 135, actual 222), residual load pushed the prediction up by 44. In the training years, hours with a similar residual load (50 to 55 GW) had a median price of 149, so the inputs alone did not point to 222. A cause outside the inputs (for example power plant outages, neighbouring countries, gas prices) is plausible but not verified. The model file is a joblib file: only load files created by this project, and train again after a scikit-learn update.

## 029: Model improvements that were kept, and one that was not
Each idea was tested separately on 2025 and checked on 2024 (there with training data from 2023 on), so that a lucky result in one year is noticed. MAE in EUR/MWh, each row compared with the one above unless stated:

| Step | 2025 | 2024 |
|---|---|---|
| Model of decision 026 | 13.57 | 23.47 |
| Lags by local day instead of 24 and 168 hours | 13.38 | 23.41 |
| + change of the residual load against the day before | 12.22 | 20.62 |
| + retraining every month | 11.81 | 16.43 |

Kept: all three. The local lags also close a small leak: on the 25-hour day in October, '24 hours earlier' was an hour of the target day itself. They replace the lag rule of decision 024. The other two gains hold in both years when whole weeks are resampled (95 % intervals above zero). Retraining keeps all data since 2023; using only the last 12 months was clearly worse (17.75 in 2025, without the new feature).

Not kept: yesterday's mean, lowest and highest price. On top of the final model they gave 11.76 in 2025 (no reliable difference) and 15.66 in 2024 (better). A feature that helps in only one of two years was left out to keep the model simple; it can be tested again later.

What did not improve: hours at 250 EUR/MWh and more are still predicted about 112 too low on average. Weather no longer helps noticeably (11.75 against 11.81). More than ten variants were compared on 2025, so 11.81 is slightly optimistic; the test year 2026 was not used. The numbers in decisions 026 to 028 describe the earlier model.

## 030: Every training run is logged with MLflow
A result can only be repeated if settings, code and data are known, so each training run logs all three: the modelling settings, the Git commit (marked if there were uncommitted changes) and a fingerprint of the hourly table. The logbook is a local SQLite file in mlruns/, not versioned, because it is one person's working record and needs no server. The 22 MB model file is not copied into every run: it can be rebuilt from the logged information. Experiments before this decision are only documented in decisions 026 and 029. MLflow sends usage statistics by default; the training step switches that off, and for the web page the environment variable MLFLOW_DISABLE_TELEMETRY=true does the same.

## 031: The main model averages two models
One gradient boosting model predicts the price, a second one the change against the same hour yesterday; the prediction is their average. Trees cannot predict beyond the prices they have seen, but the change model starts from yesterday's price and so follows a new price level. MAE in EUR/MWh, 2025 and 2024: price model 11.81 and 16.50, change model 11.60 and 14.63, average 11.40 and 15.03. The change model alone was better in 2024 but not reliably better in 2025; the average was reliably better than the price model in both years (whole weeks resampled, 95 % intervals above zero). The explanations are averaged in the same way and still add up exactly to the prediction. (16.50 differs slightly from the 16.43 in decision 029: the feature columns are in a different order, which changes ties in the trees.)

Also tested and left out: the shape of the residual load over the day (11.93 in 2025), more weight for recent data (11.94 and 12.51), and a linear model on the whole day. The linear model brought the average to 10.96 in 2025, but it failed on extreme days: on 2024-12-13 it was off by 635 EUR/MWh on average.

Price spikes remain the weak point (250 EUR/MWh and more: 106 too low on average). More than 20 variants have now been compared on 2025. Tuning stops here; the next number is the final test on 2026.

## 032: Correction of decision 007: wind and solar forecasts may come too late
Decision 007 says that the forecasts of load, wind and solar for day D are known at midday on D-1. This was never verified, and for wind and solar it is doubtful: a study of the same market (arXiv 2612.07658) leaves the official forecasts out because their timestamps reach until 18:00 on D-1, after the auction. When SMARD itself publishes them has not been checked.

The forecasts stay in the model, for two reasons: much of the published research uses them in the same way, and companies on this market can buy wind and solar forecasts in the morning. But the results rest on an assumption: that a forecast of similar quality is available before the auction. This is stated in the README. The study without official forecasts reports an MAE of 16.75 for its best model on 2025, against 11.40 here; part of that difference probably comes from this assumption, so the two numbers must not be compared as if they were equal. A stricter version could use Open-Meteo's archived weather forecasts instead.

## 033: Rules of the final test, written before the result is known
The model was never run on 2026 before this decision. The rules are fixed first, so that they cannot be adjusted to the result.

- **Model:** the average of two models (decision 031) with the settings in configs/modeling.yaml at this commit.
- **Main number:** MAE over all judged hours, compared with 'same hour yesterday'. RMSE and the other methods are reported as well.
- **Period:** 2026-01-01 to 2026-12-25, the last day with prices in the table. Hours without a price or without one of the two price lags are left out for all methods; that concerns 2026-11-21, which is empty at SMARD, and the days 2026-11-22 and 2026-11-28, whose lags point to it.
- **Retraining:** every month, on data from before that month, exactly as in the validation year. Data of 2026 is therefore used for training, but only after it has been predicted.
- **Afterwards:** the result is reported as it is. The model is not changed because of it. If the model is developed further later, 2026 counts as a validation year and a new unseen period is needed.

Expectation: a higher error than on 2025 (11.40), because the price level was higher in 2026 and the exploration showed extreme prices in December.

## 034: Result of the final test
Run once on 2026-12-27, with the code of commit df22e7a and the rules of decision 033. MAE on 2026: 20.90 EUR/MWh, against 35.51 for the same hour yesterday, so the error is 41 % lower (whole weeks resampled: between 11 and 18 EUR/MWh better). RMSE 35.51 against 58.48. On 2025 the improvement was 56 %.

**What went wrong:** the monthly mean price rose from 110 in January to 242 in November, and the model followed too slowly. It was 13.3 too low on average (2025: 1.3) and up to 28 too low in October. The spike of 2026-12-03 is not the main reason: without that day the MAE would still be 20.33.

**Likely cause:** an input that is missing. A model calculation by Fraunhofer ISE for the autumn of 2026 (reported at cleanthinking.de/gaspreis-treibt-strompreis) attributes about 72 of the 91 EUR/MWh increase over the previous year to the gas price. Our model only notices gas indirectly, through yesterday's and last week's electricity price. It may also have hurt that training starts in 2023 and so leaves out the expensive gas of 2022 (decision 026); this has not been tested.

**What was right:** the change model (20.40) coped much better with the new price level than the price model (23.17), which was the reason to combine them (decision 031). The change model alone was slightly better than the average. The main model is not switched because of that: choosing by the test result would make the test worthless.

**For a later version:** add the gas price, and probably the CO2 price, as known on the morning of the forecast. 2026 then counts as a validation year. The new unseen period starts on 2027-01-01.
