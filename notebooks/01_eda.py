# %% [markdown]
# # 01 Exploration of the hourly table
# Questions we ask the data. After each plot, write what you see in the notes cell at the end.

# %%
import matplotlib.pyplot as plt
import pandas as pd

from energy_forecast.utils.config import PROJECT_ROOT

table = pd.read_parquet(PROJECT_ROOT / "data" / "interim" / "hourly.parquet")
berlin = table.tz_convert("Europe/Berlin")  # local time, for hour-of-day questions
berlin.index.name = "hour_berlin"
price = table["price_day_ahead"]
print(table.shape, table.index.min(), table.index.max())

# %% [markdown]
# ## 1. The price over time: the 2022 crisis and negative prices

# %%
daily = price.resample("1D").mean()
fig, ax = plt.subplots(figsize=(12, 4))
daily.plot(ax=ax, linewidth=0.8)
ax.axhline(0, color="grey", linewidth=0.5)
ax.set_title("Day-ahead price, daily mean (EUR/MWh)")
plt.show()

by_year = price.groupby(price.index.year).agg(["mean", "min", "max"]).round(1)
negative_hours = (price < 0).groupby(price.index.year).sum()
print(by_year.assign(negative_hours=negative_hours))
print(price.nsmallest(3))

# %% [markdown]
# ## 2. Daily and seasonal pattern (2023 onwards, so the 2022 crisis does not dominate)

# %%
recent = berlin["price_day_ahead"]["2023-01-01":]
by_hour = recent.groupby(recent.index.hour).mean()
by_month = recent.groupby(recent.index.month).mean()

fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
by_hour.plot(ax=axes[0], marker="o")
axes[0].set_title("Mean price by hour of day (Berlin time)")
by_month.plot(ax=axes[1], marker="o")
axes[1].set_title("Mean price by month")
plt.show()

# %% [markdown]
# ## 3. What do wind, solar and load do to the price? (2023 onwards, forecasts only)

# %%
data = table.loc["2023-01-01":].copy()
data["wind_forecast"] = data["wind_onshore_forecast"] + data["wind_offshore_forecast"]
columns = ["price_day_ahead", "wind_forecast", "solar_forecast", "load_forecast"]
sample = data.dropna(subset=columns).sample(5000, random_state=0)

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, name in zip(axes, ["wind_forecast", "solar_forecast", "load_forecast"], strict=True):
    ax.scatter(sample[name], sample["price_day_ahead"], s=3, alpha=0.3)
    ax.set_xlabel(name)
    ax.set_ylabel("price (EUR/MWh)")
plt.tight_layout()
plt.show()
print(data[columns].corr().round(2))

# %% [markdown]
# ## 4. Does the load forecast (filter 411, unverified) agree with realized load?

# %%
pair = table[["load_forecast", "load_realized"]].dropna()
error = pair["load_forecast"] - pair["load_realized"]
print("correlation:", round(pair.corr().iloc[0, 1], 4))
print("mean error:", round(error.mean()), "| mean absolute error:", round(error.abs().mean()))
print("mean realized load:", round(pair["load_realized"].mean()))
print(
    "absolute error in % of load:",
    round(100 * error.abs().mean() / pair["load_realized"].mean(), 1),
)

pair.loc["2026-11-02":"2026-11-08"].plot(figsize=(12, 3.5), title="Load forecast vs realized")
plt.show()

# %% [markdown]
# ## 5. The most expensive hours: what was going on?

# %%
print(price.nlargest(5))

spike = berlin.loc["2026-11-30":"2026-12-05"]
wind_spike = spike["wind_onshore_forecast"] + spike["wind_offshore_forecast"]
wind_all = table["wind_onshore_forecast"] + table["wind_offshore_forecast"]
print("mean wind forecast 30 Nov to 5 Dec 2026:", round(wind_spike.mean()))
print("mean wind forecast since 2023:", round(wind_all.loc["2023-01-01":].mean()))

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
spike["price_day_ahead"].plot(ax=axes[0], title="Price (EUR/MWh)")
wind_spike.plot(ax=axes[1], title="Wind forecast (onshore + offshore)")
spike["load_forecast"].plot(ax=axes[2], title="Load forecast")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Notes
# Observations come from the printed numbers and the plots (plot values are read off
# the charts and rounded). Explanations are marked as hypotheses.
#
# **1. Price over time**
# - Mean price per year (EUR/MWh): 2020: 30.5, 2021: 96.8, 2022: 235.4, 2023: 95.2,
#   2024: 78.5, 2025: 89.3, 2026: 131.4 (+47% compared with 2025).
# - The highest single hours are not from 2022 (max 871) but from 3 Dec 2026 (936.9)
#   and 12 Dec 2024 (936.3): late-afternoon peaks in December.
# - Negative hours per year: 70 (2022), 300 (2023), 457 (2024), 576 (2025, 6.6% of all
#   hours), 474 (2026, nearly complete year). The lowest prices (-500 on 2023-07-02,
#   -499 on 2026-05-01) are at midday on a Sunday and on a public holiday.
#   Hypothesis, not tested: strong solar output combined with low demand.
# - Why prices rose in 2022 and again in 2026 cannot be seen in this table: it has no
#   gas, coal or CO2 data. Possible causes (gas supply in 2022, geopolitical events in
#   2026) are hypotheses to test later with fuel price data.
#
# **2. Daily and seasonal pattern (2023 onwards, Berlin time)**
# - Two peaks per day: a morning peak around 07:00 (about 121) and an evening peak
#   around 19:00 (about 145). The low is around 13:00 (about 58), 2.5 times below the
#   evening peak. Nights are in between (about 85 to 96).
# - By month: lowest in April and May (about 80), highest in November (about 135),
#   then December (about 117). January and February are about 103 to 105.
#   Each month is averaged over only 3 to 4 years, and November includes the high
#   prices of November 2026, so the exact values are uncertain.
# - Hypothesis, not tested: the midday dip comes from solar output (price correlates
#   -0.41 with solar), the peaks from demand in the morning and evening with little solar.
#
# **3. Wind, solar and load versus price (2023 onwards, forecast values)**
# - Correlation with the price: wind -0.30, solar -0.41, load +0.25.
# - Price tends to be lower with high wind or solar and higher with high load.
#   Solar is the strongest of the three, but each explains only a part of the price.
# - Wind and solar are correlated with each other too (-0.24): their effects overlap.
# - Hypothesis, not tested: wind and solar have almost no fuel cost and push expensive
#   plants out of the market. Correlation is not causation.
#
# **4. Load forecast (filter 411) versus realized load**
# - Correlation 0.963; mean absolute error 2,035, which is 3.7% of the mean realized
#   load (54,320). Mean error -275: the forecast is on average 0.5% below realized load.
# - Consistent with a load forecast, but not confirmed. Decision 009 stays open (this
#   includes which forecast version the filter delivers).
#
# **5. The most expensive hours (week of 30 Nov to 5 Dec 2026)**
# - Four of the five highest hours are on 3 Dec 2026 (14:00 to 17:00 UTC, peak 936.9
#   at 15:00 UTC); the fifth is 12 Dec 2024, 16:00 UTC.
# - The wind forecast fell from about 28,000 (2 Dec) to under 5,000 within about a day,
#   and the price jumped from about 250 to over 800 at the same time. The load forecast
#   was normal (peak about 71,000 on 3 Dec), so demand does not explain the spike.
# - On Saturday 5 Dec the wind stayed very low (about 2,500) but the price fell back to
#   about 250 to 340, with a lower load (peak about 61,000). So low wind alone does not
#   set the price; demand matters too.
# - Even with the strongest wind (1 to 2 Dec) the price stayed above about 170: the
#   level of that week was already high compared with the long-run mean (about 107).
#   The reason cannot be seen in this table (hypothesis: fuel prices).
# - One episode proves nothing; it motivates the residual-load feature below.
#
# **Ideas for Phase 2**
# - Residual load (load forecast minus wind and solar forecast) as a feature: it should
#   explain the price better than any of the three alone. To be tested, for example on
#   the week above.
# - Calendar features: hour, weekday, month, public holiday.
# - Lagged prices (same hour yesterday and a week ago).
# - Prices can be zero or negative, so percentage errors (MAPE) are undefined: judge
#   models with MAE and RMSE.
# %%
