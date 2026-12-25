"""Throwaway check: does weather radiation line up with realized solar generation?"""

import pandas as pd

from energy_forecast.utils.config import PROJECT_ROOT

table = pd.read_parquet(PROJECT_ROOT / "data" / "interim" / "hourly.parquet")

radiation_columns = [name for name in table.columns if name.startswith("shortwave_radiation_")]
radiation = table[radiation_columns].mean(axis=1)  # average over all locations
solar = table["solar_realized"]

print(f"Radiation columns used: {len(radiation_columns)}")
print("shift (hours) | correlation with solar_realized")
results = {}
for shift in range(-3, 4):
    results[shift] = radiation.shift(shift).corr(solar)
    print(f"{shift:>13} | {results[shift]:.4f}")

print("Best shift:", max(results, key=results.get))
