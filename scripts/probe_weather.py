"""Throwaway probe of the Open-Meteo archive API."""

from datetime import date, timedelta

import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
LOCATIONS = {"frankfurt": (50.11, 8.68), "north_sea": (54.5, 7.0)}
VARIABLES = ["temperature_2m", "wind_speed_10m", "wind_speed_100m", "shortwave_radiation"]


def probe(name: str, lat: float, lon: float, variable: str) -> None:
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=14)
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": variable,
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    prefix = f"{name:<10} {variable:<20}"
    try:
        response = requests.get(URL, params=params, timeout=30)
        if response.status_code != 200:
            print(prefix, "HTTP", response.status_code, response.text[:150])
            return
        data = response.json()
    except (requests.RequestException, ValueError) as error:
        print(prefix, "FAILED:", error)
        return

    times = data["hourly"]["time"]
    values = data["hourly"][variable]
    present = [(t, v) for t, v in zip(times, values, strict=True) if v is not None]
    if not present:
        print(prefix, "no values returned")
        return
    print(
        prefix,
        f"unit {data['hourly_units'][variable]} | tz {data['timezone']} | "
        f"first {present[0][0]} | last value {present[-1][0]} | "
        f"last slot {times[-1]} | {len(present)}/{len(values)} values",
    )


def main() -> None:
    for name, (lat, lon) in LOCATIONS.items():
        for variable in VARIABLES:
            probe(name, lat, lon, variable)


if __name__ == "__main__":
    main()
