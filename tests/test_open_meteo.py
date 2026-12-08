from datetime import date

from energy_forecast.ingestion.open_meteo import (
    build_url,
    ingest_location,
    weather_path,
    year_end_ms,
    year_ranges,
)


def test_year_ranges_splits_into_calendar_years():
    result = year_ranges(date(2020, 3, 15), date(2022, 6, 1))
    assert result == [
        (2020, date(2020, 1, 1), date(2020, 12, 31)),
        (2021, date(2021, 1, 1), date(2021, 12, 31)),
        (2022, date(2022, 1, 1), date(2022, 6, 1)),
    ]


def test_year_ranges_single_year():
    result = year_ranges(date(2024, 1, 1), date(2024, 2, 1))
    assert result == [(2024, date(2024, 1, 1), date(2024, 2, 1))]


def test_year_end_ms_is_the_start_of_the_next_year_in_utc():
    assert year_end_ms(2020) == 1609459200000


def test_weather_path_is_one_file_per_location_and_year(tmp_path):
    path = weather_path(tmp_path, "berlin", 2023)
    assert path == tmp_path / "open_meteo" / "berlin" / "2023.json"


def test_build_url_contains_all_parameters():
    url = build_url(
        base_url="http://example.test/archive",
        latitude=52.52,
        longitude=13.4,
        start=date(2023, 1, 1),
        end=date(2023, 12, 31),
        variables=["temperature_2m", "wind_speed_10m"],
        wind_speed_unit="ms",
        timezone="UTC",
    )
    assert url.startswith("http://example.test/archive?")
    for part in [
        "latitude=52.52",
        "longitude=13.4",
        "start_date=2023-01-01",
        "end_date=2023-12-31",
        "hourly=temperature_2m,wind_speed_10m",
        "wind_speed_unit=ms",
        "timezone=UTC",
    ]:
        assert part in url


def run(tmp_path, start, end, urls):
    def fake_fetch(url, timeout, max_retries):
        urls.append(url)
        return {"hourly": {"time": []}}

    return ingest_location(
        base_url="http://example.test/archive",
        location="berlin",
        latitude=52.52,
        longitude=13.4,
        variables=["temperature_2m"],
        wind_speed_unit="ms",
        timezone="UTC",
        raw_dir=tmp_path,
        start=start,
        end=end,
        settle_hours=48,
        timeout=1,
        max_retries=1,
        fetch=fake_fetch,
    )


def test_first_run_downloads_one_file_per_year(tmp_path):
    urls = []
    result = run(tmp_path, date(2020, 1, 1), date(2022, 6, 1), urls)
    assert result == {"years": 3, "downloaded": 3, "skipped": 0}
    assert len(urls) == 3
    for year in (2020, 2021, 2022):
        assert weather_path(tmp_path, "berlin", year).exists()


def test_finished_years_are_not_downloaded_again(tmp_path):
    run(tmp_path, date(2020, 1, 1), date(2022, 6, 1), [])
    urls = []
    result = run(tmp_path, date(2020, 1, 1), date(2022, 6, 1), urls)
    assert result == {"years": 3, "downloaded": 0, "skipped": 3}
    assert urls == []


def test_running_year_is_downloaded_on_every_run(tmp_path):
    # A year far in the future is never finished, so its file is always refreshed.
    run(tmp_path, date(2999, 1, 1), date(2999, 3, 1), [])
    result = run(tmp_path, date(2999, 1, 1), date(2999, 3, 1), [])
    assert result == {"years": 1, "downloaded": 1, "skipped": 0}
