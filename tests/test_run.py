from zoneinfo import ZoneInfo

from energy_forecast.ingestion.run import to_ms

BERLIN = ZoneInfo("Europe/Berlin")


def test_winter_date_is_one_hour_before_utc_midnight():
    # 2020-01-01 00:00 in Berlin (UTC+1) is 2019-12-31 23:00 UTC.
    assert to_ms("2020-01-01", BERLIN) == 1577833200000


def test_summer_date_is_two_hours_before_utc_midnight():
    # 2020-07-01 00:00 in Berlin (UTC+2) is 2020-06-30 22:00 UTC.
    assert to_ms("2020-07-01", BERLIN) == 1593554400000
