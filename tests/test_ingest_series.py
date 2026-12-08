import os

from energy_forecast.ingestion.smard import chunk_path, ingest_series

WEEK = 7 * 24 * 3600 * 1000
HOUR = 3600


def fake_fetch(url, timeout, max_retries):
    if url.endswith("index_quarterhour.json"):
        return {"timestamps": [0, WEEK, 2 * WEEK, 3 * WEEK]}
    return {"series": [[0, 1.0]]}


def run(tmp_path):
    return ingest_series(
        base_url="http://example.test",
        series_name="price",
        filter_id=4169,
        region="DE-LU",
        resolution="quarterhour",
        raw_dir=tmp_path,
        start_ms=0,
        end_ms=3 * WEEK,
        settle_hours=48,
        timeout=1,
        max_retries=1,
        fetch=fake_fetch,
    )


def test_first_run_downloads_every_selected_chunk(tmp_path):
    result = run(tmp_path)
    assert result == {"selected": 4, "downloaded": 4, "skipped": 0}
    for ts in [0, WEEK, 2 * WEEK, 3 * WEEK]:
        assert chunk_path(tmp_path, "price", "quarterhour", ts).exists()


def test_second_run_keeps_files_written_after_their_week_ended(tmp_path):
    # These weeks lie in 1970, so every file written now is long settled.
    run(tmp_path)
    result = run(tmp_path)
    assert result == {"selected": 4, "downloaded": 0, "skipped": 4}


def test_file_written_mid_week_is_fetched_again_after_a_long_gap(tmp_path):
    run(tmp_path)
    # Pretend the newest chunk was downloaded one hour into its own week.
    path = chunk_path(tmp_path, "price", "quarterhour", 3 * WEEK)
    written = 3 * WEEK / 1000 + HOUR
    os.utime(path, (written, written))

    result = run(tmp_path)
    assert result == {"selected": 4, "downloaded": 1, "skipped": 3}
