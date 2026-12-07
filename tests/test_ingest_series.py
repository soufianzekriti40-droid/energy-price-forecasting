from energy_forecast.ingestion.smard import chunk_path, ingest_series

WEEK = 7 * 24 * 3600 * 1000


def fake_fetch(url, timeout, max_retries):
    if url.endswith("index_quarterhour.json"):
        return {"timestamps": [0, WEEK, 2 * WEEK, 3 * WEEK]}
    return {"series": [[0, 1.0]]}


def run(tmp_path, refresh_last):
    return ingest_series(
        base_url="http://example.test",
        series_name="price",
        filter_id=4169,
        region="DE-LU",
        resolution="quarterhour",
        raw_dir=tmp_path,
        start_ms=0,
        end_ms=3 * WEEK,
        refresh_last=refresh_last,
        timeout=1,
        max_retries=1,
        fetch=fake_fetch,
    )


def test_first_run_downloads_every_selected_chunk(tmp_path):
    result = run(tmp_path, refresh_last=1)
    assert result == {"selected": 4, "downloaded": 4, "skipped": 0}
    for ts in [0, WEEK, 2 * WEEK, 3 * WEEK]:
        assert chunk_path(tmp_path, "price", "quarterhour", ts).exists()


def test_second_run_only_refreshes_the_newest_chunk(tmp_path):
    run(tmp_path, refresh_last=1)
    result = run(tmp_path, refresh_last=1)
    assert result == {"selected": 4, "downloaded": 1, "skipped": 3}


def test_second_run_without_refresh_downloads_nothing(tmp_path):
    run(tmp_path, refresh_last=0)
    result = run(tmp_path, refresh_last=0)
    assert result == {"selected": 4, "downloaded": 0, "skipped": 0 + 4}
