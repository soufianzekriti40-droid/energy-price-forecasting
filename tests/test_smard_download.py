from energy_forecast.ingestion.smard import chunk_path


def test_chunk_path_is_one_file_per_chunk(tmp_path):
    path = chunk_path(tmp_path, "price_day_ahead", "quarterhour", 1759269600000)
    assert path == tmp_path / "smard" / "price_day_ahead" / "quarterhour" / "1759269600000.json"
