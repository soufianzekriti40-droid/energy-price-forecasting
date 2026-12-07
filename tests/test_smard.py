from energy_forecast.ingestion.smard import select_chunks

DAY = 24 * 3600 * 1000
WEEK = 7 * DAY
CHUNKS = [0, WEEK, 2 * WEEK, 3 * WEEK, 4 * WEEK]


def test_start_inside_a_week_includes_the_chunk_containing_it():
    # Start is two days into the second week, so that week's chunk is needed.
    result = select_chunks(CHUNKS, start_ms=WEEK + 2 * DAY, end_ms=3 * WEEK)
    assert result == [WEEK, 2 * WEEK, 3 * WEEK]


def test_start_exactly_on_a_chunk_start():
    result = select_chunks(CHUNKS, start_ms=2 * WEEK, end_ms=3 * WEEK)
    assert result == [2 * WEEK, 3 * WEEK]


def test_start_before_first_chunk_starts_at_first_chunk():
    result = select_chunks(CHUNKS, start_ms=-5 * WEEK, end_ms=WEEK)
    assert result == [0, WEEK]


def test_end_inside_a_week_includes_that_chunk_but_not_the_next():
    result = select_chunks(CHUNKS, start_ms=0, end_ms=3 * WEEK + DAY)
    assert result == [0, WEEK, 2 * WEEK, 3 * WEEK]


def test_empty_index_returns_empty_list():
    assert select_chunks([], start_ms=0, end_ms=WEEK) == []
