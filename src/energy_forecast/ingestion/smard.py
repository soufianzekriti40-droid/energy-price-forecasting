"""Download raw data from SMARD."""


def select_chunks(timestamps: list[int], start_ms: int, end_ms: int) -> list[int]:
    """Pick the chunks that cover the period from start_ms to end_ms.

    A chunk holds the week that begins at its timestamp. The chunk containing
    start_ms usually begins *before* start_ms, so it must be included.
    All values are milliseconds since 1970 (UTC), as in the SMARD index.
    """
    ordered = sorted(timestamps)
    if not ordered:
        return []

    starts_before = [ts for ts in ordered if ts <= start_ms]
    first = starts_before[-1] if starts_before else ordered[0]

    return [ts for ts in ordered if first <= ts <= end_ms]
