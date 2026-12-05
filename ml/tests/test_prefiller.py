from training.prepare_prefiller import _has_filler_in_range


def test_has_filler_in_range_detects_overlap():
    intervals = [(5.0, 5.4), (12.0, 12.6)]
    assert _has_filler_in_range(intervals, 4.5, 5.1) is True
    assert _has_filler_in_range(intervals, 5.2, 6.0) is True
    assert _has_filler_in_range(intervals, 11.5, 13.0) is True


def test_has_filler_in_range_allows_clean_windows():
    intervals = [(5.0, 5.4), (12.0, 12.6)]
    assert _has_filler_in_range(intervals, 1.0, 4.9) is False
    assert _has_filler_in_range(intervals, 5.5, 11.9) is False
    assert _has_filler_in_range(intervals, 13.0, 15.0) is False
