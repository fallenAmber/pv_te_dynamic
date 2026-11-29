import numpy as np
import pandas as pd

from preprocessing.build_master import fill_short_gaps, valid_transitions

STEP = pd.Timedelta("15min")


def day_index(day: str, times: list[str]) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([f"{day} {t}" for t in times])


def test_valid_transition_consecutive_same_day():
    idx = day_index("2020-01-01", ["09:00", "09:15", "09:30"])
    assert valid_transitions(idx, STEP).tolist() == [True, True, False]


def test_valid_transition_breaks_on_time_gap():
    idx = day_index("2020-01-01", ["09:00", "09:15", "10:00", "10:15"])
    assert valid_transitions(idx, STEP).tolist() == [True, False, True, False]


def test_valid_transition_never_crosses_midnight():
    idx = pd.DatetimeIndex(["2020-01-01 23:45", "2020-01-02 00:00"])
    assert valid_transitions(idx, STEP).tolist() == [False, False]


def test_fill_short_gap_inside_day():
    idx = day_index("2020-01-01", ["09:00", "09:15", "09:30", "09:45"])
    s = pd.Series([1.0, np.nan, np.nan, 4.0], index=idx)
    assert fill_short_gaps(s, 4).tolist() == [1.0, 2.0, 3.0, 4.0]


def test_long_gap_left_missing():
    idx = pd.date_range("2020-01-01 09:00", periods=8, freq="15min")
    s = pd.Series([1.0, np.nan, np.nan, np.nan, np.nan, np.nan, 7.0, 8.0], index=idx)
    out = fill_short_gaps(s, 4)
    assert out.iloc[1:6].isna().all()


def test_gap_at_day_edge_left_missing():
    idx = day_index("2020-01-01", ["09:00", "09:15", "09:30"])
    s = pd.Series([np.nan, 2.0, 3.0], index=idx)
    assert np.isnan(fill_short_gaps(s, 4).iloc[0])


def test_no_fill_across_days():
    idx = pd.DatetimeIndex(["2020-01-01 17:00", "2020-01-01 17:15", "2020-01-02 08:00", "2020-01-02 08:15"])
    s = pd.Series([1.0, np.nan, np.nan, 4.0], index=idx)
    assert fill_short_gaps(s, 4).iloc[1:3].isna().all()
