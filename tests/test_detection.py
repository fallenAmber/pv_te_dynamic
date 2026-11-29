import numpy as np
import pandas as pd

from baselines.graphscope import graphscope
from detection.core import (alarms, assign_regimes, block_bootstrap_stats, consecutive, event_free_mask,
                            fit_null, local_score, standardize)

END = pd.date_range("2019-02-01", periods=10, freq="7D")


def test_consecutive_detects_gap():
    end = END.delete(4)
    c = consecutive(end, 7)
    assert c.tolist() == [False, True, True, True, False, True, True, True, True]


def test_event_free_mask_blocks_overlapping_windows():
    ev = pd.DataFrame({"start_time": ["2019-03-01 00:00"], "end_time": ["2019-03-02 00:00"], "nodes_affected": ["M4_B"]})
    free = event_free_mask(END, ev, 28)
    assert not free[END.get_loc(pd.Timestamp("2019-03-01"))]
    assert free[0]


def test_alarm_rules_local_vs_site():
    s = np.full((4, 5), -1.0)
    s[1:3, 0] = 5          # node 0 above for 2 windows
    s[3, :] = 5            # all nodes above at t=3
    a = alarms(s, END[:4], "x", kappa=3, m=2, q=3)
    assert ((a.type == "local") & (a.node_index == 0) & (a.time == END[2])).any()
    assert not ((a.type == "local") & (a.time == END[1])).any()     # m = 2 not yet met
    assert ((a.type == "site") & (a.time == END[3])).any()


def test_site_level_method_needs_m_consecutive():
    s = np.array([[0.], [4.], [4.], [0.]])
    a = alarms(s, END[:4], "g", kappa=3, m=2, q=3)
    assert a.time.tolist() == [END[2]]


def test_regimes_and_null_standardize():
    rng = np.random.default_rng(0)
    w = pd.DataFrame({"kt_sd": np.r_[np.zeros(50), np.ones(50)]})
    dev = np.ones(100, bool)
    r = assign_regimes(w, "kt_sd", 2, dev)
    l = np.where(r[:, None] == 1, 10 + rng.normal(size=(100, 2)), rng.normal(size=(100, 2)))
    null = fit_null(l, r, dev, 2, 4, 200, rng)
    s = standardize(l, r, null)
    assert abs(np.nanmean(s)) < 0.3 and 0.7 < np.nanstd(s) < 1.3


def test_block_bootstrap_mean():
    m, sd = block_bootstrap_stats(np.arange(100.0), 5, 500, np.random.default_rng(1))
    assert abs(m - 49.5) < 3 and 25 < sd < 33


def test_local_score_flags_changed_node():
    rng = np.random.default_rng(2)
    T, N = 30, 6
    A = np.repeat((rng.random((N, N)) < 0.5)[None], T, axis=0)
    A ^= rng.random((T, N, N)) < 0.05          # small window-to-window noise
    A[20:, 2, :] = False          # node 2 loses all out-edges at t = 20
    A[20:, :, 2] = False
    W = np.ones((T, N, N))
    l = local_score(A, W, np.r_[False, np.ones(T - 1, bool)], np.r_[np.ones(18, bool), np.zeros(12, bool)])
    assert np.nanargmax(l[20]) == 2


def test_graphscope_finds_obvious_change():
    rng = np.random.default_rng(3)
    a = rng.random((12, 12)) < 0.1
    b = rng.random((12, 12)) < 0.1
    A = np.stack([a] * 8 + [~a] * 8)
    starts = graphscope(A)
    assert 8 in starts and len(starts) <= 2
