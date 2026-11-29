from collections import Counter

import numpy as np
import pandas as pd

from te.estimator import (benjamini_hochberg, build_window, cmi_from_counts, derangements,
                          equal_freq_codes, surrogate_te, te_matrix)


def brute_cmi(x, y, c):
    """Reference I(X;Y|C) in bits by explicit counting."""
    n = len(x)
    cxy, cx, cy, cc = Counter(zip(c, x, y)), Counter(zip(c, x)), Counter(zip(c, y)), Counter(c)
    return sum(k / n * np.log2(k * cc[ci] / (cx[(ci, xi)] * cy[(ci, yi)])) for (ci, xi, yi), k in cxy.items())


def regular_window(n_days=10, per_day=30, n_nodes=3, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.DatetimeIndex([pd.Timestamp("2020-01-01 08:00") + pd.Timedelta(days=d, minutes=15 * s)
                           for d in range(n_days) for s in range(per_day)])
    vals = rng.normal(size=(len(ts), n_nodes))
    vt = np.ones(len(ts), dtype=bool)
    vt[per_day - 1::per_day] = False
    return ts, vals, vt, rng


def test_equal_freq_codes_balanced():
    codes = equal_freq_codes(np.arange(12.0), 3)
    assert np.bincount(codes).tolist() == [4, 4, 4]


def test_equal_freq_ties_share_bin():
    codes = equal_freq_codes(np.array([0, 0, 0, 0, 0, 0, 1, 2, 3.0]), 3)
    assert len(set(codes[:6])) == 1


def test_te_matrix_matches_brute_force_conditional():
    ts, vals, vt, rng = regular_window()
    z = rng.normal(size=len(ts))
    w = build_window(vals, z[:, None], ts, vt, n_bins=3)
    te = te_matrix(w)
    for i, j in [(0, 1), (2, 0), (1, 2)]:
        c = w.x_now[:, j] * w.n_z + w.z_code
        ref = brute_cmi(w.x_now[:, i], w.x_next[:, j], c)
        assert np.isclose(te[i, j], ref)


def test_unconditional_matches_brute_force():
    ts, vals, vt, _ = regular_window(seed=1)
    w = build_window(vals, None, ts, vt, n_bins=4)
    te = te_matrix(w)
    assert np.isclose(te[0, 2], brute_cmi(w.x_now[:, 0], w.x_next[:, 2], w.x_now[:, 2]))


def test_transitions_never_cross_days():
    ts, vals, vt, _ = regular_window(n_days=4, per_day=10)
    w = build_window(vals, None, ts, vt, n_bins=2)
    assert len(w.x_now) == 4 * 9


def test_cmi_zero_for_independent_counts():
    cnt = np.ones((2, 3, 3))
    assert np.isclose(cmi_from_counts(cnt), 0.0)


def test_derangements_have_no_fixed_points():
    p = derangements(7, 500, np.random.default_rng(3))
    assert (p != np.arange(7)).all() and all(sorted(r) == list(range(7)) for r in p[:20])


def test_surrogates_detect_true_link_and_not_null():
    rng = np.random.default_rng(5)
    n_days, per_day = 20, 36
    ts = pd.DatetimeIndex([pd.Timestamp("2020-01-01 07:00") + pd.Timedelta(days=d, minutes=15 * s)
                           for d in range(n_days) for s in range(per_day)])
    x = rng.normal(size=len(ts))
    y = np.r_[0.0, 0.9 * x[:-1]] + 0.4 * rng.normal(size=len(ts))   # x drives y with lag 1
    u = rng.normal(size=len(ts))
    vt = np.ones(len(ts), dtype=bool)
    vt[per_day - 1::per_day] = False
    w = build_window(np.column_stack([x, y, u]), None, ts, vt, n_bins=3)
    te = te_matrix(w)
    sur = surrogate_te(w, 199, rng)
    p = (1 + (sur >= te[None]).sum(0)) / 200
    assert p[0, 1] <= 0.01          # true link
    assert p[2, 1] > 0.01 and p[2, 0] > 0.01


def test_bh_matches_hand_example():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.6])
    assert benjamini_hochberg(p, 0.05).tolist() == [True, True, False, False, False]


def test_lag2_matches_brute_force_and_lag1_unchanged():
    ts, vals, vt, rng = regular_window(seed=7)
    w1 = build_window(vals, None, ts, vt, n_bins=3)
    w1b = build_window(vals, None, ts, vt, n_bins=3, lag=1)
    assert np.array_equal(te_matrix(w1), te_matrix(w1b), equal_nan=True)
    w2 = build_window(vals, None, ts, vt, n_bins=3, lag=2)
    assert len(w2.x_now) == 10 * 28            # 30 rows/day: 29 transitions, 28 with a 2-step chain
    te2 = te_matrix(w2)
    assert np.isclose(te2[0, 1], brute_cmi(w2.x_src[:, 0], w2.x_next[:, 1], w2.x_now[:, 1]))
