import numpy as np
import pandas as pd

from networks.partial_corr import analyse_window_pc


def make(coupled: bool, seed=0, n_days=20, per_day=36):
    rng = np.random.default_rng(seed)
    ts = pd.DatetimeIndex([pd.Timestamp("2020-01-01 07:00") + pd.Timedelta(days=d, minutes=15 * s)
                           for d in range(n_days) for s in range(per_day)])
    z = rng.uniform(0.2, 1.1, size=(len(ts), 1))
    shared = rng.normal(size=len(ts))
    a = 2 * z[:, 0] + rng.normal(size=len(ts)) + (shared if coupled else 0)
    b = 2 * z[:, 0] + rng.normal(size=len(ts)) + (shared if coupled else 0)
    c = 2 * z[:, 0] + rng.normal(size=len(ts))
    return np.column_stack([a, b, c]), z, ts, rng


def test_common_driver_removed():
    v, z, ts, rng = make(coupled=False)
    r = analyse_window_pc(v, z, ts, 199, 0.05, rng)
    assert not r.adj.any()
    assert np.nanmax(np.abs(r.r)) < 0.15


def test_residual_coupling_detected():
    v, z, ts, rng = make(coupled=True, seed=1)
    r = analyse_window_pc(v, z, ts, 199, 0.05, rng)
    assert r.adj[0, 1] and r.adj[1, 0]
    assert not r.adj[0, 2] and not r.adj[1, 2]
    assert np.allclose(r.pval, r.pval.T, equal_nan=True)
