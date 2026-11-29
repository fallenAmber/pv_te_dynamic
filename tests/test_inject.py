import numpy as np
import pandas as pd

from detection.inject import inject_power

IDX = pd.date_range("2020-01-01 08:00", "2020-04-30 17:00", freq="15min")
IDX = IDX[(IDX.hour >= 8) & (IDX.hour < 17)]
P = pd.Series(4.0, index=IDX)
T0 = pd.Timestamp("2020-02-01")


def test_step_and_untouched_before():
    p = inject_power(P, "step", T0, np.random.default_rng(0))
    assert (p[:T0 - pd.Timedelta(minutes=15)] == 4.0).all()
    assert np.isclose(p["2020-02-10"].mean(), 2.8)
    assert (p["2020-04-01":] == 4.0).all()          # 56-day span ends


def test_gradual_ramps():
    p = inject_power(P, "gradual", T0, np.random.default_rng(0))
    assert p["2020-02-02"].mean() > p["2020-03-10"].mean() >= 2.8 - 1e-9


def test_intermittent_zeroes_midday_blocks():
    p = inject_power(P, "intermittent", T0, np.random.default_rng(0))
    z = (p == 0)
    assert z[:T0].sum() == 0 and z["2020-03-15":"2020-03-27"].groupby(z["2020-03-15":"2020-03-27"].index.date).any().mean() > 0.5
    assert (p[z].index.hour >= 9).all() and (p[z].index.hour <= 15).all()
