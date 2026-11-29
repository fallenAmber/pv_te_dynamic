"""Practitioner baseline: weather-corrected performance ratio (Dierauf et al. 2013, NREL/TP-5200-57991).

Per node and window:
    PR_wc = sum P / sum( C * POA/1000 * (1 + gamma * (T_cell - T_cell_typ)) )
with T_cell = T_amb + POA/800 * (NOCT - 20) and gamma = -0.004 /degC (generic; stated in the report).
T_cell_typ is the POA-weighted mean cell temperature over development data, as Dierauf recommends.

POA: measured tilted irradiance where available. During tilted-sensor outages it is modelled from
GHI and DHI (isotropic transposition) with tilt and azimuth fitted to the measured sensor on
development rows, so the baseline is not blind for months at a time.

Score: drop of PR_wc relative to the node's own reference, the median of PR_wc over windows
t-4 ... t-8 (all fully before window t). l_i(t) = reference - PR_wc_i(t) (positive = loss).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib

GAMMA = -0.004
NOCT = 45.0


def solar_position(index: pd.DatetimeIndex, cfg: dict) -> pd.DataFrame:
    s, p = cfg["site"], cfg["preprocessing"]
    t = (index + pd.Timedelta(minutes=p["clearsky_offset_min"])).tz_localize(s["timezone"])
    sp = pvlib.solarposition.get_solarposition(t, s["latitude"], s["longitude"], altitude=s["altitude_m"])
    sp.index = index
    return sp


def modelled_poa(m: pd.DataFrame, sp: pd.DataFrame, tilt: float, azimuth: float) -> np.ndarray:
    cosz = np.cos(np.radians(sp["apparent_zenith"].to_numpy()))
    dni = np.clip((m["ghi"] - m["dhi"]).to_numpy() / np.clip(cosz, 0.087, None), 0, 1400)
    poa = pvlib.irradiance.get_total_irradiance(tilt, azimuth, sp["apparent_zenith"].to_numpy(),
                                                sp["azimuth"].to_numpy(), dni, m["ghi"].to_numpy(),
                                                m["dhi"].to_numpy(), model="isotropic")["poa_global"]
    return np.asarray(poa)


def fit_sensor_geometry(m: pd.DataFrame, sp: pd.DataFrame, fit_mask: np.ndarray) -> tuple[float, float, float]:
    best = (np.inf, 0.0, 0.0)
    sub, spp = m[fit_mask], sp[fit_mask]
    for tilt in range(0, 42, 2):
        for az in range(-30, 31, 10):
            err = np.nanmedian(np.abs(modelled_poa(sub, spp, tilt, az % 360) - sub["gti"].to_numpy()))
            if err < best[0]:
                best = (err, tilt, az % 360)
    return best[1], best[2], best[0]


def poa_series(m: pd.DataFrame, cfg: dict, dev_mask: np.ndarray) -> tuple[pd.Series, dict]:
    sp = solar_position(m.index, cfg)
    fit = dev_mask & m["gti_available"].to_numpy()
    tilt, az, mae = fit_sensor_geometry(m, sp, fit)
    model = modelled_poa(m, sp, tilt, az)
    poa = np.where(m["gti_available"].to_numpy(), m["gti"].to_numpy(), model)
    return pd.Series(poa, index=m.index), {"tilt": tilt, "azimuth": az, "median_abs_err_wm2": round(float(mae), 1),
                                           "share_modelled": round(float((~m["gti_available"]).mean()), 3)}


def window_pr(m: pd.DataFrame, poa: pd.Series, end: pd.DatetimeIndex, nodes: list[dict],
              window_days: int, dev_mask: np.ndarray) -> np.ndarray:
    tcell = m["temp"] + poa / 800.0 * (NOCT - 20.0)
    w = poa.to_numpy()
    t_typ = np.nansum((tcell.to_numpy() * w)[dev_mask]) / np.nansum(w[dev_mask])
    corr = 1 + GAMMA * (tcell - t_typ)
    out = np.full((len(end), len(nodes)), np.nan)
    for t, e in enumerate(end):
        sl = slice(e - pd.Timedelta(days=window_days - 1), e + pd.Timedelta(hours=23, minutes=59))
        p_s, c_s = poa.loc[sl], corr.loc[sl]
        if len(p_s) == 0:
            continue
        for i, n in enumerate(nodes):
            denom = (n["capacity_kw"] * p_s / 1000.0 * c_s).sum()
            out[t, i] = m.loc[sl, f"p_{n['node']}"].sum() / denom if denom > 0 else np.nan
    return out


def pr_drop_score(pr: np.ndarray, end: pd.DatetimeIndex, step_days: int) -> np.ndarray:
    """reference = median PR over windows ending 28..56 days before t (lags 4..8 at a 7-day step)."""
    T = len(pr)
    out = np.full_like(pr, np.nan)
    pos = {e: k for k, e in enumerate(end)}
    for t in range(T):
        refs = [pos.get(end[t] - pd.Timedelta(days=step_days * L)) for L in range(4, 9)]
        refs = [r for r in refs if r is not None]
        if len(refs) >= 3:
            out[t] = np.nanmedian(pr[refs], axis=0) - pr[t]
    return out
