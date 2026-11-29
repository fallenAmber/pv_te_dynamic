"""Evaluation metrics, shared by Phase 6 selection (development) and the held-out run.

Alarm times are window END dates. For an event with onset t_e:
  detected  if any alarm falls in [t_e - H, t_e + D], D = window_days (one full window after onset)
  lead time = t_e - (first such alarm), in days; positive = before onset (early warning),
              negative = after onset (detection delay)
  localized = the first such alarm is a local alarm on the affected node (node methods, local events)
False alarms: alarm EPISODES (runs of alarm windows no more than one step apart) that start outside
every event interval [start - H, end + D] of events touching the network, per month of time outside
those intervals within the evaluated period.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def event_intervals(events: pd.DataFrame, H: int, D: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    ev = events[events["nodes_affected"].fillna("") != ""]
    out = []
    for _, e in ev.iterrows():
        s = pd.Timestamp(e["start_time"]).normalize()
        f = pd.Timestamp(e["end_time"]).normalize() if isinstance(e["end_time"], str) and e["end_time"] else s
        out.append((s - pd.Timedelta(days=H), f + pd.Timedelta(days=D)))
    return out


def in_intervals(t: pd.DatetimeIndex, iv) -> np.ndarray:
    m = np.zeros(len(t), dtype=bool)
    for a, b in iv:
        m |= (t >= a) & (t <= b)
    return m


def episodes(times: pd.Series, step_days: int) -> pd.DatetimeIndex:
    t = pd.DatetimeIndex(sorted(pd.unique(times)))
    if len(t) == 0:
        return t
    new = np.r_[True, (t[1:] - t[:-1]).days > step_days]
    return t[new]


def false_alarm_rate(al: pd.DataFrame, window_end: pd.DatetimeIndex, period: np.ndarray, iv,
                     step_days: int) -> tuple[int, float, float]:
    """(episodes outside events, months outside events, rate per month) within the period mask."""
    times = pd.DatetimeIndex(al["time"]) if len(al) else pd.DatetimeIndex([])
    lo, hi = window_end[period].min(), window_end[period].max()
    times = times[(times >= lo) & (times <= hi)]
    starts = episodes(pd.Series(times), step_days)
    fa = int((~in_intervals(starts, iv)).sum())
    quiet = window_end[period][~in_intervals(window_end[period], iv)]
    months = len(quiet) * step_days / 30.44
    return fa, months, fa / months if months else np.nan


def detect(al: pd.DataFrame, onset: pd.Timestamp, H: int, D: int, node_index: int | None = None) -> dict:
    if len(al):
        t = pd.DatetimeIndex(al["time"])
        k = (t >= onset - pd.Timedelta(days=H)) & (t <= onset + pd.Timedelta(days=D))
        hit = al[k].sort_values("time")
    else:
        hit = al
    if len(hit) == 0:
        return {"detected": False, "lead_days": np.nan, "localized": False}
    first = hit.iloc[0]
    loc = bool(node_index is not None and first["type"] == "local" and first["node_index"] == node_index)
    return {"detected": True, "lead_days": float((onset - pd.Timestamp(first["time"])).days), "localized": loc}
