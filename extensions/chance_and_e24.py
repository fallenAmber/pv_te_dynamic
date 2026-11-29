"""Post-lock checks requested in review (exploratory; locked settings; held-out alarms unchanged).

1. E24 exclusion: the pre-specified held-out summary recomputed with only E20 and E23 as targets
   (E24's onset is likely too late). E24's period stays an event interval for false alarms.
2. Empirical chance detection: pseudo-event dates d on every day of the held-out period whose whole
   detection window [d - H, d + D] lies outside every event interval. For each method, the share of
   pseudo-events with at least one alarm in that window, compared with the Poisson approximation
   1 - exp(-FA_rate * (H + D) / 30.44) reported in the locked summary.

Run:  .venv/bin/python -m extensions.chance_and_e24
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.metrics import event_intervals, in_intervals
from preprocessing.build_master import ROOT, load_config


def main() -> None:
    cfg = load_config()
    H, D = cfg["detector"]["horizon_days"], cfg["te"]["window_days"]
    out = ROOT / "results" / "phase7"
    ev = pd.read_csv(ROOT / "results" / "heldout" / "event_results.csv")
    summ = pd.read_csv(ROOT / "results" / "heldout" / "summary.csv")
    al = pd.read_csv(ROOT / "results" / "heldout" / "alarms.csv", parse_dates=["time"])

    e2 = ev[ev.event != "E24"].groupby("method").agg(
        detected=("detected", "sum"), localized=("localized", "sum"), median_lead_days=("lead_days", "median")).reset_index()
    e2.insert(1, "events", 2)
    e2.to_csv(out / "heldout_without_E24.csv", index=False)
    print("Held-out, E20 and E23 only:")
    print(e2.to_string(index=False))

    events = pd.read_csv(ROOT / cfg["data"]["events_path"])
    iv = event_intervals(events, 0, 0)
    days = pd.date_range("2021-01-01", "2022-12-26", freq="D")
    ok = []
    for d in days:
        lo, hi = d - pd.Timedelta(days=H), d + pd.Timedelta(days=D)
        if lo < pd.Timestamp("2021-01-01") or hi > pd.Timestamp("2022-12-26"):
            continue
        span = pd.date_range(lo, hi, freq="D")
        if not in_intervals(span, iv).any():
            ok.append(d)
    ok = pd.DatetimeIndex(ok)
    rows = []
    for m in summ["method"]:
        t = pd.DatetimeIndex(al.loc[al.method == m, "time"])
        hit = [((t >= d - pd.Timedelta(days=H)) & (t <= d + pd.Timedelta(days=D))).any() for d in ok]
        rows.append({"method": m, "pseudo_events": len(ok), "empirical_chance": round(float(np.mean(hit)), 3),
                     "poisson_chance": float(summ.loc[summ.method == m, "chance_detection_prob"].iloc[0])})
    t = pd.DataFrame(rows)
    t.to_csv(out / "empirical_chance.csv", index=False)
    print(f"\nPseudo-event dates with a fully event-free +-window: {len(ok)} "
          f"({ok.min().date() if len(ok) else '-'} to {ok.max().date() if len(ok) else '-'})")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
