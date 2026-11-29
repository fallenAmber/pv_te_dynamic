"""Phase 1: write data/events.csv.

Sources: DKASC "Notes on the Data" pages 1-4 (https://dkasolarcentre.com.au/download/notes-on-the-data,
accessed 2026-11-29) plus onset dates measured from the data where the notes give none
(near-zero output on bright samples, GHI > 400 W/m^2).

Eligibility for early-warning evaluation (fixed before any TE/network output was viewed):
  1. unplanned;
  2. physically affects at least one network node (data-only outages and other sites excluded);
  3. onset observed inside the study period, with at least 28 days of data before it
     (the longest candidate window), so a pre-onset baseline exists;
  4. visible in daytime data for at least one hour.
Events failing rule 3 but meeting 1, 2 and 4 are kept for localization checks only.

Run:  .venv/bin/python -m preprocessing.build_events
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from preprocessing.build_master import ROOT, load_config

COLS = ["event_id", "start_time", "end_time", "systems_affected", "nodes_affected", "event_type",
        "scope", "planned", "physical", "onset_source", "usable_for_early_warning",
        "usable_for_localization", "split", "reason", "source"]

N = "DKASC notes p{}"
EVENTS = [
    # id, start, end, sites, type, scope, planned, physical, onset_source, reason, source
    ("E01", "2019-01-01 00:00", "2019-05-09 10:45", "17", "inverter failure", "local", False, True, "data",
     "Zero output from first day of data until replacement; onset before study period", N.format(4) + " + data"),
    ("E02", "2019-04-24 00:00", "2019-05-03 23:59", "22", "tracker maintenance", "other_site", True, True, "notes", "Not a node", N.format(4)),
    ("E03", "2019-05-08 13:30", "2019-05-08 15:00", "26", "inverter replacement", "other_site", True, True, "notes", "Not a node", N.format(4)),
    ("E04", "2019-05-25 00:00", "2019-12-20 09:00", "28", "string outage", "other_site", False, True, "notes", "Not a node", N.format(4)),
    ("E05", "2019-11-12 12:00", "2019-11-19 20:00", "all", "HV transformer outage", "site_wide", False, True, "notes", "Unplanned; all PV offline", N.format(4)),
    ("E06", "2019-11-15 00:00", "2019-11-22 23:59", "all", "annual array cleaning", "site_wide", True, True, "notes",
     "Planned; PR step expected; overlaps E05; exact times in DKASC attachment", N.format(4)),
    ("E07", "2019-11-23 17:00", "2019-11-23 17:30", "all", "town network outage", "site_wide", False, True, "notes", "Under one hour", N.format(4)),
    ("E08", "2020-03-06 00:00", "2020-03-10 23:59", "weather station", "weather sensor fault", "weather", False, False, "notes",
     "Corrupts z; windows excluded via config", N.format(4)),
    ("E09", "2020-04-05 00:00", "2020-04-17 23:59", "23-39", "network issue", "other_site", False, False, "notes", "Data only; not nodes", N.format(4)),
    ("E10", "2020-04-14 14:00", "2020-04-15 17:00", "all", "full data outage", "data_only", True, False, "notes", "Data gap from remediation", N.format(4)),
    ("E11", "2020-05-18 00:00", "", "28", "site removed", "other_site", True, True, "notes", "Not a node", N.format(3)),
    ("E12", "2020-06-24 09:20", "2020-06-26 17:00", "all", "general power outage", "site_wide", False, True, "notes", "Unplanned grid outage", N.format(3)),
    ("E13", "2020-07-16 10:20", "2020-07-16 11:00", "all", "network switch replacement", "data_only", True, False, "notes", "Data gap", N.format(3)),
    ("E14", "2021-01-27 00:00", "2021-02-10 23:59", "all", "network data outage", "data_only", False, False, "notes", "Data lost; PV kept generating", N.format(3)),
    ("E15", "2021-03-09 00:00", "2021-03-26 23:59", "34", "AC breaker trips", "other_site", False, True, "notes", "Not a node", N.format(3)),
    ("E16", "2021-03-24 00:00", "", "33", "inverter shutdown", "other_site", False, True, "notes", "Not a node", N.format(3)),
    ("E17", "2021-06-02 00:00", "2021-06-15 23:59", "34", "AC line fault", "other_site", False, True, "notes", "Not a node", N.format(3)),
    ("E18", "2021-08-19 00:00", "2021-08-23 23:59", "23-38", "metering breaker trip", "other_site", False, False, "notes", "Data only; not nodes", N.format(3)),
    ("E19", "2021-08-30 16:00", "2021-09-01 09:00", "all", "network and UPS failure", "data_only", False, False, "notes", "Monitoring data loss", N.format(2)),
    ("E20", "2021-09-11 00:00", "2022-04-29 23:59", "8", "inverter failure (abrupt)", "local", False, True, "data",
     "Onset from data; not in 2021 notes; replacement noted May 2022", N.format(2) + " + data"),
    ("E21", "2021-09-03 00:00", "2021-12-10 23:59", "1A 1B 2 5 22 33", "inverters, trackers, cable", "other_site", False, True, "notes", "Not nodes", N.format(3)),
    ("E22", "2022-04-27 00:00", "2022-04-29 17:00", "all", "UPS outage", "data_only", False, False, "notes", "Data gap", N.format(2)),
    ("E23", "2022-05-24 00:00", "2022-12-15 23:59", "10", "intermittent inverter loss, worsening", "local", False, True, "data",
     "First dropouts 24 May; >=50% zero output from 22 Jul; replaced Dec 2022", N.format(2) + " + p1 + data"),
    ("E24", "2022-06-11 00:00", "2022-12-15 23:59", "12", "intermittent inverter loss, weak", "local", False, True, "data",
     "Only 7 days with >=20% zero output", N.format(2) + " + p1 + data"),
]


def main() -> None:
    cfg = load_config()
    site_to_node = {n["site"]: n["node"] for n in cfg["nodes"]}
    m = pd.read_parquet(ROOT / cfg["data"]["master_path"], columns=["split"])
    data_start = m.index.min()
    dev, test = set(cfg["data"]["dev_years"]), set(cfg["data"]["test_years"])

    rows = []
    for (eid, start, end, sites, etype, scope, planned, physical, onset_src, reason, source) in EVENTS:
        if sites == "all":
            nodes = "all"
        else:
            nodes = " ".join(site_to_node[s] for s in sites.split() if s in site_to_node)
        touches_node = nodes != ""
        t0 = pd.Timestamp(start)
        t1 = pd.Timestamp(end) if end else pd.NaT
        long_enough = pd.isna(t1) or (t1 - t0) >= pd.Timedelta(hours=1)
        baseline = (t0 - data_start) >= pd.Timedelta(days=28)
        base_ok = (not planned) and physical and touches_node and long_enough
        year = t0.year
        rows.append({
            "event_id": eid, "start_time": start, "end_time": end, "systems_affected": sites,
            "nodes_affected": nodes, "event_type": etype, "scope": scope, "planned": planned,
            "physical": physical, "onset_source": onset_src,
            "usable_for_early_warning": base_ok and baseline,
            "usable_for_localization": base_ok and scope == "local",
            "split": "dev" if year in dev else ("test" if year in test else "none"),
            "reason": reason, "source": source,
        })
    ev = pd.DataFrame(rows, columns=COLS)
    out = ROOT / cfg["data"]["events_path"]
    ev.to_csv(out, index=False)
    summary = ev.groupby(["split", "scope"])[["usable_for_early_warning", "usable_for_localization"]].sum()
    print(ev.loc[ev.usable_for_early_warning | ev.usable_for_localization,
                 ["event_id", "start_time", "nodes_affected", "scope", "split", "usable_for_early_warning", "usable_for_localization"]].to_string(index=False))
    print(f"\nwrote {out.relative_to(ROOT)}  ({len(ev)} events)")


if __name__ == "__main__":
    main()
