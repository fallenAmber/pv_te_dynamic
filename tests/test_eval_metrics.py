import numpy as np
import pandas as pd

from evaluation.metrics import detect, episodes, event_intervals, false_alarm_rate

END = pd.date_range("2020-01-05", periods=20, freq="7D")


def al(times, typ="local", node=0):
    return pd.DataFrame({"method": "x", "time": pd.to_datetime(times), "type": typ, "node_index": node, "score": 1.0})


def test_detect_lead_and_localization():
    r = detect(al(["2020-02-02"]), pd.Timestamp("2020-02-10"), 28, 28, node_index=0)
    assert r["detected"] and r["lead_days"] == 8 and r["localized"]
    r = detect(al(["2020-04-30"]), pd.Timestamp("2020-02-10"), 28, 28, node_index=0)
    assert not r["detected"]


def test_episodes_merge_consecutive_windows():
    e = episodes(pd.Series(pd.to_datetime(["2020-01-05", "2020-01-12", "2020-02-09"])), 7)
    assert len(e) == 2


def test_false_alarm_rate_excludes_event_intervals():
    ev = pd.DataFrame({"start_time": ["2020-03-01 00:00"], "end_time": ["2020-03-02 00:00"], "nodes_affected": ["M1_A"]})
    iv = event_intervals(ev, 7, 28)
    a = al(["2020-01-12", "2020-03-08"])
    fa, months, rate = false_alarm_rate(a, END, np.ones(len(END), bool), iv, 7)
    assert fa == 1 and months > 0
