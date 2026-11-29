"""
network_metrics.py

Per-system network metrics derived from a directed TE matrix: outgoing
flow, incoming flow, net flow, and source/sink role classification.

    Out_i = sum_{j != i} TE(i -> j)
    In_i  = sum_{j != i} TE(j -> i)
    Net_i = Out_i - In_i

Positive Net_i -> information-source behavior.
Negative Net_i -> information-sink behavior.
"""

from __future__ import annotations

import pandas as pd


def network_metrics(te_val: pd.DataFrame, te_sig: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute out/in/net flow per system.

    If `te_sig` is provided, non-significant edges are zeroed out before
    summing (matches the DKASC main.py convention). Pass `te_sig=None`
    to use all edges regardless of significance (matches how PVDAQ's
    notebook computed Out/In directly from te_val without masking).
    """
    masked = te_val.where(te_sig, 0.0) if te_sig is not None else te_val
    m = pd.DataFrame({
        "out": masked.sum(axis=1),
        "in": masked.sum(axis=0),
    })
    m["net"] = m["out"] - m["in"]
    m["total"] = m["out"] + m["in"]
    m["role"] = m["net"].apply(_classify_role)
    return m.sort_values("net", ascending=False)


def _classify_role(net: float, weak_threshold: float = 0.15) -> str:
    """Simple role label used for reporting. `weak_threshold` is in bits
    and is a display convenience, not a statistical test -- do not treat
    "Primary source/sink" vs "Weak source/sink" as a significance claim.
    """
    if net > weak_threshold:
        return "Primary source" if net > 2 * weak_threshold else "Source"
    if net < -weak_threshold:
        return "Primary sink" if net < -2 * weak_threshold else "Sink"
    if abs(net) < weak_threshold / 3:
        return "Near-neutral"
    return "Weak source" if net > 0 else "Weak sink"
