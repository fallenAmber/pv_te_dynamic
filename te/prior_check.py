"""Phase 2 prior-result check: does unconditional TE reproduce the earlier source-sink hierarchy?

A. Prior pipeline exactly as it was (src/ code, top-12 coverage, DKASC PR clipped to [0,150]),
   2019-2021, 6 bins, lag 1 (elapsed-time mask). Compared with the saved prior network_metrics.csv.
B. Same as A, but dropping rows where the tilted pyranometer is out (the clipped-PR artefact).
C. Same unconditional estimator on the new master (2019-2021 rows) with node signal = power,
   and = power / GHI.
Hierarchy agreement = Spearman correlation of net flow (out - in) with the saved prior result.
This is structural only: no event-centred views of the test years.

Run:  .venv/bin/python -m te.prior_check
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from preprocessing.build_master import ROOT, load_config
from src.io_dkasc import load_dkasc
from src.network_metrics import network_metrics
from src.transfer_entropy import transfer_entropy

PRIOR = Path.home() / "Documents" / "Solar Energy Journal" / "pv_te_monitoring" / "outputs" / "dkasc"
GTI = "101_DKA_WeatherStation_Radiation_Global_Tilted"


def te_net(df: pd.DataFrame, n_bins: int = 6) -> pd.DataFrame:
    cols = list(df.columns)
    mat = pd.DataFrame(0.0, index=cols, columns=cols)
    for i in cols:
        for j in cols:
            if i != j:
                mat.loc[i, j] = transfer_entropy(df[i].to_numpy(), df[j].to_numpy(), lag=1, n_bins=n_bins,
                                                 timestamps=df.index)
    return network_metrics(mat)


def compare(name: str, nm: pd.DataFrame, prior: pd.DataFrame, n_rows: int) -> dict:
    common = prior.index.intersection(nm.index)
    rho = spearmanr(prior.loc[common, "net"], nm.loc[common, "net"]).statistic
    top_src = nm["net"].idxmax()
    top_sink = nm["net"].idxmin()
    return {"run": name, "rows": n_rows, "spearman_net_vs_prior": round(float(rho), 3),
            "top_source": top_src, "top_sink": top_sink,
            "net": nm["net"].round(3).to_dict()}


def main() -> None:
    cfg = load_config()
    prior = pd.read_csv(PRIOR / "network_metrics.csv", index_col=0)
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    results = []

    with tempfile.TemporaryDirectory() as tmp:
        for y in (2019, 2020, 2021):
            (Path(tmp) / f"Alice_Springs_{y}.csv").symlink_to((raw_dir / f"Alice_Springs_{y}.csv").resolve())
        df_a = load_dkasc(tmp)
        results.append(compare("A: prior pipeline as-was (clipped DKASC PR)", te_net(df_a), prior, len(df_a)))

        gti = pd.concat([pd.read_csv(Path(tmp) / f"Alice_Springs_{y}.csv", usecols=["timestamp", GTI],
                                     parse_dates=["timestamp"], index_col="timestamp") for y in (2019, 2020, 2021)])
        gti = gti[~gti.index.duplicated()].resample("15min").mean()[GTI]
        keep = gti.reindex(df_a.index) >= 50
        df_b = df_a[keep.to_numpy()]
        results.append(compare("B: prior pipeline, tilted-sensor outage rows dropped", te_net(df_b), prior, len(df_b)))

    m = pd.read_parquet(ROOT / cfg["data"]["master_path"])
    m = m[m.index.year <= 2021]
    nodes = [n["node"] for n in cfg["nodes"]]
    power = m[[f"p_{n}" for n in nodes]].set_axis(nodes, axis=1)
    results.append(compare("C1: new master, power", te_net(power), prior, len(power)))
    norm = power.div(m["ghi"], axis=0)
    results.append(compare("C2: new master, power / GHI", te_net(norm), prior, len(norm)))

    out = ROOT / "results" / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "prior_result_check.json").write_text(json.dumps(results, indent=2))
    for r in results:
        print(f"{r['run']:<58} rows={r['rows']:>6}  rho={r['spearman_net_vs_prior']:+.2f}  "
              f"source={r['top_source']}  sink={r['top_sink']}")
    print("\nprior saved: source", prior['net'].idxmax(), " sink", prior['net'].idxmin())


if __name__ == "__main__":
    main()
