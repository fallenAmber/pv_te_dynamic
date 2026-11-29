"""Phase 3 check: edge density per window for each cached sequence, summarised by split.

Structural only: no event-centred views. The plan's check is that conditional-TE density is
well below complete; if it were near complete, conditioning would not be removing the driver.

Run:  .venv/bin/python -m networks.summarize
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from preprocessing.build_master import ROOT, load_config


def main() -> None:
    cfg = load_config()
    dev = set(cfg["data"]["dev_years"])
    rows = []
    for seq in ("cte", "ute", "pc"):
        f = ROOT / "results" / "networks" / f"{seq}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        N = len(z["nodes"])
        off = ~np.eye(N, dtype=bool)
        dens = z["adj"][:, off].mean(1)
        end_year = pd.to_datetime(z["window_end"]).year
        split = np.where(np.isin(end_year, list(dev)), "dev", "test")
        eff = np.nanmedian(z["w_eff"][:, off], axis=1)
        for s in ("dev", "test"):
            k = split == s
            rows.append({"sequence": seq, "split": s, "windows": int(k.sum()),
                         "density_median": round(float(np.median(dens[k])), 3),
                         "density_p10": round(float(np.quantile(dens[k], 0.1)), 3),
                         "density_p90": round(float(np.quantile(dens[k], 0.9)), 3),
                         "complete_windows": int((dens[k] > 0.95).sum()),
                         "median_eff_weight": round(float(np.median(eff[k])), 4),
                         "median_n": int(np.median(z["n"][k]))})
    t = pd.DataFrame(rows)
    out = ROOT / "results" / "phase3"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "edge_density_summary.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
