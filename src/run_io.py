"""Output provenance and common fault-analysis exports."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def input_inventory_digest(data_dir):
    """Detect changed input paths, sizes or mtimes when resuming a run."""
    data_dir = Path(data_dir)
    inventory = [(str(p.relative_to(data_dir)), p.stat().st_size, p.stat().st_mtime_ns)
                 for p in sorted(data_dir.rglob('*.csv'))]
    return hashlib.sha256(json.dumps(inventory).encode()).hexdigest()


def prepare_output_dir(path):
    path = Path(path).resolve()
    for name in ("pv_te_monitoring", "pv_te_monitoring_2"):
        original = PROJECT_ROOT.parent / name
        if path == original or original in path.parents:
            raise ValueError(f"Refusing to write into original project: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_metadata(path, df, *, site, data_dir, parameters, status):
    codes = list((PROJECT_ROOT / "src").glob("*.py")) + list((PROJECT_ROOT / "scripts").glob("*.py"))
    versions = {name: importlib.metadata.version(name) for name in
                ("numpy", "pandas", "scipy", "matplotlib", "seaborn")}
    content = {
        "status": status, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "site": site, "data_dir": str(Path(data_dir).resolve()),
        "input_inventory_sha256": input_inventory_digest(data_dir),
        "python": sys.version, "platform": platform.platform(), "packages": versions,
        "parameters": parameters, "rows": len(df), "systems": list(df.columns),
        "first_timestamp": str(df.index.min()), "last_timestamp": str(df.index.max()),
        "preprocessed_frame_sha256": hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest(),
        "code_sha256": {str(p.relative_to(PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(codes)},
    }
    Path(path).write_text(json.dumps(content, indent=2) + "\n")


def write_fault_outputs(result, systems, out_dir, *, lag_mode="elapsed"):
    from .plotting import plot_normal_vs_fault
    out_dir = prepare_output_dir(out_dir)
    row = {
        "mean_normal_TE": result.mean_normal, "mean_fault_TE": result.mean_fault,
        "delta_TE": result.delta_mean,
        "relative_increase_pct": 100 * result.delta_mean / result.mean_normal if result.mean_normal else np.nan,
        "welch_t": result.t_stat, "welch_p": result.t_pval,
        "ks_D": result.ks_stat, "ks_p": result.ks_pval,
        "n_normal_periods": result.label_counts.get("normal", 0),
        "n_fault_periods": result.label_counts.get("fault", 0),
        "n_buffer_periods": result.label_counts.get("buffer", 0),
        "n_normal_transitions": result.transition_counts["normal"]["valid_transitions"],
        "n_fault_transitions": result.transition_counts["fault"]["valid_transitions"],
        "lag_mode": lag_mode, "label_rule": "union_fault_priority",
    }
    pd.DataFrame([row]).to_csv(out_dir / "fault_adjacent_summary.csv", index=False)
    pairs = [(s, t) for s in systems for t in systems if s != t]
    table = pd.DataFrame(pairs, columns=["source", "target"])
    table["normal_TE"] = result.te_normal
    table["fault_TE"] = result.te_fault
    table.to_csv(out_dir / "fault_pair_TE.csv", index=False)
    pd.DataFrame.from_dict(result.transition_counts, orient="index").to_csv(out_dir / "fault_transition_counts.csv", index_label="class")
    plot_normal_vs_fault(result.te_normal, result.te_fault, out_dir,
                         result.t_stat, result.t_pval, result.ks_stat, result.ks_pval)
    return row
