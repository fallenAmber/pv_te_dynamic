"""
config.py

Central configuration for the TE monitoring pipeline. Both DKASC and
PVDAQ pipelines build a Config object from here instead of hard-coding
paths or analysis parameters inline. Paths are resolved relative to
the project root by default -- override via environment variables or
by editing the dataclass fields directly.

Two shuffle-count presets are provided on purpose:
  - N_SHUFFLE_DEV  (100)  fast, for iterating during development
  - N_SHUFFLE_FINAL(1000) slow, for the frozen numbers that go in the
                          manuscript

Use `Config(..., n_shuffle=Config.N_SHUFFLE_DEV)` while developing and
switch to `N_SHUFFLE_FINAL` for the run that produces the results you
will actually report and freeze (see scripts/run_dkasc.py /
run_pvdaq.py --final flag).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    # ── shuffle-count presets ───────────────────────────────────────
    N_SHUFFLE_DEV: int = 100
    N_SHUFFLE_FINAL: int = 1000

    # ── site identity ───────────────────────────────────────────────
    site_name: str = "unnamed_site"
    data_dir: Path = PROJECT_ROOT / "data"
    output_dir: Path = PROJECT_ROOT / "outputs"

    # ── preprocessing ───────────────────────────────────────────────
    resample: str = "15min"          # pandas >=2.2 offset alias
    ghi_min: float = 100.0            # W/m^2 daytime threshold
    pr_clip: Tuple[float, float] = (0.0, 150.0)
    min_coverage: float = 0.70        # min fraction of valid daytime rows
    interpolate_limit: int = 4        # max consecutive steps to interpolate

    # ── discretization / TE ─────────────────────────────────────────
    n_bins: int = 6
    te_lag: int = 1                   # steps; with resample=15min -> 15 min
    n_shuffle: int = 100               # overridden per-run; see presets above
    alpha: float = 0.05

    # ── entropy rate ────────────────────────────────────────────────
    markov_order: int = 1
    window_days: int = 14

    # ── fault-adjacent analysis (DKASC only) ────────────────────────
    pre_fault_days: int = 7
    post_fault_days: int = 7
    buffer_days: int = 7

    # ── reproducibility ─────────────────────────────────────────────
    seed: int = 42

    def resolve(self) -> "Config":
        """Create output_dir/site_name and return self, for chaining."""
        (self.output_dir / self.site_name).mkdir(parents=True, exist_ok=True)
        return self

    @property
    def site_output_dir(self) -> Path:
        return self.output_dir / self.site_name


# ── DKASC-specific config ────────────────────────────────────────────

DKASC_GHI_COL = "101_DKA_WeatherStation_Global_Horizontal_Radiation"
DKASC_N_SYSTEMS = 12

# (date, description) -- 21 documented DKASC operational events,
# Nov 2019 - Dec 2021. Kept here (not hard-coded in analysis code) so
# the event list has exactly one source of truth.
DKASC_FAULT_EVENTS: List[Tuple[str, str]] = [
    ("2019-11-12", "System-wide outage"),
    ("2019-11-22", "Cleaning event"),
    ("2019-11-23", "Network outage"),
    ("2019-12-20", "Array restoration"),
    ("2020-03-06", "Weather station fault"),
    ("2020-04-05", "Network issue start"),
    ("2020-04-14", "Full outage"),
    ("2020-05-18", "Site removal"),
    ("2020-06-24", "General power outage"),
    ("2020-07-16", "Network switch outage"),
    ("2021-01-27", "Major data outage"),
    ("2021-02-17", "Restoration"),
    ("2021-03-24", "REC outage"),
    ("2021-03-26", "REC continuation"),
    ("2021-06-02", "Winaico outage"),
    ("2021-06-15", "Winaico restoration"),
    ("2021-08-19", "Metering failure"),
    ("2021-08-23", "Metering restoration"),
    ("2021-08-30", "Network+UPS outage"),
    ("2021-09-01", "Recovery"),
    ("2021-12-10", "Remediation"),
]

DKASC_MAJOR_FAULTS: List[Tuple[str, str]] = [
    ("2021-01-27", "Major data outage"),
    ("2019-11-12", "System-wide outage"),
    ("2021-08-30", "Network+UPS outage"),
]


def dkasc_config(n_shuffle: int = 100) -> Config:
    cfg = Config(
        site_name="dkasc",
        n_shuffle=n_shuffle,
    )
    cfg.data_dir = PROJECT_ROOT / "data" / "dkasc"
    return cfg.resolve()


# ── PVDAQ-specific config ────────────────────────────────────────────

# Andre Agassi Preparatory Academy, Las Vegas, NV
PVDAQ_SYSTEM_IDS: List[str] = ["34", "35", "1276", "1277", "1278"]
PVDAQ_SYSTEM_NAMES = {
    "34": "Bldg_A",
    "35": "Gym",
    "1276": "Bldg_B",
    "1277": "Bldg_C",
    "1278": "Bldg_D",
}
PVDAQ_POA_MIN = 100.0  # W/m^2, same daytime convention as DKASC's GHI filter


def pvdaq_config(n_shuffle: int = 100) -> Config:
    cfg = Config(
        site_name="pvdaq",
        n_shuffle=n_shuffle,
        pre_fault_days=0,   # PVDAQ has no documented event log -- N/A
        post_fault_days=0,
    )
    cfg.data_dir = PROJECT_ROOT / "data" / "pvdaq"
    return cfg.resolve()
