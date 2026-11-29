# pv_te_dynamic

SSIE 641 project: dynamic conditional transfer-entropy networks for early warning of PV disturbances (DKASC Alice Springs, 12 systems, 2019–2022).
The plan lives in the "SSIE 641 Project Development Plan" doc; decisions are recorded in `notes/development_log.md`.

```
config/config.toml          single parameter file
preprocessing/              Phase 1: build_master.py, build_events.py
src/                        prior validated TE code (copied unchanged from pv_te_monitoring_updated)
data/raw/                   symlinks to the raw DKASC/PVDAQ files (not committed)
data/events.csv             event list with eligibility flags
results/phase1/             coverage table and build metadata
notes/                      development log, node-to-site map
```

Rebuild Phase 1:

```bash
.venv/bin/python -m preprocessing.build_master
.venv/bin/python -m preprocessing.build_events
.venv/bin/python -m pytest -q tests
```
