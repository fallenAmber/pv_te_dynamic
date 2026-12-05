# Do solar panels warn each other before they fail?

Code, results and report for our SSIE 641 project (Advanced Topics in Network Science, SSIE, Binghamton University, Fall 2026).

Md Tohidul Islam and Mazaher Kabiri

## The idea

Twelve PV systems sit side by side at the DKASC solar centre in Alice Springs, Australia. They share the same sun, the same clouds and the same dust. So on a normal day they move together.

We wanted to know if a system that is about to fail starts to fall out of step with its neighbours first. To find out, we built a network every week. Each system is a node. An edge from one system to another means its output helps predict the other's next reading, after taking the weather out. We measured that with conditional transfer entropy. Then we raised an alarm when a system's place in the network changed more than usual for that kind of weather.

## What we found

It didn't beat the simple check operators already use.

We tuned everything on 2019 and 2020, locked the settings with the git tag `v1.0-locked`, and ran the test on 2021 and 2022 exactly once. Those two years hold three real inverter faults. Our detector "caught" all three, but it raised so many alarms that a random alarm would have landed near a fault about 91% of the time. Its first alarm was never on the broken system. The weather-corrected performance ratio did better.

We also found out why. The estimator puts each signal into rank bins, and ranks don't care about size. If a system loses 30% of its output, every reading keeps its rank, so the network doesn't move. A dead inverter that still reports tiny noise looks like an ordinary noisy system.

The networks still told us two things about the site:

- With 12 nodes, degree explains most of the structure. Triangle counts and degree correlation follow degree-preserving random networks closely.
- The number of edges we can detect follows the weather. Clear, dry weeks give far more edges than cloudy ones. A second site in Las Vegas shows the same pattern.

The full story is in [`report/final_report.pdf`](report/final_report.pdf).

![Method](report/figures/method_pipeline.png)

## What's in here

```
config/config.toml   every setting in one place
preprocessing/       builds the 15-minute dataset and the event list
te/                  conditional TE estimator, synthetic check, feasibility runs
networks/            the three network sequences and the degree-level analysis
detection/           node scores, injected faults, setting selection
baselines/           performance ratio and GraphScope
evaluation/          the held-out run and its metrics
extensions/          checks done after the lock (ablations, sensitivity, Las Vegas)
src/                 TE code from our earlier study, kept unchanged for comparison
tests/               unit tests
results/             outputs of every step
figures/             figures made by the scripts
notes/               the dated development log and the node-to-site map
report/              the final report and the script for the method figure
```

`notes/development_log.md` records every decision on the day we made it, including the things that didn't work. If you want to know why a setting is what it is, start there.

## Getting the data

The raw data isn't in this repository. Both sources are free to download.

- **DKASC Alice Springs**, yearly files for 2019 to 2022 from the [DKASC download page](https://dkasolarcentre.com.au/download?location=alice-springs). Put them in `data/raw/dkasc/` as `Alice_Springs_2019.csv` and so on.
- **NREL PVDAQ**, systems 34, 35, 1276, 1277 and 1278 (Andre Agassi Preparatory Academy, Las Vegas), from the public PVDAQ datasets on the Open Energy Data Initiative. Put each system in `data/raw/pvdaq/system_id=<id>/`. This is only needed for the Las Vegas check.

## Running it

We used Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
```

Then run the steps in order. The network sequences take the longest.

```bash
.venv/bin/python -m preprocessing.build_master
.venv/bin/python -m preprocessing.build_events
.venv/bin/python -m te.synthetic
.venv/bin/python -m te.prior_check
.venv/bin/python -m networks.build_sequences --seq cte
.venv/bin/python -m networks.build_sequences --seq ute
.venv/bin/python -m networks.build_sequences --seq pc
.venv/bin/python -m networks.explore
.venv/bin/python -m detection.build_scores
.venv/bin/python -m detection.inject
.venv/bin/python -m detection.select
.venv/bin/python -m evaluation.heldout --period test
```

The checks we added after the lock live in `extensions/`. Each script says how to run it at the top.

To see the exact code that produced the held-out results:

```bash
git checkout v1.0-locked
```

## Citing

If this is useful to you, please cite the report:

> Islam, M. T. and Kabiri, M. (2026). Dynamic conditional transfer-entropy networks for early warning of photovoltaic system disturbances. SSIE 641 course project, Binghamton University.

The earlier study this builds on:

> Islam, M. T., Wu, C., Wang, Y. and Wang, Y. (2026). Before the drop: Transfer entropy as an early-warning signal for photovoltaic system disturbances. Proceedings of the 11th IEOM North American Conference, Milwaukee, WI.

## License

MIT. See [LICENSE](LICENSE).
