# Reproducing "Mining Specifications for Predictive Safety Monitoring" (Nesterini et al., ICCPS 2025)

CS637 project. Written Oct 27, 2026.

## Bottom line

- **Re-evaluation: exact.** We rewrote the STL evaluator and the trace loader ourselves, then ran all 1,600 formulas the authors ship (16 settings × 10 ensembles × 10 formulas) on their 400 test runs per case study. Every confusion matrix matches the authors' own log files: 1,600 of 1,600 single formulas, and 160 of 160 ensembles for each of MV, TRV and LRV. So every number in the paper's RQ2 and RQ3 plots is reproduced exactly from the shipped artifacts.
- **Re-mining: the main claim holds, the exact numbers do not.** We re-implemented the mining loop and mined 30 new ensembles per case study. On Lead-Follower, TRV beats MV and AV, as in the paper, but our TRV F1 is lower (0.74 vs 0.84). On Traffic Cones, our monitors score *higher* than the paper's (TRV F1 0.96 vs 0.83), and MV does as well as TRV there.
- **Mining is fast.** One 10-formula ensemble takes about 1 minute (Traffic Cones) and 3 minutes (Lead-Follower) on one CPU core here. The paper reports 1.3 h and 16 h.
- **Things we found that the paper doesn't say** (good material for the critique slide):
  1. The test data has a **length shortcut**. Unsafe simulations stop at the crash, so unsafe test traces are shorter. A rule that only looks at trace length gets F1 0.98 on Traffic Cones and 0.92 on Lead-Follower. Many mined formulas (ours and theirs) use windows anchored at fixed time steps such as `always[200:end]`, and many Traffic Cones ensembles score exactly 0.978, the length rule's score: 5 of the authors' 10, and 23 of our 30.
  2. **MV is handicapped by a tie rule in the code.** With 10 formulas, a 5–5 vote counts as "safe" on unsafe runs but as "unsafe" on safe runs, so a tie is always scored as a mistake. With a plain majority rule, Traffic Cones MV goes from 0.67 to 0.80 F1, which narrows TRV's lead (0.83).
  3. **TRV can get a free pass.** When one formula gives +∞ and another −∞ (empty time window on a short trace), the sum is NaN and the code counts it as correct either way. In the main Lead-Follower setting this happens on 3 verdicts across the 10 ensembles and changes F1 by under 0.01, but in some RQ3 settings it adds up to 0.08 (Traffic Cones, 1000 training runs: 0.87 vs 0.79).
  4. **The cost function in the code is class-balanced.** It adds the false-alarm *rate* and the missed-violation *rate* (each over its own class), plus half the mean robustness of the mistakes. That is what makes it work on 5–15% unsafe data, and it is worth stating explicitly.

## What was re-run and what was not

| Paper item | Status | How |
|---|---|---|
| RQ2: AV / MV / TRV / LRV on LF and TC | Reproduced exactly | Shipped formulas, our evaluator (Table A, Fig. 1 left halves) |
| RQ3: horizon 50/100/150, imbalance, training size | Reproduced exactly | Shipped formulas, our evaluator (Table C, Fig. 2) |
| Mining from scratch | Re-run with our own implementation | 30 ensembles per case (Table B, Fig. 1 right halves) |
| Table 1: mining time | Re-measured for our miner | 1.0 min (TC), 3.2 min (LF) per ensemble vs 1.3 h and 16 h |
| RQ1 baselines (MV-dt, STL-dt, STL-enum) | **Not reproduced** | Their code is not in the repo |
| Webots / Scenic simulations | **Not re-run** | We use the 4 GB of traces the authors ship |

We did not run the authors' own Python code. Installing their pinned RTAMT branch from GitHub was blocked in our environment, so we re-implemented the parts we needed, reading their source to copy each detail. Getting an exact match on all 1,600 formulas shows the re-implementation is faithful.

## Results

### Table A. RQ2, shipped formulas re-evaluated (mean ± sd over 10 ensembles, unsafe = positive class)

| Case | Metric | AV | MV | TRV | LRV |
|---|---|---|---|---|---|
| Lead-Follower | F1 | 0.57 ± 0.07 | 0.64 ± 0.04 | **0.84 ± 0.12** | 0.84 ± 0.13 |
| Lead-Follower | precision | 0.74 ± 0.11 | 0.93 ± 0.04 | 0.95 ± 0.03 | 0.95 ± 0.03 |
| Lead-Follower | recall | 0.52 ± 0.06 | 0.48 ± 0.04 | 0.77 ± 0.18 | 0.77 ± 0.19 |
| Traffic Cones | F1 | 0.55 ± 0.11 | 0.67 ± 0.25 | **0.83 ± 0.27** | 0.73 ± 0.36 |
| Traffic Cones | precision | 0.48 ± 0.12 | 0.57 ± 0.28 | 0.81 ± 0.32 | 0.71 ± 0.39 |
| Traffic Cones | recall | 0.88 ± 0.06 | 0.95 ± 0.02 | 0.97 ± 0.02 | 0.87 ± 0.29 |

These equal the authors' `average_results.txt` to every digit. Lead-Follower TRV catches 53.4 of 69 unsafe runs on average, as in the paper.

### Table B. Our re-mined ensembles (mean ± sd)

| Case | Ensembles | AV F1 | MV F1 | TRV F1 | LRV F1 | TRV precision | TRV recall | Minutes per ensemble |
|---|---|---|---|---|---|---|---|---|
| Lead-Follower | 30 | 0.62 ± 0.04 | 0.65 ± 0.01 | **0.74 ± 0.13** | 0.73 ± 0.14 | 0.95 ± 0.02 | 0.63 ± 0.20 | 3.2 |
| Traffic Cones | 30 | 0.79 ± 0.10 | 0.96 ± 0.07 | **0.96 ± 0.03** | 0.95 ± 0.09 | 0.97 ± 0.07 | 0.96 ± 0.01 | 1.0 |

With only the 10 ensembles that use the authors' seeds: LF TRV 0.77 ± 0.14, TC TRV 0.94 ± 0.05. The seeds don't give the same formulas as theirs, because our random choices are drawn differently.

Lead-Follower TRV is bimodal in both their runs and ours: an ensemble scores either about 0.65 (catches ~34 of 69) or 0.9–0.96. Ours land in the low mode more often (21 of 30), which explains the lower mean. A likely reason is that we left out the authors' syntax-guided "loosen/strengthen" moves, which is our main simplification.

### Table C. RQ3, shipped formulas re-evaluated (TRV F1, mean ± sd)

| Setting | Lead-Follower | Traffic Cones |
|---|---|---|
| Horizon h = 50 | 0.87 ± 0.13 | 0.98 ± 0.00 |
| Horizon h = 100 (main) | 0.84 ± 0.12 | 0.83 ± 0.27 |
| Horizon h = 150 | 0.87 ± 0.11 | 0.89 ± 0.26 |
| Unsafe share 2.5 / 5 / 10 / 15 % | –, 0.82, 0.87, 0.84 | 0.87, 0.83, 0.79, – |
| Training runs 500 / 1000 / 1500 / 2000 | 0.71, 0.77, 0.84, 0.84 | 0.88, 0.87, 0.86, 0.83 |

The paper's conclusion holds: TRV is fairly stable across horizon and imbalance, and only Lead-Follower clearly gains from more data. With 10 ensembles and only 23 unsafe Traffic Cones test runs, standard deviations are large (0.23–0.33), so differences of a few points are not meaningful. Full table with MV and AV: `figs/tables.md`.

### Table D. How much the voting code matters (main setting, F1)

| Case | MV as coded | MV, plain majority | TRV as coded | TRV, NaN = no alarm |
|---|---|---|---|---|
| Lead-Follower | 0.64 | 0.64 | 0.84 | 0.84 |
| Traffic Cones | 0.67 | 0.80 | 0.83 | 0.83 |

### Figures (in `figs/`)

- `fig1_rq2_ensembles.png`: F1 of AV/MV/TRV/LRV, the authors' formulas next to our re-mined ones, both case studies.
- `fig2_rq3_sensitivity.png`: TRV F1 vs horizon, imbalance and training size.
- `fig3_voting_details.png`: Table D as a chart.

The length-shortcut chart and the warning-time and noise experiments are in the extensions folder: `/mnt/project-files/predictive-monitoring/extensions/RESULTS.md`.

## How the re-implementation works

| File | What it does |
|---|---|
| `stl.py` | Parses the authors' formula strings and computes discrete-time STL robustness with NumPy (sliding-window min/max). Time = sample index, bounds rounded like theirs, `end_trace` = trace length, empty windows give −∞ / +∞. Has a `boolean=True` mode that mimics RTAMT's strict satisfaction check (`x < c` with x = c counts as violated). The authors use that strict check for AV and MV, and plain robustness (0 counts as satisfied) for TRV and LRV. |
| `loaders.py` | Rebuilds each run as the authors do: 26 (LF) or 33 (TC) signals, fills unknown values from the nearest neighbour, labels the run with the system spec (LF: `G(5 < d < 15)`, TC: `G(min cone distance > 0.75)`), then cuts the last h = 100 steps. Gets the same 331/69 and 377/23 safe/unsafe test split. |
| `reevaluate.py` | Evaluates every shipped formula and ensemble, checks each result against the authors' logs, and stores per-trace robustness values. |
| `mine.py` | Our miner, following the authors' scripts: batches of 200 consecutive training runs (natural unsafe share), per-batch min-max normalisation, the authors' grammar (G, F, G[a:end], F[a:end], and, or, not, `x_k < c` over 10 observable signals each), length ≤ 7, Powell's method with their settings, simulated annealing with their temperature schedule, at most 50 changes per formula, and their stopping rule and cost function. Simplification: mutations replace a random subtree. The authors also use syntax-guided rules. |
| `evaluate_remined.py` | Scores our mined ensembles on the same test runs with the same rules. |
| `make_figures.py` | Figures and `figs/tables.md`. |
| `results/` | Re-evaluation results (`reevaluation_results.json`), and all 60 re-mined ensembles with their formulas and scores. |

| `run_all.sh` | Runs the whole pipeline end to end (steps below). |
| `requirements.txt` | Python packages: numpy, pandas, scipy, matplotlib. |

### How to run it

You need git and Python 3.9 or newer.

```
pip install -r requirements.txt
bash run_all.sh ./work 30 4     # work folder, ensembles per case, parallel jobs
```

`run_all.sh` does four things:

1. **Gets the authors' repo and data.** It clones `https://github.com/eleonoranesterini/ObSTLearn` with a sparse checkout. This fetches their code, all learned formulas and result logs (`RESULTS/`), the test traces (about 400 MB) and the two `training_main` folders (about 1.9 GB, only needed for mining). The full repo is 4.2 GB.
2. **Re-evaluates the shipped formulas** (`reevaluate.py`, about 1.5 minutes). It prints a line per ensemble saying whether it matches the authors' logs.
3. **Re-mines the ensembles** (`mine.py`, then `evaluate_remined.py`). This takes 1 minute (Traffic Cones) or 3 minutes (Lead-Follower) per ensemble per core, so 30 + 30 ensembles on 4 cores take about 30 minutes. Ensembles 1–10 use the authors' seeds.
4. **Draws the figures and tables** (`make_figures.py`).

To run a step by hand:

```
python3 reevaluate.py <repo> <out>
python3 mine.py <repo> <out> <ensemble 1..30> traffic_cones|lead_follower
python3 evaluate_remined.py <repo> <mined-dir> <case> <out.json>
python3 make_figures.py <reeval>/results.json <eval_tc.json> <eval_lf.json> <fig-dir>
```

Our own outputs from Oct 27 are already in `results/` and `figs/`, so nothing needs re-running to make slides.

## What our implementations do right now

There are three pieces of code in the project. They model different systems.

**1. The team notebook (`notebook/CS637_Project_with_mining.ipynb`): a heated chamber.** This is our own new use case, not the paper's system. A heater warms a chamber: T(t+1) = T(t) + 2.5·u(t) − 0.03·(T(t) − T_ambient) + noise, over 100 steps. The heater input u switches every 8 steps between 0, 0.4, 0.8 and 1.0 at random. Ambient temperature is about 25 °C, and the start temperature is 35–65 °C. A run is unsafe if the true temperature ever reaches 80 °C. The monitor sees the sensor temperature, the heater input and the ambient temperature, and it must predict from the first 30–90 steps whether the run will become unsafe. Sections 10–18 implement the paper's method (normalisation, STL mining with simulated annealing and Powell, 10-formula ensembles, AV/MV/TRV/LRV), add a prefix-length sweep with warning times, and add a sensor-noise test. One caveat for the slides: with the default settings (no sensor noise, no delay), the "observable" sensor temperature *is* the true temperature, so the monitor can see the safety variable directly. The paper's point is that it can't. Turning on sensor noise or delay, as Section 17 does, fixes that.

(The team's earlier Colab, "STL_Predictive_Safety_Monitoring.ipynb", models a similar battery/thermal system with an enumerative miner and a decision-tree baseline. The notebook above supersedes it.)

**2. This reproduction (`reproduction/`): the paper's two self-driving scenarios.** It uses the authors' recorded Webots simulations, so no simulator runs. Lead-Follower: a car follows a black lead car using its camera, and it must keep the true distance between 5 and 15 m. The monitor only sees camera and sensor values such as black-pixel counts, blob sizes, estimated angle and distance, heading and speed. Traffic Cones: a car must change lanes around cones near a broken-down car, and it must stay more than 0.75 m from every cone. The monitor sees steering, speed, the estimated cone distance, CNN bounding-box counts and sizes, and orange-pixel blob counts and sizes. In both cases the monitor sees each run minus its last 100 steps and predicts whether a violation happens in that cut-off part.

**3. The extensions (`extensions/`, from the warning-time and noise thread).** These use the same driving data and the code in this folder. They measure how early the shipped monitors raise an alarm when run step by step, how many false alarms they raise over time, how they degrade with sensor noise, and the length shortcut described above.
