# New case study: predictive monitor for adaptive cruise control + lane keeping

Written Oct 28, 2026. This is our own car system, built from scratch for the project, used as a second benchmark for the paper's method (*Mining Specifications for Predictive Safety Monitoring*, Nesterini et al., ICCPS 2025) and for our length-free improvement (`../improvements/RESULTS.md`).

**How it differs from the paper's Lead-Follower.** The paper's Lead-Follower is a Webots car following a lead car with a camera-based controller and a gap rule. Ours is a separate Python model with our own dynamics: two coupled controllers (ACC on radar, lane keeping on camera), hidden road friction, curves, cut-ins, stalled cars that the radar filters out until close, radar and camera dropouts, and a two-part safety rule (gap and lane departure). No code or data come from the paper's simulator.

## Headline

- **The paper's method finds the length shortcut again, even though every run lasts exactly 40 s.** Under the paper's protocol, safe runs are judged 1.5 s before the end of the run (at 38.5 s) and violating runs are judged earlier. 99 of the 100 mined formulas use `F[a:end]` / `G[a:end]`, for example `eventually[246.8:end_trace](...)`, which is true only if the prefix is longer than 247 steps. The result is a paper-protocol F1 of **0.99**, and a "prefix is short" rule gets **1.00**. On a fair test, or step by step, these monitors alarm on every safe run (fair F1 0.29, which is the "alarm on everything" level).
  So the shortcut comes from the **judging protocol**, not only from the simulator stopping at the crash. Not stopping our simulations at the violation was necessary, but it was not enough.
- **Our length-free monitors carry over to this new system unchanged.** On fair offline F1 they score **0.59 vs 0.50** for the paper's grammar on the same length-matched data (AUC 0.81 vs 0.75). Run step by step, only **10%** of safe 40 s drives get any false alarm, against **38%**. Alarms are on for **0.6%** of safe driving time, against **22%**. Online F1 is **0.40 vs 0.35**, and 38% of violations get a warning at least 1.5 s ahead (median 3.2 s).
- **Prediction is genuinely hard here, and we say so.** Even boosted trees on the same signals (not interpretable) reach only online F1 0.53 and fair F1 0.68. What is predictable is the **stalled car**: 97% are caught at least 1.5 s early. **Lead braking** is partly predictable (31% with ours, 70% with boosted trees). **Cut-ins and lane departures** are almost never caught 1.5 s ahead (2–3%), because they are sudden from the sensors' point of view.
- **Noise:** ours drops only from 0.40 to 0.35 online F1 at σ = 1 signal std. A 5-step moving average holds it at 0.38 and halves the false-alarm runs at that noise level (31% to 15%). The paper grammar on matched data falls to 0.28, with 74% of safe runs false-alarming.

## The system (`code/sim.py`)

| | |
|---|---|
| Step / run length | 0.1 s, **always 40 s** (400 steps). The simulation never stops at the violation. |
| Longitudinal | ACC time-gap policy on radar: $a = 0.23(d_{radar} - (4 + T_h v)) + 0.74\,\dot d_{radar}$, at most the cruise command, capped at the ACC comfort limits [−3.5, 2] m/s². Real deceleration is limited by μg. Actuator lag 0.3 s. Curve-speed advisor from camera curvature. |
| Lateral | Feed-forward on camera curvature plus PD on camera offset and heading (ω_n = 0.8 rad/s, ζ = 0.9). Steering lag 0.2 s. Lateral acceleration capped at 0.9 μg (the car understeers on ice). During a camera dropout the controller holds its last estimate. |
| Randomised per run | Scenario: follow 30%, lead brakes 40% (1.5–9 m/s², sometimes to a stop, sometimes stop-and-go), cut-in 20% (8–30 m ahead, up to 7 m/s slower, radar confirms it after 0.2–1.2 s), stalled car revealed when the lead changes lane 10% (the radar ignores stationary objects beyond 60–150 m). Also curves (120–600 m radius), cross-wind gusts, road μ ∈ {0.9, 0.6, 0.35}, driver time gap 1.0–2.2 s, radar dropouts (20% of runs), camera dropouts (30% of runs). |
| **Hidden safety rule** | $G(\text{gap} > 2\text{ m} \wedge \lvert y_{lat}\rvert < 0.9\text{ m})$ on the **true** state |
| Monitor's 10 signals | radar range, radar range-rate, ego speed, ego acceleration (IMU), throttle, brake, steering, camera offset, camera heading, camera confidence. All are noisy, and the radar reads 150 m when it has no target. |
| Hidden from the monitor | true gap, true lateral offset, μ, road curvature, lead speed |
| Data | 2000 training runs (seeds 0–1999), 1000 test runs (seeds 100000–100999). 17% violate the rule (paper's Lead-Follower: 15%): 168 test violations, 115 gap and 53 lane. Violations are spread over the whole 40 s (median 22 s). |

![example runs](fig_example_runs.png)

## Methods compared (same miner, same cost, same budget)

All STL monitors use the paper's mining loop (`code/mine.py`): 10 batches of 200 consecutive training runs, one formula per batch, per-batch min-max normalisation, simulated annealing over structure plus Powell over parameters, the authors' class-balanced cost, formula length ≤ 7. There are **10 ensembles per method** (seeds = the authors' Lead-Follower seeds). The prediction horizon is H = 15 steps (1.5 s).

| name | grammar | training examples |
|---|---|---|
| `paper` | paper: `G`, `F`, `G[a:end]`, `F[a:end]`, a ∈ [0.5, 30] s | paper protocol: violating run cut 1.5 s before the violation, safe run cut 1.5 s before its end |
| `paper_matched` | paper | safe run cut at a time drawn from the violating runs' cut times |
| `pt_online` (ours) | past-time `H[a]`, `O[a]`, a ≤ 3 s | length-matched cut, plus 3 "stay quiet" cuts at random times of each safe run, plus 2 extra positives (0.75 s and 1.5 s earlier) |
| `pt_online_ma5` (ours) | as above | as above, on 5-step moving-averaged sensor signals |
| `gb` (reference) | boosted trees on causal 3 s window features (value, mean, min, max) | same examples as `pt_online` |
| length-only | "alarm if the prefix is shorter than 385 steps" | threshold fitted on training runs |

Mining takes about 50 s per 10-formula ensemble on one core (the paper reports 16 h for Lead-Follower). That is why 10 ensembles per method fit into this project.

## Results on the 1000 test runs (mean ± sd over 10 ensembles)

Offline columns use the threshold chosen on training runs for fair F1. Online columns use the threshold chosen on training runs for online F1. The paper's own rule is alarm when TRV < 0. "Online F1" counts a violation as caught only if the first alarm comes ≥ 1.5 s early, and counts every safe run with any alarm as a false positive.

| method | paper-protocol F1 | fair F1 | fair AUC | online F1 | caught ≥ 1.5 s early | median warning [s] | safe runs with any false alarm | safe time alarmed |
|---|---|---|---|---|---|---|---|---|
| length-only rule | **1.00** | 0.29 | | n/a | | | | |
| `paper` | 0.99 ± 0.01 | 0.29 ± 0.00 | 0.50 | 0.29 ± 0.00 | 1.00 | 24.0 | **1.00** | 0.96 |
| `paper_matched` | 0.50 ± 0.09 | 0.50 ± 0.04 | 0.75 | 0.35 ± 0.05 | 0.57 ± 0.24 | 7.4 | 0.38 ± 0.34 | 0.22 |
| **`pt_online` (ours)** | 0.66 ± 0.03 | **0.59 ± 0.03** | **0.81** | **0.40 ± 0.02** | 0.38 ± 0.05 | 3.2 | **0.10 ± 0.04** | **0.006** |
| `pt_online_ma5` | 0.65 ± 0.03 | 0.59 ± 0.04 | 0.80 | 0.40 ± 0.02 | 0.37 ± 0.04 | 3.3 | 0.10 ± 0.02 | 0.006 |
| `gb` (not STL) | 0.72 ± 0.02 | 0.68 ± 0.01 | 0.86 | 0.53 ± 0.02 | 0.47 ± 0.02 | 2.7 | 0.06 ± 0.01 | 0.001 |

"Always alarm" gives F1 0.29. The `paper` monitors' online "1.00 caught" is because they alarm all the time (96% of safe driving time). `paper_matched` catches more violations, but it alarms through a fifth of all safe driving, and it varies a lot between ensembles (sd 0.24 to 0.34).

![headline](fig_headline_f1.png)
![warning time and false alarms](fig_warning_time.png)

### AV / MV / TRV / LRV (offline, alarm when the vote says unsafe, threshold 0)

| method | AV | MV | TRV | LRV |
|---|---|---|---|---|
| `paper`: paper protocol / fair | 0.88 / 0.29 | 0.94 / 0.29 | 0.99 / 0.29 | 0.99 / 0.29 |
| `paper_matched`: paper / fair | 0.38 / 0.38 | 0.49 / 0.48 | **0.50 / 0.49** | 0.47 / 0.47 |
| `pt_online`: paper / fair | 0.56 / 0.49 | 0.62 / 0.55 | **0.66 / 0.57** | 0.64 / 0.55 |
| `pt_online_ma5`: paper / fair | 0.54 / 0.48 | 0.61 / 0.54 | **0.65 / 0.58** | 0.64 / 0.56 |

This confirms the paper's own finding on a new system: ensembles beat single formulas (AV), and **TRV is the best vote** in every row (tied with LRV for `paper`).

### What gets caught (online threshold, share caught ≥ 1.5 s early)

| violation | n | ours | boosted trees | paper grammar, matched |
|---|---|---|---|---|
| gap: stalled car | 50 | **0.97** | 0.95 | 0.98 |
| gap: lead brakes | 42 | 0.31 | **0.70** | 0.59 |
| gap: cut-in | 23 | 0.02 | 0.01 | 0.27 |
| lane departure | 53 | 0.03 | 0.02 | 0.29 |

The stalled-car danger shows up in the signals: the radar suddenly reads "no target" at speed after the lead car leaves, because stationary objects are filtered. Ours learns exactly this. A typical formula is `O[8]((cam_conf < 0.91 ∧ brake < 0.48) ∧ radar_range < 52.4)`: safe means "within the last 0.8 s the radar tracked something closer than 52 m while braking gently". Cut-ins and most lane departures (gust plus curve plus low friction, or a camera dropout) give little warning in the observable signals 1.5 s ahead. The paper grammar's higher numbers there come from alarms that stay on for long stretches, which is also why 38% of its safe runs false-alarm.

![by cause](fig_by_cause.png)

### Sensor noise (monitor's copy only; trained clean; mean of 2 noise seeds)

| σ (× signal std) | 0 | 0.2 | 0.5 | 1.0 |
|---|---|---|---|---|
| ours: online F1 / safe runs false-alarming | 0.40 / 10% | 0.40 / 11% | 0.38 / 17% | 0.35 / 31% |
| ours + MA5 | 0.40 / 10% | 0.40 / 10% | 0.39 / 12% | **0.38 / 15%** |
| boosted trees | 0.53 / 6% | 0.49 / 8% | 0.43 / 12% | 0.42 / 15% |
| paper grammar, matched | 0.35 / 38% | 0.34 / 43% | 0.30 / 58% | 0.28 / 74% |

Fair F1 behaves the same way: ours 0.59 → 0.56 (MA5: 0.58), boosted trees 0.68 → 0.63, paper grammar 0.50 → 0.42.

![noise](fig_noise.png)

## Limitations

- The simulator is ours and is not calibrated to a real car; its parameters were tuned only to get about 15–20% violating runs. Conclusions are about the method, not about real ACC safety.
- With H = 1.5 s, sudden events (cut-ins, gust-induced lane departures) are close to unpredictable from these signals. A longer horizon or extra signals (for example, adjacent-lane radar) would be needed for them.
- Our monitors give up some recall for far fewer false alarms. The trade-off can be moved with the threshold; we chose it for online F1 on training runs.
- Boosted trees are about 0.1 F1 better. That gap is the price of a 7-symbol readable formula.

## Files

- `code/`: `sim.py` (system), `data.py` (datasets, cache in `$ACC_CACHE`), `mine.py` (miner, 4 variants), `evaluate.py` (offline + online + boosted trees), `voting.py` (AV/MV/TRV/LRV), `baselines.py`, `prep.py` (noise / moving average), `stl.py` and `ptstl.py` (robustness), `make_figs.py`, and `run_all.sh` (the whole pipeline, about 1 h on 4 cores)
- `results/<variant>/ensemble_<n>.json`: every mined formula, in readable form and with normalisation ranges
- `eval/*.json`: all metrics, per ensemble, including the noise runs; `eval/summary_table.json`
- `ACC_LaneKeeping_Predictive_Monitoring.ipynb`: Colab-ready notebook that writes the same modules and reruns everything (saved with the outputs of one quick-mode run, whose numbers match the full run; quick mode with 3 ensembles per method takes about 17 min on 4 cores, 20–30 min on Colab; `FULL = True` for all 10)
