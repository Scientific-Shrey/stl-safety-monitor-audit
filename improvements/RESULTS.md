# Improvement: monitors that can't cheat on run length

Paper: Nesterini et al., "Mining Specifications for Predictive Safety Monitoring", ICCPS 2025.
Builds on `../reproduction/` (our evaluator and miner) and `../extensions/RESULTS.md`, which found that the paper's monitors partly learn **run length**: crash simulations stop at the crash, so crash runs are judged on shorter prefixes. Written Oct 27, 2026.

## Bottom line

- **The fix works.** We changed two things: how training examples are cut, and the formula grammar. We also chose the alarm threshold on training runs. Step by step on Lead-Follower, our monitors false-alarm on **1% of safe runs** (paper's monitors: **80%**). They flag **half of all crashes at least 1 s ahead** (median warning 1.9 s), and the alarm is still on at the crash in 74% of crash runs. Online F1 goes from 0.36 to **0.65**.
- **Traffic Cones is much harder, but we went from chance to clearly above it.** Online, the paper's monitors are at chance (AUC 0.46, 100% of safe runs false-alarm). Ours reach AUC 0.79–0.86 and false-alarm on 11–23% of safe runs while flagging 60–70% of crashes 3.2 s or more ahead. Online F1 goes from 0.11 to 0.31–0.36. The black-box reference does no better online (F1 0.28).
- **Fair offline F1 roughly doubles or triples.** It goes from 0.45 to 0.69 (LF) and from 0.12 to 0.41–0.45 (TC).
- **Negative result (honest):** on the paper's own test protocol our monitors score *lower* than the paper's (LF 0.74 vs 0.84, TC 0.59–0.76 vs 0.83). That is expected: that protocol rewards the length shortcut, and the length-only rule beats everyone on it (0.91 / 0.98).
- **Fixing the data alone is not enough for online use.** Length-matched training fixes the fair offline test in both scenarios. On Traffic Cones, though, those monitors are *worse than chance* step by step (online AUC 0.09–0.34). They only work after we also add "stay quiet" examples from random points of safe runs.
- **There is still headroom in Lead-Follower.** A gradient-boosted tree classifier on the same signals and training examples reaches fair F1 0.83 and online F1 0.74. Our STL monitors reach 0.69 and 0.65, but they are human-readable.
- **Smoothing helps under noise.** With a 5-step moving average, LF online F1 at noise 0.5σ is 0.60 instead of 0.36. TC online AUC at 0.5σ is 0.84 instead of 0.72.

## What we changed

| | Paper | Ours |
|---|---|---|
| Crash-run training example | prefix ending h steps before the crash | same |
| Safe-run training example | prefix ending h steps before the end of the run (so always longer than crash prefixes) | **length-matched**: cut at a time drawn from the crash runs' judgement times; plus 3 cuts at random times ("stay quiet here") |
| Extra positives | none | 2 more cuts per crash run, 0.5h and 1h earlier (TC batches only have about 11 crash runs) |
| Grammar | `G`, `F`, `G[a:end]`, `F[a:end]` over the *whole* prefix (absolute time windows) | **past-time, bounded**: `H[a] φ` (φ held for each of the last a steps) and `O[a] φ` (φ held at some point in the last a steps), a ≤ 3 s (300 steps LF, 100 steps TC). A verdict depends only on the last few seconds, never on absolute time or run length. |
| Alarm threshold | TRV sum < 0 | sum < θ, with θ chosen on the **training** runs (one θ for the offline test, one for online use) |
| TRV sum | raw units (mixes metres, pixels, km/h) | each formula's robustness in its batch's normalised units |
| Everything else | | unchanged: 10 batches of 200 training runs, 1 formula each, length ≤ 7, simulated annealing + Powell, the authors' cost function and stopping rule |

The past-time formulas are also cheap to run online. One pass of sliding min/max gives the verdict at every step. Mining took about 1 min (TC) and 5.5 min (LF) per 10-formula ensemble, with 4 running in parallel on 4 cores. The paper reports 1.3 h and 16 h.

Example mined formulas (`results/*/pt_online/`). A formula is a safety property: satisfied = fine, violated = alarm.

- TC: `speed < 15` (km/h). Several ensembles find this on their own: cars that approach the cones fast are the ones that crash.
- TC: `(speed < 15.25) and (Δbox1_size(10) < 10510) and O[24](box1_size < 7817)`
- LF: `H[298]( blob1_size < 52.2 and H[168]( black_pixels < 68.2 or dist_sensor < 9.47 ) )`: alarm when the lead car's blob has looked too big at any point in the last 3 s.
- LF: `black_pixels < 48.0`

## Variants we compared (10 ensembles each, same seeds as the paper)

| Name | Grammar | Training data |
|---|---|---|
| Paper's shipped monitors | paper | paper (shipped formulas, not re-mined) |
| `paper_matched` | paper | length-matched |
| `pt_matched` | past-time | length-matched |
| **`pt_online` (ours)** | past-time | length-matched + "stay quiet" cuts + extra positives |
| `pt_online_ma5` | past-time | as `pt_online`, with a 5-step causal moving average on sensor signals at training and test time |
| Black-box reference | boosted trees on the current value + mean/min/max over the last 3 s of the same 10 signals | as `pt_online` (fit on 1000 training runs, threshold chosen on the other 1000) |
| Length-only rule | "alarm if the prefix is shorter than X", X from training | – |

## Results

Three tests:

- **Paper's test:** crash runs judged h steps before the crash, safe runs h steps before their end. Threshold 0, as in the paper.
- **Fair offline test:** crash runs as before. Each safe run is judged at every length at which crash runs are judged, and the false-alarm rate is averaged. Threshold chosen on training runs for best F1.
- **Step by step (online):** the monitor runs at every step. A crash counts as caught if the first alarm comes at least h steps early (1.0 s LF, 3.2 s TC). A safe run counts as a false positive if it has *any* alarm. Threshold chosen on training runs for best online F1.

Mean ± sd over 10 ensembles. AUCs are threshold-free.

### Lead-Follower (69 crash, 331 safe test runs)

| Method | Paper's test F1 | Fair F1 | Fair AUC | Online F1 | Online AUC | Safe runs with a false alarm | Crashes flagged ≥ 1 s ahead | Alarm on at crash |
|---|---|---|---|---|---|---|---|---|
| Length-only rule | **0.91** | 0.29 | – | can't run online | – | – | – | – |
| Alarm on every run | 0.29 | 0.29 | 0.50 | 0.29 | 0.50 | 100% | 100% | 100% |
| Paper's shipped (thr. 0) | 0.84 ± 0.12 | 0.45 ± 0.14 | 0.58 | 0.36 ± 0.14 | 0.55 | 80% | 89% | 82% |
| Paper grammar, matched data | 0.64 ± 0.03 | 0.66 ± 0.03 | 0.76 | 0.57 ± 0.14 | 0.69 | 21% ± 40% | 59% | 50% |
| Past-time, matched data | 0.73 ± 0.09 | 0.72 ± 0.06 | 0.81 | 0.65 ± 0.02 | 0.80 | 1% | 50% | 72% |
| **Ours (`pt_online`)** | 0.74 ± 0.10 | 0.69 ± 0.05 | 0.83 | **0.65 ± 0.01** | 0.79 | **1%** | 50% | 74% |
| Ours + moving average | 0.73 ± 0.14 | 0.71 ± 0.06 | 0.81 | 0.65 ± 0.00 | 0.77 | 1% | 50% | 71% |
| Black-box reference | 0.90 ± 0.02 | 0.83 ± 0.01 | 0.98 | 0.74 ± 0.04 | 0.94 | 2% | 63% | 77% |

With our online threshold, the median warning (alarm continuously on until the crash) is **1.9 s** for crashes we catch. In LF, length-matching alone already does most of the work, and the "stay quiet" examples change little.

### Traffic Cones (23 crash, 377 safe test runs)

| Method | Paper's test F1 | Fair F1 | Fair AUC | Online F1 | Online AUC | Safe runs with a false alarm | Crashes flagged ≥ 3.2 s ahead | Alarm on at crash |
|---|---|---|---|---|---|---|---|---|
| Length-only rule | **0.98** | 0.11 | – | can't run online | – | – | – | – |
| Alarm on every run | 0.11 | 0.11 | 0.50 | 0.11 | 0.50 | 100% | 100% | 100% |
| Paper's shipped (thr. 0) | 0.83 ± 0.27 | 0.12 ± 0.01 | 0.46 | 0.11 ± 0.00 | 0.46 | 100% | 98% | 15% |
| Paper grammar, matched data | 0.19 ± 0.17 | 0.32 ± 0.07 | 0.81 | 0.13 ± 0.04 | 0.34 | 86% | 91% | 83% |
| Past-time, matched data | 0.13 ± 0.05 | 0.39 ± 0.07 | 0.86 | 0.11 ± 0.01 | 0.09 | 95% | 98% | 95% |
| **Ours (`pt_online`)** | 0.59 ± 0.29 | 0.41 ± 0.10 | 0.87 | **0.31 ± 0.10** | 0.79 | **23%** | 70% | 13% |
| **Ours + moving average** | 0.76 ± 0.24 | **0.45 ± 0.05** | 0.89 | **0.36 ± 0.02** | **0.86** | **11%** | 60% | 0% |
| Black-box reference | 0.65 ± 0.00 | 0.59 ± 0.05 | 0.96 | 0.28 ± 0.04 | 0.87 | 14% | 52% | 0% |

How to read TC:

- Our TC alarms come early (median 6–7 s before the crash), while the car approaches the cones too fast, and then switch off. So the alarm is rarely still on at the moment of the crash. It works as a "risky approach" warning, not an "impact imminent" warning. (`fig_alarm_over_time.png`, bottom right.)
- Online F1 stays low in absolute terms because of the base rate: 23 crashes against 377 safe runs that are each monitored for about 12 s. Even the black-box reference doesn't beat 0.28 here.
- With only 23 test crashes, sd is large. Differences under about 0.1 F1 between our variants are not meaningful.

### Sensor noise (`fig_noise.png`)

Same noise model as the extension: Gaussian noise on the raw sensor readings, σ = level × that signal's spread, derived signals recomputed. 2 seeds per level. Thresholds stay the ones chosen on clean training data.

| Online F1 / online AUC | σ = 0 | 0.2 | 0.5 | 1.0 |
|---|---|---|---|---|
| LF, ours | 0.65 / 0.79 | 0.64 / 0.79 | 0.36 / 0.77 | 0.29 / 0.74 |
| LF, ours + MA5 | 0.65 / 0.77 | 0.65 / 0.76 | **0.60** / 0.75 | 0.40 / 0.73 |
| TC, ours | 0.31 / 0.79 | 0.20 / 0.80 | 0.13 / 0.72 | 0.10 / 0.60 |
| TC, ours + MA5 | 0.36 / 0.86 | 0.32 / 0.86 | 0.21 / **0.84** | 0.15 / 0.78 |

- In LF the ranking ability (AUC) barely moves. F1 drops because the clean threshold stops fitting, and smoothing fixes most of that.
- In TC, smoothing keeps AUC at 0.84 under 0.5σ noise (vs 0.72 without), but F1 still falls. Re-choosing the threshold on noisy training runs would be the next step.
- For comparison, the extension found the paper's LF monitors fall from F1 0.84 to 0.49 at 0.5σ on the paper's own test.

## Figures (slide-ready, 200 dpi)

- `fig_headline_f1.png`: F1 of every method under the three tests, both scenarios. The one-slide summary.
- `fig_alarm_over_time.png`: share of runs with the alarm on over time, safe vs crash runs. Top: the paper's monitors (the alarm follows a timetable, and safe and crash curves overlap). Bottom: ours (safe runs stay near zero).
- `fig_roc_online.png`: step-by-step trade-off curves (crashes flagged ahead vs safe runs with any false alarm).
- `fig_roc_fair.png`: the same for the fair offline test.
- `fig_noise.png`: AUC vs sensor noise, with and without the moving average.

## Caveats

- **Thresholds come from training runs.** Each formula was mined on one of the 10 training batches, so these runs are about 90% unseen per formula, but not fully held out. The boosted-tree reference uses a clean 50/50 split.
- **Shortcuts we took to save time.** For the paper-grammar methods on LF, the threshold was chosen on every 4th training run, and the step-by-step check runs every 10 steps (0.1 s) instead of every step. All other methods are checked at every step.
- **The fair test reuses safe runs.** Each safe run is judged at several lengths, so it gives a false-alarm *rate*, not counts of independent runs. This is the same method the extension used.
- **Same mining loop, same simplification.** Our miner is the reproduction's re-implementation, which leaves out the authors' syntax-guided mutation moves. The paper's shipped monitors were mined with the full method, so part of any gap could come from that. The comparison between our own variants is apples to apples.
- **Small TC test set.** Only 23 crash runs, so TC numbers carry large uncertainty.
- **Noise model.** We used one noise model (i.i.d. per frame) and one smoothing window (5 steps).

## Files and how to re-run

- `code/cache_data.py <case> <out.pkl>`: loads all 2,000 training and 400 test runs once (about 1 min).
- `code/mine_fair.py <case> <variant> <1..10> [--grammar pt|paper] [--online 3] [--pos 2] [--ma 5]`: mines one ensemble.
- `code/evaluate.py <case> <variant|shipped|gb> [--noise σ --seed s] [--ma 5]`: evaluates one method under all three tests with three threshold choices (0, fair, online), and writes `eval/<case>/<tag>.json`.
- `code/baselines.py`: length-only and always-alarm. `code/make_figs.py`: all figures.
- `code/ptstl.py`: the past-time STL evaluator (with a self-test). `code/prep.py`: noise and moving average. `code/gb.py`: the black-box reference.
- `results/<case>/<variant>/ensemble_N.json`: every mined formula, with its normalisation ranges, training cost and a readable version.
- The code expects the authors' repo at `/home/claude/src/ObSTLearn`, via a sparse checkout of `RESULTS/*/original`, `data/*/final_datasets/testing_*` and `data/*/final_datasets/training_main` (about 2.4 GB). Only numpy, scipy, pandas, matplotlib and scikit-learn are needed.
