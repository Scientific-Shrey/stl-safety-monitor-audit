# Our extensions: warning time, false alarms, and sensor noise

Paper: Nesterini et al., "Mining Specifications for Predictive Safety Monitoring", ICCPS 2025.
Everything here uses the authors' own test traces (400 per scenario) and the 10 shipped TRV ensembles per scenario (100 learned formulas each) from github.com/eleonoranesterini/ObSTLearn, `RESULTS/*/original/`. Nothing was re-mined. Formulas are evaluated with the reproduction thread's evaluator (`../reproduction/stl.py`, `loaders.py`). At the paper's own cut point, that evaluator reproduces the authors' confusion matrices exactly. As a sanity check, our TRV F1 at the cut point is 0.84 (LF) and 0.83 (TC), the same as the paper.

## Setup and assumptions

- **Step length, derived from the traces.** Lead-Follower (LF) is **10 ms per step**: the `time` column advances by 10 (ms), and distance moved divided by speed gives 0.010 s. Traffic Cones (TC) is **32 ms per step**, which is Webots' default 32 ms basic time step (distance divided by speed gives 0.032 s). So the paper's horizon h = 100 steps is **1.0 s in LF and 3.2 s in TC**. The paper never states this.
- **Simulations stop at the crash.** In every LF crash run, and in 22 of 23 TC crash runs, the trace ends one step after the safety rule is first violated. The paper cuts the last h steps, so it judges each crash run exactly h steps before the crash.
- **Step by step ("online").** At every step k, we evaluate each formula at time 0 on the run so far, `trace[:, :k]`. This is the same thing the paper does, except the paper only does it once, at k = n − h. Crash runs are monitored up to the crash and safe runs over their full length. TRV raises an alarm when the sum of the 10 robustness values is below 0. A NaN sum (+inf plus −inf) counts as no alarm. Unlike the authors' code, this rule never looks at the true label.

## Finding 1: the benchmark has a trace-length shortcut

Crash runs stop early, so the prefix the paper evaluates is **shorter for crash runs than for safe runs**:

| | crash-run prefix (steps) | safe-run prefix (steps) | "prefix shorter than X" alone |
|---|---|---|---|
| LF | 543–1630 (median 1461) | 1556–1900 (median 1651) | **F1 0.92** (X = 1555), AUC 0.95 |
| TC | 198–248 (median 209) | 254–311 (median 279) | **F1 1.00** (X = 249), AUC 1.00 |

This rule uses no formula and no sensor data, and it beats the paper's TRV (0.84 / 0.83). The learned formulas look at the whole run so far, and many use absolute time windows such as `always[163:end_trace](…)` or `eventually[320:end_trace] always(n_black_pix < 37.6)`. So their verdict can depend on how long the run is.

**Fair test.** We judge every safe run at the same lengths at which crash runs are judged, and average over those lengths. We keep the crash-run results exactly as in the paper. (`fig_length_shortcut.png`)

| TRV, mean over 10 ensembles | paper protocol | safe runs cut at crash-run lengths |
|---|---|---|
| LF false-alarm rate on safe runs | 0.8% | **47%** |
| LF F1 | 0.84 ± 0.12 | **0.45 ± 0.14** |
| TC false-alarm rate on safe runs | 7.3% | **96%** |
| TC F1 | 0.83 ± 0.27 | **0.11** |

In LF, two of the ten ensembles (#6 and #7) do not rely on length. They score F1 0.65 under both protocols and give almost no false alarms online (2 of 331 safe runs). The eight ensembles with the best paper scores (0.88–0.95) are exactly the ones that fall apart under the fair test. TC has no ensemble that survives it.

## Finding 2: step by step, the monitors alarm on almost every safe run

`fig_alarm_over_time_*.png` shows the share of runs with the alarm on at each moment. In TC, the safe and crash curves are **identical for the first 8 s**: the alarm switches on and off on a timetable, not in response to what the car sees.

| TRV, mean over 10 ensembles | LF | TC |
|---|---|---|
| crash runs with an alarm at some point before the crash | 96% | 100% |
| ... of which at least h steps early | 89% | 98% |
| median time from first alarm to crash | 9.4 s | 4.3 s |
| crash runs with the alarm **still on at the moment of the crash** | 82% | **15%** |
| **safe runs with at least one false alarm** | **80%** | **100%** |
| median time of first false alarm | 6.4 s into the run | 5.5 s into the run |
| share of time the alarm is on during a safe run | 42% | 26% |

So "first-alarm" warning times look generous (several seconds), but they are not meaningful, because safe runs alarm just as early. In TC the alarm has usually switched **off** again by the time the car actually crashes. `fig_warning_time_*.png` shows both the first alarm and the "alarm stays on until the crash" warning time. The honest LF ensembles (#6 and #7) catch 54–56 of 69 crashes, with a median warning of **1.9 s**, and almost no false alarms.

**Cutoff sweep** (`fig_cutoff_sweep_*.png`). We sweep the TRV cutoff (alarm when the sum is below θ). Under the paper's one-check-per-run protocol, the curve looks excellent (AUC LF 0.85, TC 0.99), but the length-only rule matches or beats it. Run step by step, the same sweep gives a near-diagonal curve in both scenarios, close to chance: no cutoff catches crashes h steps early without falsely alarming on a matching share of safe runs.

## Finding 3: sensor noise

We add Gaussian noise to every observable signal the formulas read: camera and CNN outputs, distance sensor, ego speed, heading and steering. The noise standard deviation is set as a multiple of that signal's spread over the test set. We add it to the raw readings, so derived signals such as "change in pixel count over 50 steps" see it too. Ground-truth labels are untouched. Each setting uses 3 noise seeds × 10 ensembles, evaluated with the paper's protocol. (`fig_noise_f1.png`, numbers in `noise_summary.json`)

| TRV F1 at noise σ = | 0 | 0.1 | 0.2 | 0.5 | 1.0 | 2.0 |
|---|---|---|---|---|---|---|
| LF | 0.84 | 0.83 | 0.78 | **0.49** | 0.39 | 0.34 |
| LF + 5-step moving average | 0.84 | 0.84 | 0.84 | **0.77** | 0.54 | 0.41 |
| TC | 0.83 | 0.84 | 0.84 | 0.79 | 0.65 | 0.53 |
| TC + 5-step moving average | 0.82 | 0.82 | 0.82 | 0.82 | 0.78 | 0.69 |
| Single formula (AV), LF / TC | 0.57 / 0.55 | 0.53 / 0.52 | 0.47 / 0.49 | 0.38 / 0.41 | 0.35 / 0.35 | 0.33 / 0.29 |

- **LF breaks between 0.2σ and 0.5σ.** The failure is **false alarms**: precision drops from 0.95 to 0.39 while recall goes up. Formulas such as `always(n_black_pix < 67)` over a run of more than 1500 steps are violated by a single noisy frame. For reference, flagging every run as unsafe gives F1 ≈ 0.29.
- **Ensembles help.** TRV and LRV stay well above the average single formula at every noise level.
- **A 5-step causal moving average** (50 ms in LF, 160 ms in TC, usable online) roughly doubles the noise level LF can tolerate: F1 at 0.5σ goes from 0.49 to 0.77.
- **TC looks robust**, but that is mostly the length shortcut. Noise cannot change the length of a run.
- Noise on camera-derived signals alone gives almost the same curves as noise on all signals, so the camera signals dominate.
- Majority vote here uses a strict majority. The authors' code breaks 5–5 ties using the true label, which is why their MV F1 (TC 0.67) differs from ours (0.80).

## What this means for the slides

1. **Reproduction:** the paper's numbers come out exactly from their code and data.
2. **New benchmark:** step-by-step monitoring plus a length-matched fair test. The headline 0.84 / 0.83 F1 depends heavily on run length. With the shortcut removed, F1 is 0.45 (LF) and 0.11 (TC), and online the monitors alarm on 80–100% of safe runs.
3. **Stress test:** under noise, ensembles beat single formulas, unbounded `always` operators make the monitors fragile, and simple smoothing restores most of the accuracy.
4. **Fix we'd propose:** cut safe training runs at random lengths that match the crash runs (or judge every run at the same fixed time), and avoid absolute time windows in the grammar. Then re-mine. The reproduction thread already has a miner, so this is the natural follow-up if there is time.

Caveats: we use the shipped formulas only. The fair test reuses each safe run at several lengths, so it estimates a false-alarm rate rather than counting independent runs. The noise model is i.i.d. Gaussian per frame. Real camera noise is correlated and includes dropouts.

## Files

- Figures: `fig_length_shortcut.png`, `fig_alarm_over_time_{lead_follower,traffic_cones}.png`, `fig_warning_time_*.png`, `fig_cutoff_sweep_*.png`, `fig_noise_f1.png`
- Numbers: `warning_time_summary_*.json`, `noise_summary.json`, raw per-seed noise results in `data/`
- Code: `code/`. `online.py <case>` runs the step-by-step evaluation (about 11 min for LF on 4 cores). `figs_online.py` computes the metrics, `plot_*.py` draws the figures, and `noise.py <case> <perception|all> <window>` runs the noise test. The code expects the authors' repo at `/home/claude/src/ObSTLearn`, using a sparse checkout of `RESULTS/*/original` plus `data/*/final_datasets/testing_*` (about 560 MB).
