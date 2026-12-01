# Our pipeline on two car systems of our own: battery thermal + ACC

Paper: Nesterini et al., "Mining Specifications for Predictive Safety Monitoring", ICCPS 2025.
This applies the pipeline from `../improvements/` (length-free monitors) to **two car subsystems we simulate ourselves**, as the new use case for the project. Written Oct 28, 2026.

## Bottom line

- **The paper's length shortcut shows up in our own systems too.** Our simulations stop at the failure (pack shutdown / collision), just like the paper's crash runs. Under the paper's test, the rule "alarm if the prefix is short", which reads no sensor at all, scores **F1 1.00** on both systems.
- **Battery: the paper's method looks good offline and is useless online.** It scores F1 0.81 on the paper's test. On the fair test it drops to 0.31, and run step by step it **alarms on 100% of safe runs**. Its formulas are timetables, for example `F[180:end](... ambient < 23.9)`, which is violated whenever the run ends before 210 s.
- **Battery: our length-free monitors work step by step.** Online F1 is **0.41** (the paper's method gets 0.26, the same as always alarming). They false-alarm on **14% of safe runs**. They flag 46% of overheats at least 30 s ahead, with a median first warning **2.7 min** before the cell hits 80 °C. They mostly read the coolant: `coolant_rise < 11.4` ("coolant outlet less than 11 °C above ambient"), `coolant_out < 40.2`.
- **Battery: the sensor monitors beat a perfect temperature sensor.** A threshold on the *hidden* core temperature only gets online F1 0.30. The pump-failure signature in the coolant appears minutes before the temperature climbs.
- **ACC: same pattern, smaller gap.** The paper's method gets 1.00 on the paper's test and 0.35 online, with 39% of safe runs false-alarming. Ours get 0.50 online with 13% false alarms. Given a time-to-collision signal (range ÷ closing speed), ours reach **0.67 with 4% false alarms**.
- **Honest negatives.** (1) The boosted-tree black box is better online in both systems: 0.52 battery, 0.87 ACC. (2) In ACC, a single hand-written rule `TTC < 1.3 s` gets 0.85, better than any mined STL monitor. Our grammar compares raw signals with constants, so it can't express a ratio like TTC unless we add it as a signal. (3) That TTC signal breaks under sensor noise (online AUC 0.96 → 0.42 at 0.5σ), because dividing by a noisy closing speed blows up.
- **Smoothing is what survives noise.** Adding a 5-step moving average barely changes clean results. Under heavy noise (1σ) it keeps battery false alarms at 32% instead of 67%, and ACC online F1 at 0.46 instead of 0.31.

## The two systems (`code/systems.py`)

Both follow the paper's recipe. A controller runs on noisy sensors, the safety rule is on a **hidden** state the monitor never sees, and the run stops at the first violation.

| | Battery-pack thermal (EV) | Adaptive cruise control (team idea) |
|---|---|---|
| Hidden safety state | cell core temperature | true bumper-to-bumper gap |
| Unsafe | core ≥ 80 °C → pack shuts down | gap < 1 m → collision |
| Monitor sees | surface thermistor (lags ~1 min), coolant outlet temp, current, voltage, ambient, pump command, coolant rise (outlet − ambient) | radar range and range-rate (noisy, 2% dropouts), ego speed, IMU acceleration, brake command |
| Hidden causes | coolant-pump degradation (45% of runs; half mild, half severe; random onset), drive-cycle load spikes incl. fast charge | road friction (0.3–1.0 g), brake lag, lead car hard-braking, stopped car revealed by a cut-out |
| Controller | PI pump control on the surface sensor | constant-time-gap ACC, ≤ 6 m/s² braking |
| Step, run length, H | 1 s, ≤ 600 s, H = 30 s | 0.1 s, ≤ 60 s, H = 1 s |
| Data | 2000 train (350 unsafe), 600 test (89 unsafe) | 2000 train (209 unsafe), 600 test (49 unsafe) |

**Versus the team's battery notebook.** That notebook already hid the core temperature. Its problems were elsewhere. Ambient temperature encoded the scenario, so the top formula was `ambient < 24.8 and voltage > 3.97` (a scenario detector, not a predictor). 62% of runs were unsafe. All runs were a fixed 120 steps with a fixed 30-step prefix, so there was no online setting. Here, ambient is a continuous random variable, about 15–18% of runs are unsafe (paper LF: 17%), and runs stop at the failure.

**We rebuilt the battery simulator once, and that is a finding in itself.** In our first version, overheating came mostly from random future load spikes. Then even a monitor that reads the *hidden* core temperature could not warn 30 s ahead (online F1 0.31, AUC 0.59), and every mined monitor sat near chance. Predictive monitoring needs a cause that is visible before the failure. In the final version, a failing pump makes the coolant stagnate, so the outlet sensor reads hot while the pump is driven hard. That is the kind of precursor a monitor can learn. We do not report the first version's results.

## Methods compared (same miner and settings as `../improvements/`)

10 formulas per ensemble (one per batch of 200 training runs), length ≤ 7, simulated annealing + Powell, the authors' cost function, TRV voting. **5 ensembles per method** (seeds = the paper's first 5 LF seeds). Thresholds are chosen on training runs only.

| Name | Grammar | Training examples |
|---|---|---|
| Paper's method | `G, F, G[a:end], F[a:end]` | paper: unsafe cut H before failure, safe cut H before end |
| Paper grammar, our training | paper | length-matched + "stay quiet" cuts + extra positives |
| **Ours** | past-time `H[a]`, `O[a]` (last ≤ 2 min battery, ≤ 3 s ACC) | length-matched + "stay quiet" cuts + extra positives |
| Ours + moving avg | as Ours, 5-step causal moving average on sensors | as Ours |
| Ours + TTC signal (ACC only) | as Ours, plus derived signal TTC = range / closing speed | as Ours |
| Boosted trees (black box) | current value + mean/min/max over the same window, 3 models | as Ours (fit on 1000 runs, threshold on the other 1000) |
| Expert rule (reference) | battery: `H[10](pump_cmd > 0.8 → coolant_rise < c)`; ACC: `TTC < c` | threshold only |
| Hidden-state threshold (reference) | threshold on the true core temp / true gap: a "perfect sensor" | threshold only |

Three tests, as before:

- **Paper's test:** unsafe at H before the failure, safe at H before the end, alarm when TRV < 0.
- **Fair offline test:** each safe run is judged at every unsafe-run judgement length.
- **Step by step:** the monitor runs every step. A failure counts as caught only if the first alarm is ≥ H early. A safe run with *any* alarm counts as a false positive.

## Results (mean ± sd over ensembles)

### Battery thermal (89 overheats, 511 safe test runs; H = 30 s)

| Method | Paper's test F1 | Fair F1 | Fair AUC | **Online F1** | Online AUC | Safe runs with a false alarm | Overheats flagged ≥ 30 s ahead | Median first warning |
|---|---|---|---|---|---|---|---|---|
| Length-only rule | **1.00** | 0.26 | – | can't run online | – | – | – | – |
| Alarm on every run | 0.26 | 0.26 | 0.50 | 0.26 | 0.50 | 100% | 100% | – |
| Paper's method | 0.81 ± 0.10 | 0.31 ± 0.05 | 0.57 | 0.26 ± 0.00 | 0.50 | **100%** | 100% | (alarms from the start) |
| Paper grammar, our training | 0.56 ± 0.03 | **0.64 ± 0.01** | 0.85 | 0.35 ± 0.03 | 0.63 | 17% | 42% | 145 s |
| **Ours** | 0.57 ± 0.02 | 0.60 ± 0.01 | 0.85 | **0.41 ± 0.06** | 0.68 | **14%** | 46% | 159 s |
| Ours + moving avg | 0.54 ± 0.03 | 0.57 ± 0.01 | 0.85 | 0.38 ± 0.01 | 0.66 | 14% | 43% | 150 s |
| Boosted trees | 0.58 ± 0.01 | 0.61 ± 0.01 | 0.88 | 0.52 ± 0.01 | 0.75 | 10% | 56% | 151 s |
| Expert rule (pump hard + hot coolant) | – | 0.54 | – | 0.47 | 0.63 | 12% | 52% | 158 s |
| Threshold on hidden core temp | – | 0.46 | – | 0.30 | 0.56 | 25% | 43% | 160 s |

### ACC car-following (49 collisions, 551 safe test runs; H = 1 s)

| Method | Paper's test F1 | Fair F1 | Fair AUC | **Online F1** | Online AUC | Safe runs with a false alarm | Collisions flagged ≥ 1 s ahead | Median first warning |
|---|---|---|---|---|---|---|---|---|
| Length-only rule | **1.00** | 0.15 | – | can't run online | – | – | – | – |
| Alarm on every run | 0.15 | 0.15 | 0.50 | 0.15 | 0.50 | 100% | 100% | – |
| Paper's method | 1.00 ± 0.00 | 0.91 ± 0.02 | 0.99 | 0.35 ± 0.14 | 0.77 | **39%** | 87% | 7.6 s |
| Paper grammar, our training | 0.98 ± 0.04 | 0.91 ± 0.01 | 1.00 | 0.49 ± 0.08 | 0.89 | 14% | 77% | 2.2 s |
| **Ours** | 0.97 ± 0.03 | 0.90 ± 0.03 | 0.99 | 0.50 ± 0.10 | 0.90 | 13% | 75% | 2.2 s |
| Ours + moving avg | 0.97 ± 0.02 | 0.89 ± 0.02 | 1.00 | 0.52 ± 0.11 | 0.90 | 11% | 70% | 2.0 s |
| **Ours + TTC signal** | 0.99 ± 0.01 | 0.94 ± 0.01 | 1.00 | **0.67 ± 0.06** | 0.96 | **4%** | 74% | 1.9 s |
| Boosted trees | 0.94 ± 0.01 | 0.95 ± 0.00 | 1.00 | 0.87 ± 0.01 | 0.98 | 1% | 88% | 1.7 s |
| Expert rule `TTC < 1.3 s` | – | 0.99 | – | 0.85 | 0.98 | 3% | 96% | 1.2 s |
| Threshold on hidden true gap | – | 0.29 | – | 0.17 | 0.47 | 84% | 100% | 2.1 s |

How to read ACC:

- Unlike the battery, ACC collisions have strong last-second cues: hard braking, range-rate below −5 m/s. So even the paper's method does well on the fair test (0.91). It is step by step that the paper's method falls apart. Its formulas use absolute-time windows such as `F[53:end](...)` or `G[60:end](...)` that fit the training cuts perfectly. Run live, they fire on 39% of safe runs on average, and on 100% for one ensemble.
- "Median first warning" for the paper's method (7.6 s) is inflated by alarms that fire early and stay on.
- A threshold on the true gap is useless: a 10 m gap is fine at 5 m/s and fatal at 30 m/s. What predicts a collision is gap *relative to closing speed*, which is why TTC works.

### Sensor noise (`fig_noise.png`; Gaussian noise σ = level × signal spread on test runs, clean thresholds)

| Online F1 / safe runs with a false alarm | σ = 0 | 0.2 | 0.5 | 1.0 |
|---|---|---|---|---|
| Battery, ours | 0.41 / 14% | 0.39 / 18% | 0.36 / 29% | 0.27 / 67% |
| Battery, ours + moving avg | 0.38 / 14% | 0.38 / 15% | 0.36 / 20% | **0.34 / 32%** |
| Battery, boosted trees | 0.52 / 10% | 0.44 / 13% | 0.33 / 18% | 0.27 / 19% |
| ACC, ours | 0.50 / 13% | 0.44 / 20% | 0.38 / 30% | 0.31 / 41% |
| ACC, ours + moving avg | 0.52 / 11% | 0.52 / 11% | **0.50 / 13%** | **0.46 / 17%** |
| ACC, ours + TTC | 0.67 / 4% | 0.30 / 55% | 0.21 / 77% | 0.16 / 96% |
| ACC, boosted trees | 0.87 / 1% | 0.66 / 8% | 0.56 / 11% | 0.54 / 11% |

- Online AUC of our monitors barely moves with noise (battery 0.68 → 0.64, ACC 0.90 → 0.89). What breaks is the clean threshold, and smoothing fixes most of that.
- Under heavy noise the battery black box falls to the same F1 as our smoothed STL monitor (0.27 vs 0.34).
- The paper's battery monitors are unaffected by noise because they ignore the sensors: they follow the clock.

## Example formulas (satisfied = fine, violated = alarm)

- Battery, paper's method: `F[180:end](F(F[171:end](F[158:end](F(G[143:end](ambient < 23.86))))))`. Training cost 0.00. Any run shorter than ~210 s violates it, whatever the sensors say. That is a length detector.
- Battery, ours: `coolant_rise < 11.44 and current < 161.6 and not(surface_temp < 27.5)`. Alarm when the coolant leaves more than 11 °C above ambient, or on very high current. `O[4](coolant_rise < 12.3 and H[8](coolant_out < 58.6))` is the same idea with short time windows.
- ACC, ours: `not(range_rate < -5.0)`: alarm when closing faster than 5 m/s. `not(radar_range < 78.4 and (H[30](range_rate < -2.98) or range_rate < -5.85))`: alarm when closing steadily for 3 s within 78 m.
- ACC, ours + TTC: `not H[3](ttc < 3.33 or not O[23](ego_accel < 0.38))`, `(H[2](not(ttc < 3.14) and ...))`. The miner picks up TTC ≈ 3 s on its own.

## What to say on the slides

1. We built two car subsystems of our own, where the safety state is hidden from the monitor and runs stop at the failure.
2. The paper's length shortcut appears immediately in both: a sensor-free length rule gets F1 1.00 on the paper's test.
3. The paper's monitors become clocks. On the battery they alarm on every safe run, step by step.
4. Our fix (past-time grammar, length-matched and "stay quiet" training, threshold from training runs) transfers to new systems without changes. Online F1 goes 0.26 → 0.41 (battery) and 0.35 → 0.50 (ACC), and false alarms go 100% → 14% and 39% → 13%. Warnings come ~2.5 min (battery) and ~2 s (ACC) ahead.
5. Limits: a black-box model and a single expert rule still beat mined STL online. The grammar needs physically meaningful derived signals such as TTC, and those must be smoothed to survive noise.

## Files

- `figs/fig_example_runs.png`: hidden state vs. what the monitor sees, one safe and one unsafe run per system.
- `figs/fig_length_shortcut.png`: where the paper's protocol judges safe vs. unsafe runs; the length-only rule.
- `figs/fig_headline_f1.png`: F1 of every method under the three tests (one-slide summary).
- `figs/fig_alarm_over_time.png`: share of runs alarmed over time. The paper's battery monitor alarms on every safe run until ~330 s, then stops (a timetable).
- `figs/fig_noise.png`: online AUC/F1 vs. sensor noise.
- `figs/summary_table.json`: every number above, plus the mined formula texts.
- `thermal_acc_monitors.ipynb`: **Colab-ready notebook**, self-contained: simulators, miner, evaluation, plots, noise test. With the defaults (2 ensembles each for the paper's method and ours) it takes about 20–30 min on a Colab CPU.
- `code/`: `systems.py` (simulators), `stlmon.py` (grammars, miner, TRV, metrics, baselines), `run.py` (mine + evaluate: `python run.py battery`, then `python run.py battery --eval`), `extras.py` (expert rule / hidden-state references), `make_figs.py`, `make_notebook.py`.
- `results/<system>/`: formulas of every ensemble, and evaluation JSONs (all noise levels, both threshold rules).

## Caveats

- Both simulators are simplified models built for this study, not validated vehicle models. Constants were tuned so that 15–18% (battery) and 10% (ACC) of runs are unsafe, and so that the battery failure has a physical precursor. As noted above, the first battery version didn't have one.
- 5 ensembles per method instead of 10, to fit the deadline. The sd column shows the spread.
- Thresholds come from training runs (each formula's own batch is among them). The boosted trees use a clean split.
- To save time, the paper-grammar methods are checked step by step every 5 s (battery) or every 0.2 s (ACC). The other methods are checked at every step.
- With 49 ACC collisions in the test set, differences under ~0.1 F1 between our variants are not meaningful.
