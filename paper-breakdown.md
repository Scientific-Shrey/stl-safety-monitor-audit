# Mining Specifications for Predictive Safety Monitoring — quick breakdown

Nesterini, Bartocci, Gambi, Nickovic, Seshia, Torfah. ICCPS 2025, pp 6:1–6:11.
- Full text (open access): https://research.chalmers.se/publication/549177/file/549177_Fulltext.pdf
- Code + data + raw results: https://github.com/eleonoranesterini/ObSTLearn (tool name **ObSTLearn**)

Numbers below come from the paper. Where I add numbers the paper only shows as a bar chart, I computed them from the authors' own result files in the repo (`RESULTS/*/original/average_results.txt`) and say so.

---

## 1. Problem in one paragraph

A self-driving car's safety rule is written over things the car **can't see at runtime** (true distance to the lead car, true distance to cones). The car only has **observable** signals: camera pixel counts, CNN bounding-box sizes, steering angle, estimated distances. Goal: automatically learn a monitor, written as a short **STL formula over observable signals only**, that looks at the trace so far and predicts **h steps ahead** whether the system-level safety rule will be violated. It has to be (a) accurate on very **imbalanced** data (unsafe runs are 5–15%), and (b) **human-readable**, unlike earlier decision-tree monitors with 30–200 nodes.

## 2. Method (4 steps)

1. **Generate data.** Simulate with randomized scenarios (Scenic + VerifAI + Webots). Label each full run safe/unsafe with the system-level spec φ_sys (using RTAMT). Cut the last h steps off each run, so the learner only sees the "past". Normalize signals to [0,1].
2. **Search STL formulas with simulated annealing.** The user gives a grammar (until-free STL, predicates over observable variables, max length 7). Each step mutates a subtree of the formula. Numeric thresholds and time bounds are fitted with Powell's method (SciPy). Stop at cost ≤ 0.05 or after 50 iterations.
3. **Cost function** = misclassification rate + ½·(mean |robustness| of the misclassified traces, so confident mistakes cost more) + 2 if more than 70% are misclassified (stops "everything is safe" solutions). Problem statement allows weighting false negatives vs false positives (μ1, μ2).
4. **Robustness-based ensemble.** Learn 10 formulas, each on a different batch of 200 traces. Combine them by:
   - **TRV (Total Robustness Voting):** sum the 10 robustness values, sign = verdict.
   - **LRV (Largest Robustness Voting):** trust the formula with the largest |robustness|.
   - Compared against plain majority voting (MV) and the average single formula (AV).

Example mined monitor (Lead-Follower): `F[321, ∞) G (n_black_pix < 37.6)`, roughly "late in the run, the camera never sees a large dark blob", i.e. the follower is not closing in on the black lead car.

## 3. Experiments

| | Lead-Follower (LF) | Traffic Cones (TC) |
|---|---|---|
| Scenario | Ego follows lead car, vision-based heading estimator | Ego avoids cones by lane change, lane keeping + CNN cone detector |
| Safety spec (unobservable) | G(5 < d < 15) | G(d > 0.75) |
| Unsafe share | ~15% (69 of 400 test) | ~5% (23 of 400 test) |
| Data | 2000 train / 400 test runs, avg 1748 steps | 2000 train / 400 test runs, avg 377 steps |
| Horizon h | 100 steps | 100 steps |

LF timestamps advance 10 per step, so h = 100 is probably about 1 s of sim time (my inference, the paper doesn't say). Each experiment repeated 10×. Baselines: **MV-dt** (Torfah et al., majority vote of decision trees), **STL-dt** (Bombara et al., STL decision trees), **STL-enum** (Mohammadinejad et al., enumerative STL learning).

Research questions: RQ1 accurate, efficient, explainable? RQ2 is robustness a good voting rule? RQ3 how sensitive to imbalance, data size, horizon?

## 4. Key numbers

**RQ1 vs baselines (from the paper):**
- LF: MV-dt and STL-dt label **everything safe**, so they get decent accuracy but precision/recall/F1 = 0. STL-enum catches **2 of 69** unsafe runs. TRV/LRV catch **53 of 69** on average.
- TC: all methods have similar accuracy, TRV/LRV have the best F1.

**Ensemble F1, 10 runs (computed from authors' result files):**

| | AV (single formula) | MV | **TRV** | LRV |
|---|---|---|---|---|
| LF F1 | 0.57 ± 0.07 | 0.64 ± 0.04 | **0.84 ± 0.12** | 0.84 ± 0.13 |
| LF precision / recall | 0.74 / 0.52 | 0.93 / 0.48 | **0.95 / 0.77** | 0.95 / 0.77 |
| TC F1 | 0.55 ± 0.11 | 0.67 ± 0.25 | **0.83 ± 0.27** | 0.73 ± 0.36 |
| TC precision / recall | 0.48 / 0.88 | 0.57 / 0.95 | **0.81 / 0.97** | 0.71 / 0.87 |

LF TRV accuracy ≈ 0.95 (TP 53.4, FN 15.6, FP 2.8, TN 328.2 on average).

**Mining time for one 10-formula ensemble (Table 1, hours):**

| | TRV/LRV | MV-dt | STL-dt | STL-enum |
|---|---|---|---|---|
| LF | **16.0 ± 2.2** | 0.97 | ~0.0001 | 1.8 |
| TC | **1.3 ± 0.2** | 0.14 | ~0.0001 | 0.5 |

**RQ3, TRV F1 (from result files):**
- Horizon 50 / 100 / 150: LF 0.87 / 0.84 / 0.87; TC 0.98 / 0.83 / 0.89. Stable. TC is perfect at h = 50, which the authors note may be too late to avoid a crash.
- Imbalance: LF 15 / 10 / 5% unsafe → 0.84 / 0.87 / 0.82. TC 2.5 / 5 / 10% → 0.87 / 0.83 / 0.79. Stable.
- Data size 500 / 1000 / 1500 / 2000 traces: LF 0.71 / 0.77 / 0.84 / 0.84 (more data helps). TC flat around 0.86–0.88.

Explainability: formulas are length ≤ 7 by construction. MV-dt trees had 100–200 nodes (LF) and 30–120 (TC).

## 5. Limitations

**Stated by the authors:** passive learning only (fixed dataset, no guarantees), synthetic data from one domain (driving sim), no sensor noise, mining is slow (16 h for LF), results depend on which predicates/observables the user picks, no user study for explainability, no syntax simplification.

**Worth raising ourselves (good Q&A / critique material):**
- **One verdict per run, not truly online.** Each test run is cut at one point and classified once. They never measure *how early* the alarm fires, or how often a running monitor would false-alarm over time.
- **High variance on TC.** TRV F1 has sd 0.27; one of the 10 runs got F1 = 0.17. With only 23 unsafe test runs, one trace moves recall by about 4 points.
- **Baselines look misconfigured or starved.** Two of three baselines collapse to "all safe" on LF, which says as much about baseline tuning on imbalanced data as about the new method.
- **Training cost vs the baselines:** about 16× slower than MV-dt on LF.
- **Horizon is in steps, not seconds,** so we can't tell if the warning comes early enough to act on.
- **"Explainable" is asserted, not tested.** Example formulas like `F[321,∞) G(n_black_pix < 37.6)` are short but tied to an absolute time index and a raw pixel threshold.

## 6. Extension ideas (feasible by Oct 30)

What makes these feasible: the repo ships **all simulation traces (~4 GB CSVs) plus every learned formula** (`RESULTS/*/original/*/Learned_formulas`). No Webots needed, and ideas 1–3 need **no re-mining**, just evaluating existing formulas with RTAMT in Python. I checked the data and result files are there. I have not run their code yet.

1. **Online warning-time evaluation (recommended).** Run the shipped TRV/LRV ensembles step by step on each test run. Measure (a) how many steps before the actual violation the first alarm fires, and (b) false alarms per safe run over time. This answers "is the warning early enough to act on?", which the paper never measures. Effort: 1–2 days. Output: warning-time histogram, false-alarm-over-time curve.
2. **Sensor noise and dropout stress test.** Add Gaussian noise, bias, or dropped frames to the observable signals of the test traces and re-evaluate. Do TRV/LRV degrade gracefully compared with MV? The authors list noise as future work. (There's also a `data_gaussian_cnn` folder in the TC data worth checking.) Effort: about 1 day, and it combines well with idea 1.
3. **Recall vs false-alarm trade-off curve.** TRV says "unsafe" when the summed robustness is below 0. Sweep that threshold to get a precision-recall / ROC curve. Safety engineers usually want high recall, and this shows what it costs. Effort: half a day.
4. **New use case / benchmark.** Mine a monitor for a different CPS. Example: a small Python adaptive-cruise or inverted-pendulum sim we generate ourselves. Or tie it to scheduling: predict control instability from task timing signals (this links to the MAARS work in `/mnt/project-files/maars/`). TC-sized mining takes about 1.3 h per ensemble on their 3-node Xeon setup (longer on a laptop). Effort: 2–3 days, riskier.
5. **Interpretability-cost baseline.** Train a non-interpretable classifier (e.g. gradient boosting on windowed features) on the same truncated traces. It shows how much accuracy the short STL formulas give up, or don't. Effort: about 1 day.

**Suggested package:** 1 + 3 as the main "new evaluation" contribution, with 2 as a robustness add-on. All three reuse the authors' artifacts, so the risk is low, and together they make a clear story: *the paper shows the monitor is accurate, and we test whether it is useful in deployment.*

## 7. Likely slide split (for a 6-person team)

1. Motivation + problem (observable vs system-level variables, prediction horizon)
2. STL + robustness background, problem formulation (cost μ1/μ2)
3. Mining algorithm (grammar, simulated annealing, cost function)
4. Robustness-based ensembles (TRV/LRV) + case studies
5. Results RQ1–RQ3 + limitations
6. Our extension (ideas 1–3) + conclusion
