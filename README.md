# Auditing Learned Predictive Safety Monitors

Course project, Embedded and Cyber-Physical Systems, IIT Kanpur (Aug–Nov 2026), with [Prof. Indranil Saha](https://cse.iitk.ac.in/users/isaha/). Team of six.

Paper studied: Nesterini et al., *Mining Specifications for Predictive Safety Monitoring*, ICCPS 2025 ([DOI](https://doi.org/10.1145/3716550.3722021), [authors' code](https://github.com/eleonoranesterini/ObSTLearn)).

## Problem
Tested whether learned Signal Temporal Logic monitors that warn a car of a crash detect danger or a shortcut, since every simulation stops at the moment of the crash.

## Approach
Reproduced the method with our own STL evaluator, matching all 1,600 published formulas. Built a length-only baseline and length-matched, online and sensor-noise benchmarks, and retrained on length-matched windows with "stay quiet" examples. Modelled three new systems from scratch in Python (ACC with lane keeping, ACC car-following, battery thermal runaway).

## Result
A length-only rule beat the paper (F1 0.92 against 0.84), while its monitors fell to 0.45 on length-matched data. Our fix cut online false alarms from 80% to 1% (online F1 0.36 to 0.65), and the shortcut recurred in all three new systems.

## Contents
- `reproduction/`: STL evaluator, mining loop and re-evaluation scripts (see its README)
- `extensions/`: length-shortcut, online and noise benchmarks
- `improvements/`: the fixed monitors and their evaluation
- `acc-lane/`, `thermal/`: the new systems
- `slides/`: project presentation
- `paper-breakdown.md`: notes on the paper

---
Shrey Solanki, IIT Kanpur · [github.com/Scientific-Shrey](https://github.com/Scientific-Shrey)
