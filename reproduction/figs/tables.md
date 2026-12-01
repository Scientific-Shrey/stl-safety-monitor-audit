## Table A. RQ2: shipped formulas re-evaluated (mean ± sd over 10 ensembles)

| Case | Metric | AV | MV | TRV | LRV |
|---|---|---|---|---|---|
| Lead-Follower | f1 | 0.57 ± 0.07 | 0.64 ± 0.04 | 0.84 ± 0.12 | 0.84 ± 0.13 |
| Lead-Follower | precision | 0.74 ± 0.11 | 0.93 ± 0.04 | 0.95 ± 0.03 | 0.95 ± 0.03 |
| Lead-Follower | recall | 0.52 ± 0.06 | 0.48 ± 0.04 | 0.77 ± 0.18 | 0.77 ± 0.19 |
| Traffic Cones | f1 | 0.55 ± 0.11 | 0.67 ± 0.25 | 0.83 ± 0.27 | 0.73 ± 0.36 |
| Traffic Cones | precision | 0.48 ± 0.12 | 0.57 ± 0.28 | 0.81 ± 0.32 | 0.71 ± 0.39 |
| Traffic Cones | recall | 0.88 ± 0.06 | 0.95 ± 0.02 | 0.97 ± 0.02 | 0.87 ± 0.29 |

## Table B. Our re-mined ensembles (mean ± sd)

| Case | n ensembles | AV F1 | MV F1 | TRV F1 | LRV F1 | TRV precision | TRV recall | minutes per ensemble |
|---|---|---|---|---|---|---|---|---|
| Lead-Follower | 30 | 0.62 ± 0.04 | 0.65 ± 0.01 | 0.74 ± 0.13 | 0.73 ± 0.14 | 0.95 ± 0.02 | 0.63 ± 0.20 | 3.2 |
| Traffic Cones | 30 | 0.79 ± 0.10 | 0.96 ± 0.07 | 0.96 ± 0.03 | 0.95 ± 0.09 | 0.97 ± 0.07 | 0.96 ± 0.01 | 1.0 |

Same, restricted to the 10 ensembles that use the authors' seeds:

| Case | AV F1 | MV F1 | TRV F1 | LRV F1 |
|---|---|---|---|---|
| Lead-Follower | 0.63 ± 0.04 | 0.65 ± 0.01 | 0.77 ± 0.14 | 0.76 ± 0.15 |
| Traffic Cones | 0.75 ± 0.12 | 0.93 ± 0.12 | 0.94 ± 0.05 | 0.89 ± 0.14 |

## Table C. RQ3 (shipped formulas re-evaluated), TRV F1 mean ± sd

| Case | Setting | TRV F1 | MV F1 | AV F1 |
|---|---|---|---|---|
| Lead-Follower | Prediction horizon h (steps) = 50 | 0.87 ± 0.13 | 0.68 ± 0.06 | 0.56 ± 0.05 |
| Lead-Follower | Prediction horizon h (steps) = 100 | 0.84 ± 0.12 | 0.64 ± 0.04 | 0.57 ± 0.07 |
| Lead-Follower | Prediction horizon h (steps) = 150 | 0.87 ± 0.11 | 0.66 ± 0.11 | 0.54 ± 0.05 |
| Traffic Cones | Prediction horizon h (steps) = 50 | 0.98 ± 0.00 | 0.98 ± 0.01 | 0.75 ± 0.09 |
| Traffic Cones | Prediction horizon h (steps) = 100 | 0.83 ± 0.27 | 0.67 ± 0.25 | 0.55 ± 0.11 |
| Traffic Cones | Prediction horizon h (steps) = 150 | 0.89 ± 0.26 | 0.83 ± 0.23 | 0.53 ± 0.13 |
| Lead-Follower | Unsafe share in training (%) = 5 | 0.82 ± 0.14 | 0.65 ± 0.01 | 0.54 ± 0.04 |
| Lead-Follower | Unsafe share in training (%) = 10 | 0.87 ± 0.11 | 0.63 ± 0.06 | 0.55 ± 0.08 |
| Lead-Follower | Unsafe share in training (%) = 15 | 0.84 ± 0.12 | 0.64 ± 0.04 | 0.57 ± 0.07 |
| Traffic Cones | Unsafe share in training (%) = 2.5 | 0.87 ± 0.23 | 0.79 ± 0.27 | 0.54 ± 0.16 |
| Traffic Cones | Unsafe share in training (%) = 5 | 0.83 ± 0.27 | 0.67 ± 0.25 | 0.55 ± 0.11 |
| Traffic Cones | Unsafe share in training (%) = 10 | 0.79 ± 0.33 | 0.64 ± 0.28 | 0.52 ± 0.14 |
| Lead-Follower | Training runs = 500 | 0.71 ± 0.12 | 0.61 ± 0.06 | 0.52 ± 0.06 |
| Lead-Follower | Training runs = 1000 | 0.77 ± 0.20 | 0.64 ± 0.03 | 0.54 ± 0.06 |
| Lead-Follower | Training runs = 1500 | 0.84 ± 0.14 | 0.66 ± 0.04 | 0.53 ± 0.04 |
| Lead-Follower | Training runs = 2000 | 0.84 ± 0.12 | 0.64 ± 0.04 | 0.57 ± 0.07 |
| Traffic Cones | Training runs = 500 | 0.88 ± 0.26 | 0.74 ± 0.28 | 0.48 ± 0.11 |
| Traffic Cones | Training runs = 1000 | 0.87 ± 0.29 | 0.79 ± 0.18 | 0.56 ± 0.07 |
| Traffic Cones | Training runs = 1500 | 0.86 ± 0.25 | 0.87 ± 0.12 | 0.62 ± 0.09 |
| Traffic Cones | Training runs = 2000 | 0.83 ± 0.27 | 0.67 ± 0.25 | 0.55 ± 0.11 |

## Table D. Voting implementation details (shipped formulas, main setting)

| Case | MV as coded | MV strict majority | TRV as coded | TRV with NaN = no alarm |
|---|---|---|---|---|
| Lead-Follower | 0.64 ± 0.04 | 0.64 ± 0.04 | 0.84 ± 0.12 | 0.84 ± 0.12 |
| Traffic Cones | 0.67 ± 0.25 | 0.80 ± 0.26 | 0.83 ± 0.27 | 0.83 ± 0.27 |
