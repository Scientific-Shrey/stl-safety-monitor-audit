#!/bin/sh
# Full pipeline (about 1 h on 4 cores). Data are regenerated from fixed seeds and cached in $ACC_CACHE.
set -e
cd "$(dirname "$0")"
python3 data.py
python3 baselines.py
for v in paper paper_matched pt_online pt_online_ma5; do for e in $(seq 1 10); do echo $v $e; done; done | xargs -P4 -L1 python3 mine.py
python3 evaluate.py paper --calib-sub 4
python3 evaluate.py paper_matched --calib-sub 4
python3 evaluate.py pt_online
python3 evaluate.py pt_online_ma5 --ma 5
python3 evaluate.py gb
for n in 0.2 0.5 1.0; do for s in 0 1; do
  python3 evaluate.py pt_online --noise $n --seed $s
  python3 evaluate.py pt_online_ma5 --noise $n --seed $s --ma 5
  python3 evaluate.py gb --noise $n --seed $s
  python3 evaluate.py paper_matched --noise $n --seed $s --calib-sub 4
done; done
python3 voting.py paper paper_matched pt_online pt_online_ma5
python3 make_figs.py
