#!/usr/bin/env bash
# Full reproduction pipeline. Usage: bash run_all.sh [work-dir] [n-ensembles] [parallel-jobs]
# Defaults: work-dir=./work, 30 re-mined ensembles per case, 4 parallel jobs.
# Needs git, python3 >= 3.9 and `pip install -r requirements.txt`.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${1:-./work}"; N="${2:-30}"; JOBS="${3:-4}"
mkdir -p "$WORK"; WORK="$(cd "$WORK" && pwd)"
REPO="$WORK/ObSTLearn"

# 1. Get the authors' code, learned formulas and traces (~2.3 GB with training data; sparse checkout skips the rest)
if [ ! -d "$REPO" ]; then
  git clone --filter=blob:none --no-checkout https://github.com/eleonoranesterini/ObSTLearn.git "$REPO"
  git -C "$REPO" sparse-checkout init --no-cone
  printf '/*\n!/data/\n/data/*/final_datasets/testing_*/\n/data/traffic_cones/final_datasets/training_main/\n/data/lead_follower/final_datasets/training_main/\n' \
    > "$REPO/.git/info/sparse-checkout"
  git -C "$REPO" checkout HEAD
fi

# 2. Re-evaluate all shipped formulas (~1.5 min); prints whether each matches the authors' logs
python3 "$HERE/reevaluate.py" "$REPO" "$WORK/reeval"

# 3. Re-mine N ensembles per case study (1-3 min each per core)
for CASE in traffic_cones lead_follower; do
  mkdir -p "$WORK/remine_$CASE"
  seq 1 "$N" | xargs -P "$JOBS" -I{} python3 "$HERE/mine.py" "$REPO" "$WORK/remine_$CASE" {} "$CASE"
  python3 "$HERE/evaluate_remined.py" "$REPO" "$WORK/remine_$CASE" "$CASE" "$WORK/remine_$CASE/eval.json"
done

# 4. Figures and tables
python3 "$HERE/make_figures.py" "$WORK/reeval/results.json" "$WORK/remine_traffic_cones/eval.json" \
  "$WORK/remine_lead_follower/eval.json" "$WORK/figs"
echo "Done. Figures and tables are in $WORK/figs"
