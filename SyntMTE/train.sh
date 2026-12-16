#!/bin/bash
# Two-stage SyntMTE training (synthetic recipes -> Kononova year split) for one
# seed, followed by prediction on both test sets.
#
# Usage:  CUDA_VISIBLE_DEVICES=0 bash train.sh <seed>
# Needs:  model_weights/ (MTEncoder backbone), see README.
set -e
SEED=${1:?usage: bash train.sh <seed>}
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
COMMON="--embedder_type MTEncoder --aggregation_mode mean"
mkdir -p run_logs

logdir() {  # log directory the run wrote to
  grep -o "logs/[0-9]\{8\}-[0-9]\{6\}[A-Za-z0-9_]*" "$1" | tail -1
}

# stage 1: synthetic recipes only
SYNTMTE_LOGTAG=_s${SEED}_stage1 $PY src/main_seeded.py --seed $SEED --mode train $COMMON \
    --dataset data/conditions/synth --checkpoint_path '' > run_logs/s${SEED}_stage1.log 2>&1
D1=$(logdir run_logs/s${SEED}_stage1.log)

# stage 2: fine-tune on the Kononova year split, predict the 918 test reactions
SYNTMTE_LOGTAG=_s${SEED}_stage2 $PY src/main_seeded.py --seed $SEED --mode train $COMMON \
    --dataset data/conditions/year_split \
    --predict_dataset data/conditions/year_split/test_ours918.csv \
    --checkpoint_path $D1/best_model.pth > run_logs/s${SEED}_stage2.log 2>&1
D2=$(logdir run_logs/s${SEED}_stage2.log)

# predict the 2025 ICSD test set
SYNTMTE_LOGTAG=_s${SEED}_icsd2025 $PY src/main_seeded.py --seed $SEED --mode predict $COMMON \
    --dataset data/conditions/year_split --predict_dataset data/conditions/icsd2025/test.csv \
    --checkpoint_path $D2/best_model.pth > run_logs/s${SEED}_icsd2025.log 2>&1
D3=$(logdir run_logs/s${SEED}_icsd2025.log)

echo "seed $SEED: stage1=$D1 stage2=$D2 icsd2025=$D3"
