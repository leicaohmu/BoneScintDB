#!/bin/bash
# runs all task x model x fold jobs, two GPU queues in parallel
P=${PYTHON:-python}; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$(dirname "$0")"
queue() { g=$1; shift; for j in "$@"; do set -- $j; [ -e ../results/$1/$2/pred_test_fold$3.csv ] && continue; $P 08_train.py --task $1 --model $2 --fold $3 --gpu $g >> logs/train_gpu$g.log 2>&1; done; }
mkdir -p logs; J0=(); J1=(); i=0
for t in coarse binary fine; do for m in resnet50 convnext_s dinov2_s; do for f in 0 1 2 3 4 5 6 7 8 9; do
  if [ $((i%2)) -eq 0 ]; then J0+=("$t $m $f"); else J1+=("$t $m $f"); fi; i=$((i+1)); done; done; done
queue 0 "${J0[@]}" & queue 1 "${J1[@]}" & wait; echo ALLDONE >> logs/train_gpu0.log
