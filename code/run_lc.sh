#!/bin/bash
# learning curve: ResNet-50, training-set fractions 0.25/0.5/0.75 (1.0 = main runs)
P=${PYTHON:-python}; cd "$(dirname "$0")"
queue() { g=$1; shift; for j in "$@"; do set -- $j; [ -e ../results/$1/resnet50_frac$2/pred_test_fold$3.csv ] && continue
  $P 03_train.py --task $1 --model resnet50 --frac $2 --fold $3 --gpu $g >> logs/lc_gpu$g.log 2>&1; done; }
J0=(); J1=(); i=0
for t in metastasis coarse; do for r in 0.25 0.5 0.75; do for f in 0 1 2 3 4 5 6 7 8 9; do
  if [ $((i%2)) -eq 0 ]; then J0+=("$t $r $f"); else J1+=("$t $r $f"); fi; i=$((i+1)); done; done; done
queue 0 "${J0[@]}" & queue 1 "${J1[@]}" & wait
