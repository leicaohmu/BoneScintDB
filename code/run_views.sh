#!/bin/bash
# view ablation: ResNet-50 with anterior-only or posterior-only input
P=${PYTHON:-python}; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$(dirname "$0")"
queue() { g=$1; shift; for j in "$@"; do set -- $j; [ -e ../results/$1/resnet50_$2/pred_test_fold$3.csv ] && continue
  $P 03_train.py --task $1 --model resnet50 --view $2 --fold $3 --gpu $g >> logs/views_gpu$g.log 2>&1; done; }
J0=(); J1=(); i=0
for t in metastasis coarse regions; do for v in ANT POST; do for f in 0 1 2 3 4 5 6 7 8 9; do
  if [ $((i%2)) -eq 0 ]; then J0+=("$t $v $f"); else J1+=("$t $v $f"); fi; i=$((i+1)); done; done; done
queue 0 "${J0[@]}" & queue 1 "${J1[@]}" & wait
