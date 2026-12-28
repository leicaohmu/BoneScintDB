#!/bin/bash
# skeletal-region multi-label task (report-derived labels)
P=${PYTHON:-python}; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$(dirname "$0")"
queue() { g=$1; shift; for j in "$@"; do set -- $j; d=../results/$1/$2; [ "$4" != "" ] && d=${d}_lr$4; [ -e $d/pred_test_fold$3.csv ] && continue
  $P 03_train.py --task $1 --model $2 --fold $3 --gpu $g ${4:+--lr $4} >> logs/regions_gpu$g.log 2>&1; done; }
J0=(); J1=(); i=0
for f in 0 1 2 3 4 5 6 7 8 9; do for m in resnet50 convnext_s dinov2_s; do
  if [ $((i%2)) -eq 0 ]; then J0+=("regions $m $f"); else J1+=("regions $m $f"); fi; i=$((i+1)); done; done
queue 0 "${J0[@]}" & queue 1 "${J1[@]}" & wait
