#!/bin/bash
P=${PYTHON310:-python}; cd "$(dirname "$0")"
( for s in 0 1 2; do $P 10_retrieval.py --setting convnext --gpu 0 --seed $s; done ) > logs/retr_gpu0.log 2>&1 &
( for s in 0 1 2; do $P 10_retrieval.py --setting biomedclip --gpu 1 --seed $s; done ) > logs/retr_gpu1.log 2>&1 &
wait
