#!/bin/bash
# full re-run after duplicate resolution (v2). Data steps -> training queues -> evaluation and figures.
set -x
cd "$(dirname "$0")"
P=${PYTHON:-python}; P10=${PYTHON310:-python}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
$P 05_lesion_sites.py
$P 06_dataset_figures.py
$P 08_report_label_consistency.py
$P 14_data_checks.py
bash run_all.sh & bash run_extra.sh & wait
bash run_regions.sh & bash run_views.sh & wait
bash run_lc.sh & bash run_retrieval.sh & wait
$P10 11_retrieval.py --setting zeroshot --gpu 0
$P 04_evaluate.py > ../results/evaluation_log.txt 2>&1
$P 10_region_figure.py; $P 15_learning_curve.py; $P 12_retrieval_summary.py
$P10 16_report_generation.py > ../results/report_generation_log.txt 2>&1
$P10 13_deid_ocr_check.py
echo ALL_DONE
