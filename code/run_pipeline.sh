#!/bin/bash
# Reproduce the technical validation from the released data (steps 8-19).
# Steps 1-7 build the release from the original hospital records and are not run here.
set -e
cd "$(dirname "$0")"
P=${PYTHON:-python}
P10=${PYTHON310:-python}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p logs ../results ../figures

# baseline image models (each script runs two GPU queues)
bash train_main.sh & bash train_extra.sh & wait
bash train_regions.sh & bash train_views.sh & wait
bash train_learning_curve.sh

# image-report retrieval
bash train_retrieval.sh
$P10 10_retrieval.py --setting zeroshot --gpu 0

# evaluation and technical validation
$P 09_evaluate.py > ../results/evaluation_log.txt 2>&1
$P 11_retrieval_summary.py
$P10 12_report_generation.py > ../results/report_generation_log.txt 2>&1
$P 13_report_label_consistency.py
$P 14_data_checks.py
$P 15_learning_curve.py

# figures and tables
$P 16_dataset_figures.py
$P 17_region_figure.py
$P 18_category_gallery_table.py
$P 19_paper_figures.py
echo done
