#!/bin/bash
# v3: label harmonisation with report impressions, then re-run every label-dependent analysis (splits unchanged)
set -x
cd "$(dirname "$0")"
P=${PYTHON:-python}; P10=${PYTHON310:-python}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
B=../results_v2_before_harmonisation
[ -d $B ] || cp -a ../results $B
[ -d ../release_v2_metadata_backup ] || { mkdir -p ../release_v2_metadata_backup; cp ../release/metadata*.csv ../release_v2_metadata_backup/; }
$P 02c_harmonise_labels.py || exit 1
rm -rf ../results/metastasis ../results/binary ../results/coarse ../results/fine ../results/retrieval
$P 06_dataset_figures.py; $P 08_report_label_consistency.py; $P 14_data_checks.py; $P 17_category_gallery_table.py
bash run_all.sh & bash run_extra.sh & wait
bash run_views.sh & bash run_lc.sh & wait
bash run_retrieval.sh
$P10 11_retrieval.py --setting zeroshot --gpu 0
$P 04_evaluate.py > ../results/evaluation_log.txt 2>&1
$P 15_learning_curve.py; $P 12_retrieval_summary.py
$P10 16_report_generation.py > ../results/report_generation_log.txt 2>&1
$P 19_paper_figures.py
echo ALL_DONE_V3
