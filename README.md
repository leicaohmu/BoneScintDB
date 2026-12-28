# BoneScintDB

Code accompanying the Data Descriptor *"A report-paired whole-body bone scintigraphy dataset with hierarchical diagnoses and skeletal-region labels"* (Scientific Data, submitted).

BoneScintDB contains 508 de-identified whole-body <sup>99m</sup>Tc-MDP bone scintigraphy examinations (502 patients) from the Department of Nuclear Medicine, the Fourth Affiliated Hospital of Harbin Medical University. Each examination has anterior and posterior views, the full diagnostic report (Chinese original and English translation), 16 fine-grained diagnoses, four triage levels, a metastasis label and 21 report-derived skeletal-region labels.

The dataset itself is distributed separately via Science Data Bank (https://www.scidb.cn; DOI to be added) under controlled access. Access requires a brief research plan and a signed data use agreement (non-commercial research only; re-identification and onward transfer prohibited).

## Layout

Scripts read and write relative to a working directory (`BONESCINTDB_ROOT`, default: the repository root):

```
BONESCINTDB_ROOT/
├── code/        this folder
├── release/     the downloaded dataset (images/ANT, images/POST, metadata.csv, metadata_cn.csv, lesion_regions.csv)
├── results/     created by the scripts
└── figures/     created by the scripts
```

`data/` (original captures and reports) and `private/` (the link table) are used only by the de-identification step at the hospital and are never distributed.

## Scripts

| Step | Script | Purpose |
|---|---|---|
| Data preparation (hospital only) | `01_preprocess.py` | de-identification, panel extraction, report parsing |
| | `02_labels_splits.py`, `02b_resolve_duplicates.py`, `02c_harmonise_labels.py` | label hierarchy, duplicate resolution, label harmonisation, patient-level splits |
| | `05_lesion_sites.py` | skeletal-region labels from report findings |
| | `07_build_release.py` | release metadata with English translations |
| | `13_deid_ocr_check.py` | OCR verification of de-identification |
| Validation (runs on the released data) | `03_train.py`, `run_all.sh`, `run_extra.sh`, `run_regions.sh`, `run_views.sh`, `run_lc.sh` | baseline training (metastasis, triage, fine-grained, regions, single views, learning curves) |
| | `04_evaluate.py` | metrics, bootstrap CIs, ROC and confusion figures |
| | `06_dataset_figures.py`, `08_report_label_consistency.py`, `10_region_figure.py`, `14_data_checks.py`, `15_learning_curve.py` | descriptive statistics and technical validation |
| | `11_retrieval.py`, `12_retrieval_summary.py`, `run_retrieval.sh` | image–report retrieval (BiomedCLIP via open_clip) |
| | `16_report_generation.py` | report-generation baselines |
| Figures | `17_category_gallery_table.py`, `19_paper_figures.py` | result figures (Figs 3–6, Supplementary Figs S1–S2) and Online-only Table 1; the schematic Figs 1–2 were drawn separately |
| Loader | `bonescintdb.py` | minimal data loader with the predefined splits and benchmark tasks |

`run_v3.sh` reproduces the final analysis end to end (label harmonisation, then every label-dependent analysis); `run_everything.sh` is the earlier full run.

## Quick start

```bash
pip install -r requirements.txt
export BONESCINTDB_ROOT=/path/to/workdir   # contains release/ and code/
cd code
python 03_train.py --task metastasis --model convnext_small --fold 0 --gpu 0
```

```python
from bonescintdb import BoneScintDB
db = BoneScintDB("/path/to/workdir/release")
test = db.subset(split="test")
img, rec = db.load(test.image_id.iloc[0], invert=True)
```

Experiments used Python 3.9 with PyTorch 2.2 (retrieval and report generation: Python 3.10, PyTorch 2.6) on two NVIDIA RTX 3090 GPUs. Pretrained weights are loaded from the PyTorch hub cache (`torch.hub.get_dir()`) and the Hugging Face hub.

## Code style

Code is formatted with Black and checked with Ruff (see `pyproject.toml`).

## Citation

Please cite the Data Descriptor and the dataset (citations will be added on publication).

## Licence

Code: MIT (see `LICENSE`). Data: CC BY-NC 4.0 under the data use agreement, distributed separately.
