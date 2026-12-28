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

Scripts are numbered in the order they are run.

Building the release (run at the hospital; needs the original records):

| Script | Purpose |
|---|---|
| `01_preprocess.py` | de-identification, panel extraction, report parsing |
| `02_labels_splits.py` | label hierarchy and patient-level splits |
| `03_lesion_sites.py` | skeletal-region labels from the report findings |
| `04_build_release.py` | release metadata with English translations |
| `05_resolve_duplicates.py` | removal of examinations filed twice |
| `06_harmonise_labels.py` | label harmonisation with the report impressions |
| `07_deid_ocr_check.py` | OCR check of de-identification |

Technical validation (runs on the released data):

| Script | Purpose |
|---|---|
| `08_train.py` | baseline image models; called by the `train_*.sh` scripts |
| `09_evaluate.py` | metrics, bootstrap CIs, ROC and confusion figures |
| `10_retrieval.py`, `11_retrieval_summary.py` | image-report retrieval (BiomedCLIP via open_clip) |
| `12_report_generation.py` | report-generation baselines |
| `13_report_label_consistency.py` | agreement of labels with the report text |
| `14_data_checks.py` | duplicates, split balance, clinical plausibility of regions |
| `15_learning_curve.py` | learning curves |
| `16_dataset_figures.py` to `19_paper_figures.py` | descriptive figures, Online-only Table 1 and the result figures of the paper |
| `bonescintdb.py` | data loader with the predefined splits and benchmark tasks |

`run_pipeline.sh` runs steps 8-19 in order. The schematic Figs 1-2 were drawn separately.

## Quick start

```bash
pip install -r requirements.txt
export BONESCINTDB_ROOT=/path/to/workdir   # contains release/ and code/
cd code
python 08_train.py --task metastasis --model convnext_s --fold 0 --gpu 0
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
