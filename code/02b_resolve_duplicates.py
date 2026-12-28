#!/usr/bin/env python3
"""Step 2b: resolve examinations filed twice under different categories (same study ID, identical
image).
Decisions by the reporting physicians: keep the record whose report is the confirmed final version.
Removed records are moved out of the release; IDs of the remaining records are unchanged (IDs are
unique, not contiguous).
"""

import os
import shutil

import pandas as pd

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
KEEP_DROP = {
    # study 00250513001: typical bone metastasis kept, post-radiotherapy record removed
    "BS0355": "BS0234",
    # study 00251021005: fracture kept (confirmed report), malignancy-not-excluded record removed
    "BS0246": "BS0482",
    "BS0193": "BS0093",
}  # study 00251022007: increased focal uptake kept (confirmed report), near-normal record removed
drop = list(KEEP_DROP.values())
os.makedirs(f"{ROOT}/private/removed_duplicates", exist_ok=True)
for f in ["metadata.csv", "metadata_cn.csv", "lesion_regions.csv"]:
    d = pd.read_csv(f"{ROOT}/release/{f}")
    if d.image_id.isin(drop).any():
        d[d.image_id.isin(drop)].to_csv(f"{ROOT}/private/removed_duplicates/{f}", index=False)
        d[~d.image_id.isin(drop)].to_csv(
            f"{ROOT}/release/{f}",
            index=False,
            encoding="utf-8-sig" if f != "lesion_regions.csv" else "utf-8",
        )
for v in ["ANT", "POST"]:
    for i in drop:
        p = f"{ROOT}/release/images/{v}/{i}.png"
        if os.path.exists(p):
            shutil.move(p, f"{ROOT}/private/removed_duplicates/{v}_{i}.png")
m = pd.read_csv(f"{ROOT}/release/metadata.csv")
print(
    "examinations",
    len(m),
    "patients",
    m.patient_id.nunique(),
    "repeat-exam patients",
    (m.patient_id.value_counts() > 1).sum(),
)
print(
    m.groupby(["split"]).size().to_dict(),
    m[m.split == "cv"].fold.value_counts().sort_index().to_dict(),
)
print(m.label_coarse.value_counts().to_dict())
