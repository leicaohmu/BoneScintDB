#!/usr/bin/env python3
"""Step 2: build the public metadata table, label hierarchy and patient-level splits."""

import os

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
df = pd.read_csv(f"{ROOT}/private/full_records.csv", dtype=str)

FINE = {  # Chinese folder name -> (English label, coarse category)
    "正常": ("Normal", "Normal"),
    "大致正常": ("Near-normal", "Normal"),
    "退行性变": ("Degenerative change", "Benign"),
    "骨折": ("Fracture", "Benign"),
    "置换术后改变": ("Post-arthroplasty change", "Benign"),
    "股骨头缺血性改变": ("Avascular necrosis of femoral head", "Benign"),
    "肥大性肺性骨关节病": ("Hypertrophic pulmonary osteoarthropathy", "Benign"),
    "钙化": ("Soft-tissue calcification", "Benign"),
    "代谢性骨病": ("Metabolic bone disease", "Benign"),
    "放疗后改变": ("Post-radiotherapy change", "Benign"),
    "活跃": ("Increased focal uptake, indeterminate", "Indeterminate"),
    "混合代谢": ("Mixed uptake pattern, indeterminate", "Indeterminate"),
    "不除外恶性病变": ("Malignancy not excluded", "Indeterminate"),
    "骨转移瘤可能": ("Probable bone metastasis", "Indeterminate"),
    "典型转移": ("Typical bone metastasis", "Metastasis"),
    "超级骨显像": ("Superscan", "Metastasis"),
}
df["label_fine_cn"] = df.raw_class
df["label_fine"] = df.raw_class.map(lambda c: FINE[c][0])
df["label_coarse"] = df.raw_class.map(lambda c: FINE[c][1])
df["label_binary"] = df.label_coarse.isin(["Indeterminate", "Metastasis"]).map(
    {True: "Suspicious/Malignant", False: "Normal/Benign"}
)
age = df.age.str.extract(r"(\d+)")[0].astype(int)
df["age"] = age.clip(upper=90).astype(str).where(age < 90, "90+")
df["sex"] = df.sex.map({"男": "M", "女": "F"})
df["exam_year"] = df.exam_date.str[:4]
df["acquisition_template"] = df.layout.map({"A": "T1", "B": "T2_bladder_masked"})
# remove direct identifiers that might appear inside free text
for c in ["clinical_diagnosis", "findings", "impression"]:
    for n in df.name.unique():
        df[c] = df[c].str.replace(n, "[NAME]", regex=False)
    df[c] = df[c].str.replace(r"\d{8,}", "[ID]", regex=True)

# patient-level split: 20% independent test + 10-fold CV on the rest, stratified by fine label
strat = df.label_fine.where(df.label_fine.map(df.label_fine.value_counts()) >= 10, df.label_coarse)
sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
tr, te = next(sgk.split(df, strat, df.patient_id))
df["split"] = "cv"
df.loc[df.index[te], "split"] = "test"
df["fold"] = -1
cv = df[df.split == "cv"]
sgk10 = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=2026)
for k, (_, va) in enumerate(sgk10.split(cv, strat[cv.index], cv.patient_id)):
    df.loc[cv.index[va], "fold"] = k
assert df.groupby("patient_id").split.nunique().max() == 1

cols = [
    "image_id",
    "patient_id",
    "sex",
    "age",
    "exam_year",
    "acquisition_template",
    "department",
    "clinical_diagnosis",
    "findings",
    "impression",
    "label_fine_cn",
    "label_fine",
    "label_coarse",
    "label_binary",
    "split",
    "fold",
]
df = df.sort_values("image_id")
df[cols].to_csv(f"{ROOT}/release/metadata_cn.csv", index=False, encoding="utf-8-sig")
print(pd.crosstab(df.label_fine, df.split, margins=True).to_string())
print(pd.crosstab(df.label_coarse, df.split, margins=True).to_string())
print(df.groupby("fold").size().to_dict())
