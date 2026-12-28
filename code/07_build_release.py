#!/usr/bin/env python3
"""Step 7: attach English translations and write the release metadata (CSV + data dictionary)."""

import json
import os
import re

import pandas as pd

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
T = json.load(open(f"{ROOT}/private/sentence_translation_cn_en.json"))
df = pd.read_csv(f"{ROOT}/release/metadata_cn.csv")


def tr(t):
    if not isinstance(t, str):
        return t
    out = []
    for s in re.split(r"(?<=[。；;])|\n", t):
        s0 = s.strip()
        num = re.match(r"^\s*(\d+)[\.、．]\s*", s0)
        s1 = re.sub(r"^\s*\d+[\.、．]\s*", "", s0)
        if not s1:
            continue
        e = T.get(s1, s1)
        out.append((f"{num.group(1)}. " if num else "") + e)
    return " ".join(out)


for c in ["clinical_diagnosis", "findings", "impression"]:
    df[c + "_en"] = df[c].map(tr)
    df = df.rename(columns={c: c + "_cn"})
DEPT = {
    "胸外科": "Thoracic surgery",
    "肿瘤放疗": "Radiation oncology",
    "肿瘤内科": "Medical oncology",
    "泌尿外科": "Urology",
    "核医学": "Nuclear medicine",
    "乳腺": "Breast surgery",
    "骨科": "Orthopaedics",
    "呼吸": "Respiratory medicine",
}
df["department_en"] = df.department.map(
    lambda d: next((v for k, v in DEPT.items() if k in str(d)), "Other")
)
df["setting"] = df.department.map(lambda d: "Outpatient" if "门诊" in str(d) else "Inpatient")
df = df.drop(columns=["department"])
cols = [
    "image_id",
    "patient_id",
    "sex",
    "age",
    "exam_year",
    "setting",
    "department_en",
    "acquisition_template",
    "label_fine",
    "label_fine_cn",
    "label_coarse",
    "label_binary",
    "split",
    "fold",
    "clinical_diagnosis_en",
    "findings_en",
    "impression_en",
    "clinical_diagnosis_cn",
    "findings_cn",
    "impression_cn",
]
df[cols].to_csv(f"{ROOT}/release/metadata.csv", index=False, encoding="utf-8-sig")
assert not df.findings_en.str.contains(r"[一-鿿]").any()
print(df.department_en.value_counts().to_dict())
print(df[["findings_en", "impression_en"]].head(2).to_string())
