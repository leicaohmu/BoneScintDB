#!/usr/bin/env python3
"""Step 2c: harmonise examination labels with the signed report impression.
Examinations filed under a normal/benign category whose impression states bone metastasis as the
diagnosis
(not as one item of a differential) are relabelled from the report: 'consider bone metastasis' ->
Typical bone
metastasis (Metastasis); 'bone metastasis possible' -> Probable bone metastasis (Indeterminate).
Splits and folds are left unchanged. A log of all changes is written to
results/label_harmonisation.csv.
"""

import os
import re

import pandas as pd

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
DIFF = ["不除外", "①", "②", "待排", "除外", "可能性小", "不考虑", "1.代谢", "考虑：", "考虑:"]


def decision(imp):
    for s in re.split(r"\n|(?<=。)", str(imp)):
        if "转移" in s and not any(k in s for k in DIFF):
            return ("probable" if "可能" in s else "definite"), s.strip()
    return None, None


NEW = {
    "definite": ("Typical bone metastasis", "典型转移", "Metastasis"),
    "probable": ("Probable bone metastasis", "骨转移瘤可能", "Indeterminate"),
}
m = pd.read_csv(f"{ROOT}/release/metadata.csv")
mc = pd.read_csv(f"{ROOT}/release/metadata_cn.csv")
log = []
for i, r in m.iterrows():
    if r.label_coarse not in ("Normal", "Benign"):
        continue
    k, sent = decision(r.impression_cn)
    if k is None:
        continue
    fine, fine_cn, coarse = NEW[k]
    log.append(
        dict(
            image_id=r.image_id,
            old_fine=r.label_fine,
            old_coarse=r.label_coarse,
            new_fine=fine,
            new_coarse=coarse,
            rule=k,
            impression_sentence=sent,
        )
    )
    for d in (m, mc):
        j = d.index[d.image_id == r.image_id][0]
        d.loc[j, ["label_fine", "label_fine_cn", "label_coarse"]] = [fine, fine_cn, coarse]
for d in (m, mc):
    d["label_binary"] = d.label_coarse.isin(["Indeterminate", "Metastasis"]).map(
        {True: "Suspicious/Malignant", False: "Normal/Benign"}
    )
L = pd.DataFrame(log)
print(L[["image_id", "old_fine", "new_fine", "rule"]].to_string())
assert len(L) == 8, len(L)
m.to_csv(f"{ROOT}/release/metadata.csv", index=False, encoding="utf-8-sig")
mc.to_csv(f"{ROOT}/release/metadata_cn.csv", index=False, encoding="utf-8-sig")
L.to_csv(f"{ROOT}/results/label_harmonisation.csv", index=False, encoding="utf-8-sig")
print(m.label_coarse.value_counts().to_dict())
print(m.label_fine.value_counts().to_dict())
