#!/usr/bin/env python3
"""Step 13: label-report consistency. A text classifier trained only on the report (findings +
impression)
predicts the image label on the same patient-level splits; high agreement indicates labels faithful
to the reports.
"""

import os

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
m = pd.read_csv(f"{ROOT}/release/metadata.csv")
m["text"] = m.findings_cn.fillna("") + " " + m.impression_cn.fillna("")
out = []
for task in ["metastasis", "binary", "coarse", "fine"]:
    d = m.copy()
    col = {
        "binary": "label_binary",
        "coarse": "label_coarse",
        "fine": "label_fine",
        "metastasis": "label_coarse",
    }[task]
    if task == "metastasis":
        d = d[d.label_coarse != "Indeterminate"]
        d[col] = d[col].where(d[col] == "Metastasis", "Normal/Benign")
    if task == "fine":
        vc = d.label_fine.value_counts()
        d = d[d.label_fine.isin(vc[vc >= 14].index)]
    cls = sorted(d[col].unique())
    y = d[col].map({c: i for i, c in enumerate(cls)}).values
    tr, te = (d.split == "cv").values, (d.split == "test").values
    for name, field in [
        ("impression", "impression_cn"),
        ("findings", "findings_cn"),
        ("findings+impression", "text"),
        ("impression_en", "impression_en"),
        ("findings_en", "findings_en"),
    ]:
        vec = (
            TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True, min_df=2)
            if not field.endswith("_en")
            else TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        )
        clf = make_pipeline(vec, LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))
        clf.fit(d[field].fillna("")[tr], y[tr])
        P = clf.predict_proba(d[field].fillna("")[te])
        yh = P.argmax(1)
        A = (
            roc_auc_score(y[te], P[:, 1])
            if len(cls) == 2
            else roc_auc_score(y[te], P, multi_class="ovr")
        )
        out.append(
            dict(
                task=task,
                text=name,
                n_test=te.sum(),
                AUC=round(A, 3),
                Acc=round(accuracy_score(y[te], yh), 3),
                BalAcc=round(balanced_accuracy_score(y[te], yh), 3),
                MacroF1=round(f1_score(y[te], yh, average="macro"), 3),
                Kappa=round(cohen_kappa_score(y[te], yh), 3),
            )
        )
r = pd.DataFrame(out)
r.to_csv(f"{ROOT}/results/report_label_consistency.csv", index=False)
print(r.to_string())
