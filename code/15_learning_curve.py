#!/usr/bin/env python3
"""Step 15: learning curve (ResNet-50) - test AUC of the 10-fold ensemble and CV AUC vs training-set
size."""

import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

R = os.environ.get("BONESCINTDB_ROOT", "..") + "/results"


def auc(y, P):
    return roc_auc_score(y, P[:, 1]) if P.shape[1] == 2 else roc_auc_score(y, P, multi_class="ovr")


rows = []
for t in ["metastasis", "coarse"]:
    for f in [0.25, 0.5, 0.75, 1.0]:
        d = f"{R}/{t}/resnet50" + ("" if f == 1 else f"_frac{f:g}")
        te = [pd.read_csv(f"{d}/pred_test_fold{k}.csv") for k in range(10)]
        y = te[0].y.values
        P = np.mean([x.filter(like="p_").values for x in te], 0)
        cv = [
            auc(v.y.values, v.filter(like="p_").values)
            for v in (pd.read_csv(f"{d}/pred_val_fold{k}.csv") for k in range(10))
        ]
        rs = np.random.RandomState(0)
        bs = []
        for _ in range(1000):
            i = rs.randint(0, len(y), len(y))
            if len(np.unique(y[i])) == P.shape[1]:
                bs.append(auc(y[i], P[i]))
        ntr = np.mean([json.load(open(f"{d}/log_fold{k}.json"))["n_train"] for k in range(10)])
        rows.append(
            dict(
                task=t,
                fraction=f,
                n_train=round(ntr),
                test_auc=auc(y, P),
                lo=np.percentile(bs, 2.5),
                hi=np.percentile(bs, 97.5),
                cv_mean=np.mean(cv),
                cv_sd=np.std(cv),
            )
        )
L = pd.DataFrame(rows)
L.to_csv(f"{R}/learning_curve.csv", index=False)
print(L.round(3).to_string())
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, t, ttl in zip(ax, ["metastasis", "coarse"], ["Metastasis detection", "Four-level triage"]):
    d = L[L.task == t]
    a.errorbar(
        d.n_train,
        d.test_auc,
        yerr=[d.test_auc - d.lo, d.hi - d.test_auc],
        marker="o",
        capsize=4,
        lw=2,
        label="Independent test set (95% CI)",
    )
    a.errorbar(
        d.n_train + 4,
        d.cv_mean,
        yerr=d.cv_sd,
        marker="s",
        capsize=4,
        lw=1.5,
        ls="--",
        label="Cross-validation (mean ± SD)",
    )
    a.set_xlabel("Training examinations")
    a.set_ylabel("AUC")
    a.set_title(ttl)
    a.set_ylim(0.5, 1.0)
    a.legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(os.environ.get("BONESCINTDB_ROOT", "..") + "/figures/fig_learning_curve.png", dpi=300)
plt.savefig(os.environ.get("BONESCINTDB_ROOT", "..") + "/figures/fig_learning_curve.pdf")
