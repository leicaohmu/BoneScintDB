#!/usr/bin/env python3
"""Step 9: evaluate baselines. CV metrics on validation folds; test metrics from the 10-fold
ensemble."""

import glob
import json
import os

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
R = f"{ROOT}/results"
FIG = f"{ROOT}/figures"
os.makedirs(FIG, exist_ok=True)
MODELS = {
    "resnet50": "ResNet-50",
    "convnext_s": "ConvNeXt-S",
    "dinov2_s": "DINOv2 ViT-S/14",
    "dinov2_s_lr2e-05": "DINOv2 ViT-S/14 (lr 2e-5)",
}
TASKS = {
    "metastasis": "Metastasis detection",
    "binary": "Normal/benign vs suspicious/malignant",
    "coarse": "Four-level triage",
    "fine": "Fine-grained diagnosis (10 classes)",
}


def auc(y, P):
    return (
        roc_auc_score(y, P[:, 1])
        if P.shape[1] == 2
        else roc_auc_score(y, P, multi_class="ovr", average="macro", labels=range(P.shape[1]))
    )


def metrics(y, P):
    yh = P.argmax(1)
    return dict(
        AUC=auc(y, P),
        BalAcc=balanced_accuracy_score(y, yh),
        MacroF1=f1_score(y, yh, average="macro"),
        Acc=accuracy_score(y, yh),
    )


def boot(y, P, n=1000, seed=0):
    rs = np.random.RandomState(seed)
    out = []
    for _ in range(n):
        i = rs.randint(0, len(y), len(y))
        if len(np.unique(y[i])) < P.shape[1]:
            continue
        out.append(list(metrics(y[i], P[i]).values()))
    return np.percentile(np.array(out), [2.5, 97.5], axis=0)


rows, ens = [], {}
for t in TASKS:
    for m in MODELS:
        d = f"{R}/{t}/{m}"
        if len(glob.glob(f"{d}/pred_test_fold*.csv")) < 10:
            print("incomplete", t, m)
            continue
        classes = json.load(open(f"{d}/log_fold0.json"))["classes"]
        cvm = []
        for k in range(10):
            v = pd.read_csv(f"{d}/pred_val_fold{k}.csv")
            P = v.filter(like="p_").values
            cvm.append(
                metrics(v.y.values, P)
                if len(np.unique(v.y)) == P.shape[1]
                else dict(metrics(v.y.values, P), AUC=np.nan)
            )
        cvm = pd.DataFrame(cvm)
        te = [pd.read_csv(f"{d}/pred_test_fold{k}.csv") for k in range(10)]
        y = te[0].y.values
        P = np.mean([x.filter(like="p_").values for x in te], 0)
        tm, ci = metrics(y, P), boot(y, P)
        ens[(t, m)] = (y, P, classes)
        r = dict(task=t, model=MODELS[m], n_classes=len(classes))
        for j, k in enumerate(tm):
            r[f"CV_{k}"] = f"{np.nanmean(cvm[k]):.3f} ± {np.nanstd(cvm[k]):.3f}"
            r[f"Test_{k}"] = f"{tm[k]:.3f} ({ci[0, j]:.3f}–{ci[1, j]:.3f})"
        r["epochs_mean"] = np.mean(
            [len(json.load(open(f"{d}/log_fold{k}.json"))["log"]) for k in range(10)]
        )
        rows.append(r)
tab = pd.DataFrame(rows)
tab.to_csv(f"{R}/summary_metrics.csv", index=False)
print(
    tab[
        ["task", "model", "CV_AUC", "Test_AUC", "Test_BalAcc", "Test_MacroF1", "epochs_mean"]
    ].to_string()
)

# ROC figure: one panel per task, macro-average ROC for multiclass
cvauc = {(r["task"], r["model"]): float(r["CV_AUC"].split()[0]) for r in rows}


def shown(t):
    d = [m for m in ["dinov2_s", "dinov2_s_lr2e-05"] if (t, m) in ens]
    best = max(d, key=lambda m: cvauc[(t, MODELS[m])]) if d else None
    return [m for m in ["resnet50", "convnext_s"] if (t, m) in ens] + ([best] if best else [])


FIGT = ["metastasis", "coarse", "fine"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.5))
for a, t in zip(ax, FIGT):
    for m in shown(t):
        lab = MODELS[m].replace(" (lr 2e-5)", "")
        y, P, cl = ens[(t, m)]
        if P.shape[1] == 2:
            fpr, tpr, _ = roc_curve(y, P[:, 1])
            A = roc_auc_score(y, P[:, 1])
        else:
            grid = np.linspace(0, 1, 201)
            tprs = []
            for c in range(P.shape[1]):
                f_, t_, _ = roc_curve(y == c, P[:, c])
                tprs.append(np.interp(grid, f_, t_))
            fpr, tpr, A = grid, np.mean(tprs, 0), auc(y, P)
        a.plot(fpr, tpr, lw=2, label=f"{lab} (AUC = {A:.3f})")
    a.plot([0, 1], [0, 1], "--", c="grey", lw=1)
    a.set_title(TASKS[t], fontsize=10)
    a.set_xlabel("False positive rate")
    a.set_ylabel("True positive rate")
    a.legend(loc="lower right", fontsize=8, frameon=False)
plt.tight_layout()
plt.savefig(f"{FIG}/fig_roc.png", dpi=300)
plt.savefig(f"{FIG}/fig_roc.pdf")

# confusion matrices of best model (by test AUC) per multiclass task
fig, ax = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw=dict(width_ratios=[1, 1.6]))
for a, t in zip(ax, ["coarse", "fine"]):
    cand = [(cvauc[(t, MODELS[m])], m) for m in shown(t)]
    if not cand:
        continue
    _, m = max(cand)
    y, P, cl = ens[(t, m)]
    cm = confusion_matrix(y, P.argmax(1), labels=range(len(cl)))
    a.imshow(cm, cmap="Blues")
    for i in range(len(cl)):
        for j in range(len(cl)):
            a.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    a.set_xticks(range(len(cl)))
    a.set_xticklabels(cl, rotation=60, ha="right", fontsize=7)
    a.set_yticks(range(len(cl)))
    a.set_yticklabels(cl, fontsize=7)
    a.set_xlabel("Predicted")
    a.set_ylabel("Reference")
    a.set_title(f"{TASKS[t]} – {MODELS[m].replace(' (lr 2e-5)', '')}", fontsize=10)
plt.tight_layout()
plt.savefig(f"{FIG}/fig_confusion.png", dpi=300)
plt.savefig(f"{FIG}/fig_confusion.pdf")
print("figures saved")

# ---- confounder checks ----
meta = pd.read_csv(f"{ROOT}/release/metadata.csv").set_index("image_id")
print("\nTest-set AUC, overall and restricted to template T1 or to 2025-2026 examinations:")
for (t, m), (y, P, cl) in ens.items():
    ids = pd.read_csv(f"{R}/{t}/{m}/pred_test_fold0.csv").image_id
    k = (meta.loc[ids, "acquisition_template"] == "T1").values
    k2 = (meta.loc[ids, "exam_year"] >= 2025).values
    line = f"  {t:10s} {MODELS[m]:26s} all n={len(y)} AUC={auc(y, P):.3f}"
    for nm, kk in [("T1 only", k), ("2025-26 only", k2)]:
        line += (
            f" | {nm} n={kk.sum()} AUC={auc(y[kk], P[kk]):.3f}"
            if len(np.unique(y[kk])) == P.shape[1]
            else f" | {nm}: class missing"
        )
    print(line)
# metadata-only baseline: can exam year + template alone predict the label?
for t, col in [
    ("metastasis", "label_coarse"),
    ("binary", "label_binary"),
    ("coarse", "label_coarse"),
]:
    mm = (
        meta
        if t != "metastasis"
        else meta[meta.label_coarse != "Indeterminate"].assign(
            label_coarse=lambda d: d.label_coarse.where(
                d.label_coarse == "Metastasis", "Normal/Benign"
            )
        )
    )
    X = pd.get_dummies(mm[["acquisition_template"]]).assign(year=mm.exam_year - 2019).astype(float)
    cv, te = mm.split == "cv", mm.split == "test"
    cls = sorted(mm[col].unique())
    yy = mm[col].map({c: i for i, c in enumerate(cls)}).values
    lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X[cv], yy[cv])
    Pm = lr.predict_proba(X[te])
    print(f"metadata-only (year + template) {t}: test AUC = {auc(yy[te], Pm):.3f}")

# ---- skeletal-region multi-label task ----
print("\nSkeletal-region localisation (multi-label, test set, 10-fold ensemble):")
reg_rows = []
for m in ["resnet50", "convnext_s", "dinov2_s", "resnet50_ANT", "resnet50_POST"]:
    d = f"{R}/regions/{m}"
    if len(glob.glob(f"{d}/pred_test_fold*.csv")) < 10:
        print("incomplete regions", m)
        continue
    te = [pd.read_csv(f"{d}/pred_test_fold{k}.csv") for k in range(10)]
    regs = [c[2:] for c in te[0].columns if c.startswith("y_")]
    Y = te[0][[f"y_{r}" for r in regs]].values
    P = np.mean([t[[f"p_{r}" for r in regs]].values for t in te], 0)
    cvs = []
    for k in range(10):
        v = pd.read_csv(f"{d}/pred_val_fold{k}.csv")
        cvs.append(
            np.nanmean(
                [
                    (
                        roc_auc_score(v[f"y_{r}"], v[f"p_{r}"])
                        if v[f"y_{r}"].nunique() == 2
                        else np.nan
                    )
                    for r in regs
                ]
            )
        )
    per = {
        r: roc_auc_score(Y[:, j], P[:, j])
        for j, r in enumerate(regs)
        if len(np.unique(Y[:, j])) == 2
    }
    reg_rows.append(
        dict(
            model=MODELS.get(m, m),
            CV_meanAUC=f"{np.mean(cvs):.3f} ± {np.std(cvs):.3f}",
            Test_meanAUC=f"{np.mean(list(per.values())):.3f}",
            **{r: round(a, 3) for r, a in per.items()},
        )
    )
if reg_rows:
    rt = pd.DataFrame(reg_rows)
    rt.to_csv(f"{R}/summary_regions.csv", index=False)
    print(rt.T.to_string())

# ---- view ablation (ResNet-50) ----
print("\nView ablation, ResNet-50, test set (10-fold ensemble):")
for t in ["metastasis", "coarse"]:
    for v in ["", "_ANT", "_POST"]:
        d = f"{R}/{t}/resnet50{v}"
        if len(glob.glob(f"{d}/pred_test_fold*.csv")) < 10:
            continue
        te = [pd.read_csv(f"{d}/pred_test_fold{k}.csv") for k in range(10)]
        y = te[0].y.values
        P = np.mean([x.filter(like="p_").values for x in te], 0)
        mt = metrics(y, P)
        ci = boot(y, P)
        cvv = [
            auc(
                pd.read_csv(f"{d}/pred_val_fold{k}.csv").y.values,
                pd.read_csv(f"{d}/pred_val_fold{k}.csv").filter(like="p_").values,
            )
            for k in range(10)
        ]
        print(
            f"  {t:10s} {('both' if not v else v[1:]):5s} CV AUC {np.mean(cvv):.3f} ± "
            f"{np.std(cvv):.3f}  test AUC {mt['AUC']:.3f} ({ci[0,0]:.3f}-{ci[1,0]:.3f})  BalAcc "
            f"{mt['BalAcc']:.3f}"
        )
