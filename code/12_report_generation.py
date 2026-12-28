#!/usr/bin/env python3
"""Step 12: report-generation baselines on the independent test set.
(a) random report from the training partition (reference floor); (b) retrieval-based generation: the
training report
whose text embedding (or whose image embedding) is closest to the test image in the contrastive
model of step 10;
(c) structured generation: a template filled with the skeletal regions and triage category predicted
by the ConvNeXt-S
models of step 8 (per-region thresholds chosen on out-of-fold validation predictions).
Metrics: BLEU-1/4 and ROUGE-L against the English reference report, and clinical efficacy - micro-F1
of the skeletal
regions named in the generated report, accuracy of its triage category and F1 for stating
metastasis.
"""

import glob
import os

import numpy as np
import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
R = f"{ROOT}/results"
m = pd.read_csv(f"{ROOT}/release/metadata.csv")
reg = pd.read_csv(f"{ROOT}/release/lesion_regions.csv").set_index("image_id").loc[m.image_id]
REG = [
    c[2:]
    for c in pd.read_csv(f"{R}/regions/convnext_s/pred_test_fold0.csv").columns
    if c.startswith("y_")
]
Y = reg[REG].values
BOIL = (
    "Whole-body anterior and posterior bone scans were acquired after intravenous injection of "
    "the radiotracer. "
)
ref = (
    "Findings: "
    + m.findings_en.str.replace(BOIL, "", regex=False)
    + " Impression: "
    + m.impression_en
).values


def tok(s):
    return s.lower().replace(",", " ,").replace(".", " .").replace(";", " ;").split()


def rouge_l(a, b):
    a, b = tok(a), tok(b)
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    lcs = dp[-1][-1]
    p, r = lcs / max(len(a), 1), lcs / max(len(b), 1)
    return 0 if lcs == 0 else 2 * p * r / (p + r)


te = np.where(m.split == "test")[0]
tr = np.where(m.split == "cv")[0]
CO = m.label_coarse.values


def score(gen_text, gen_regions, gen_coarse, name):
    sm = SmoothingFunction().method1
    refs = [[tok(ref[i])] for i in te]
    hyp = [tok(t) for t in gen_text]
    return dict(
        method=name,
        BLEU1=corpus_bleu(refs, hyp, weights=(1, 0, 0, 0), smoothing_function=sm),
        BLEU4=corpus_bleu(refs, hyp, smoothing_function=sm),
        ROUGE_L=np.mean([rouge_l(g, ref[i]) for g, i in zip(gen_text, te)]),
        Region_microF1=f1_score(Y[te].ravel(), gen_regions.ravel()),
        Triage_acc=accuracy_score(CO[te], gen_coarse),
        Metastasis_F1=f1_score(CO[te] == "Metastasis", np.asarray(gen_coarse) == "Metastasis"),
    )


rows = []
# (a) random report
for s in range(10):
    j = np.random.RandomState(s).choice(tr, len(te))
    rows.append(score(ref[j], Y[j], CO[j], "Random training report"))
# (b) retrieval-based generation
for f in sorted(glob.glob(f"{R}/retrieval/emb_img_convnext_s*.npy")):
    Im = np.load(f)
    T = np.load(f.replace("emb_img", "emb_txt"))
    for nm, S in [
        ("Retrieval: image-to-report", Im[te] @ T[tr].T),
        ("Retrieval: image-to-image", Im[te] @ Im[tr].T),
    ]:
        j = tr[S.argmax(1)]
        rows.append(score(ref[j], Y[j], CO[j], nm))


# (c) structured generation from image classifiers (ConvNeXt-S)
def ens(task, kind):
    d = [pd.read_csv(f) for f in sorted(glob.glob(f"{R}/{task}/convnext_s/pred_{kind}_fold*.csv"))]
    return pd.concat(d) if kind == "val" else d


val = ens("regions", "val").set_index("image_id")
tst = ens("regions", "test")
Pt = np.mean([x[[f"p_{r}" for r in REG]].values for x in tst], 0)
ids = tst[0].image_id.values
thr = []
for r in REG:
    grid = np.linspace(0.05, 0.95, 19)
    thr.append(grid[np.argmax([f1_score(val[f"y_{r}"], val[f"p_{r}"] > g) for g in grid])])
pos = {i: k for k, i in enumerate(ids)}
Rg = (Pt > np.array(thr)).astype(int)[[pos[i] for i in m.image_id[te]]]
ct = ens("coarse", "test")
cls = [c[2:] for c in ct[0].columns if c.startswith("p_")]
Pc = np.mean([x.filter(like="p_").values for x in ct], 0)
cp = {i: cls[k] for i, k in zip(ct[0].image_id, Pc.argmax(1))}
gc = [cp[i] for i in m.image_id[te]]
NAME = {
    r: r.replace("_", " ")
    .replace("maxilla mandible", "maxilla and mandible")
    .replace("forearm hand", "bones of the forearm and hand")
    .replace("ankle foot", "ankle and foot")
    for r in REG
}
IMP = {
    "Normal": "No abnormal bone metabolism. The whole-body bone scan is unremarkable.",
    "Benign": (
        "Increased bone metabolism at the sites above, likely benign. Regular follow-up "
        "recommended."
    ),
    "Indeterminate": (
        "Increased bone metabolism at the sites above; malignancy cannot be excluded. Clinical "
        "correlation recommended."
    ),
    "Metastasis": (
        "Multifocal abnormally increased bone metabolism, consistent with bone metastases. "
        "Clinical correlation recommended."
    ),
}
gen = []
for k, i in enumerate(te):
    sites = [NAME[r] for r, v in zip(REG, Rg[k]) if v]
    f = (
        "The whole-body bone scan is clear, with uneven radiotracer distribution. Increased "
        "uptake in " + ", ".join(sites) + ". "
        if sites
        else "The whole-body bone scan is clear. "
    ) + "Radiotracer distribution in the remaining skeleton is physiological."
    gen.append(f"Findings: {f} Impression: {IMP[gc[k]]}")
rows.append(score(gen, Rg, gc, "Structured: predicted regions + triage"))
D = pd.DataFrame(rows)
S = D.groupby("method", sort=False).agg(["mean", "std"]).round(3)
S.to_csv(f"{R}/summary_report_generation.csv")
print(S.to_string())
print(
    "\nExample (",
    m.image_id[te[0]],
    ")\nREFERENCE:",
    ref[te[0]][:400],
    "\nSTRUCTURED:",
    gen[0][:400],
)
