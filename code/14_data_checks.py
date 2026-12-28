#!/usr/bin/env python3
"""Step 14: data-level checks. (1) near-duplicate images (difference hash + pixel correlation) and
cross-split leakage;
(2) split balance; (3) clinical plausibility of report-derived regions by diagnostic group; (4)
report statistics.
"""

import itertools
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.stats import chi2_contingency, kruskal

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
m = pd.read_csv(f"{ROOT}/release/metadata.csv")
reg = pd.read_csv(f"{ROOT}/release/lesion_regions.csv")


# (1) near-duplicates
def vec(i):
    a = [
        np.asarray(
            Image.open(f"{ROOT}/release/images/{v}/{i}.png").convert("L").resize((48, 128)),
            dtype=np.float32,
        )
        for v in ("ANT", "POST")
    ]
    return np.concatenate([x.ravel() for x in a])


def dhash(i):
    a = np.concatenate(
        [
            np.asarray(
                Image.open(f"{ROOT}/release/images/{v}/{i}.png").convert("L").resize((9, 24)),
                dtype=np.int16,
            )
            for v in ("ANT", "POST")
        ],
        1,
    )
    return (np.diff(a, axis=1) > 0).ravel()


V = np.stack([vec(i) for i in m.image_id])
V = (V - V.mean(1, keepdims=True)) / V.std(1, keepdims=True)
C = V @ V.T / V.shape[1]
D = np.stack([dhash(i) for i in m.image_id])
pairs = []
for a, b in itertools.combinations(range(len(m)), 2):
    ham = int((D[a] != D[b]).sum())
    if C[a, b] > 0.97 or ham <= 10:
        pairs.append(
            dict(
                a=m.image_id[a],
                b=m.image_id[b],
                corr=round(float(C[a, b]), 4),
                hamming=ham,
                same_patient=m.patient_id[a] == m.patient_id[b],
                cross_split=m.split[a] != m.split[b],
            )
        )
P = pd.DataFrame(pairs)
off = C[np.triu_indices(len(m), 1)]
print(
    "pixel correlation between different examinations: median %.3f, 99.9th pct %.3f, max %.3f"
    % (np.median(off), np.percentile(off, 99.9), off.max())
)
print(
    "flagged near-duplicate pairs:",
    len(P),
    "| same patient:",
    int(P.same_patient.sum()) if len(P) else 0,
    "| cross split:",
    int(P.cross_split.sum()) if len(P) else 0,
)
if len(P):
    print(P.sort_values("corr", ascending=False).head(10).to_string())
same = [
    C[a, b]
    for a, b in itertools.combinations(range(len(m)), 2)
    if m.patient_id[a] == m.patient_id[b]
]
print("repeat examinations of same patient: n pairs", len(same), "corr", np.round(same, 3))
# (2) split balance
sb = pd.crosstab(m.label_coarse, m.split)
sb["test_%"] = (sb.test / sb.sum(1) * 100).round(1)
print(sb.to_string())
chi = chi2_contingency(pd.crosstab(m.label_coarse, m.split).values)
print("chi2 coarse x split p=%.3f" % chi[1])
age = pd.to_numeric(m.age.replace("90+", 90))
print(
    "age median cv %.0f test %.0f; male%% cv %.1f test %.1f"
    % (
        age[m.split == "cv"].median(),
        age[m.split == "test"].median(),
        (m[m.split == "cv"].sex == "M").mean() * 100,
        (m[m.split == "test"].sex == "M").mean() * 100,
    )
)
fb = pd.crosstab(m.label_fine, m.split)
fb.to_csv(f"{ROOT}/results/split_balance_fine.csv")
# (3) plausibility of report-derived regions
R = reg.set_index("image_id").loc[m.image_id]
R.index = m.index
AX = [
    "skull",
    "vertebrae_unspecified",
    "cervical_spine",
    "thoracic_spine",
    "lumbar_spine",
    "sacrum_coccyx",
    "ribs",
    "sternum",
    "pelvis",
    "scapula",
    "clavicle",
]
JT = [
    "shoulder_joint",
    "elbow_joint",
    "hip_joint",
    "knee_joint",
    "ankle_foot",
    "forearm_hand",
    "maxilla_mandible",
]
m["n_regions"] = R.sum(1)
m["n_axial"] = R[AX].sum(1)
m["axial_any"] = (
    R[["thoracic_spine", "lumbar_spine", "ribs", "pelvis", "cervical_spine", "sacrum_coccyx"]].sum(
        1
    )
    > 0
)
m["spine_any"] = (
    R[
        [
            "vertebrae_unspecified",
            "cervical_spine",
            "thoracic_spine",
            "lumbar_spine",
            "sacrum_coccyx",
        ]
    ].sum(1)
    > 0
)
g = m.groupby("label_coarse").agg(
    n=("image_id", "size"),
    regions_median=("n_regions", "median"),
    axial_median=("n_axial", "median"),
    spine_pct=("spine_any", lambda x: round(x.mean() * 100, 1)),
    joint_pct=("image_id", lambda x: round((R.loc[x.index, JT].sum(1) > 0).mean() * 100, 1)),
)
print(g.loc[["Normal", "Benign", "Indeterminate", "Metastasis"]].to_string())
print(
    "Kruskal-Wallis axial regions across groups p=%.2e"
    % kruskal(*[m.n_axial[m.label_coarse == c] for c in g.index]).pvalue
)
g.to_csv(f"{ROOT}/results/region_plausibility.csv")
CO = ["Normal", "Benign", "Indeterminate", "Metastasis"]
order = AX + JT + [c for c in R.columns if c not in AX + JT]
H = pd.DataFrame({c: R[m.label_coarse == c].mean() * 100 for c in CO}).loc[order]
fig, ax = plt.subplots(figsize=(6.5, 8))
im = ax.imshow(H.values, cmap="Reds", aspect="auto", vmin=0, vmax=100)
ax.set_xticks(range(4))
ax.set_xticklabels(CO)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([o.replace("_", " ") for o in order], fontsize=8)
for i in range(H.shape[0]):
    for j in range(4):
        ax.text(
            j,
            i,
            f"{H.values[i, j]:.0f}",
            ha="center",
            va="center",
            fontsize=7,
            color="white" if H.values[i, j] > 60 else "black",
        )
ax.axhline(len(AX) - 0.5, c="k", lw=1)
plt.colorbar(im, ax=ax, label="Examinations with reported uptake (%)", shrink=0.6)
ax.set_title("Reported uptake by skeletal region and diagnostic group", fontsize=10)
plt.tight_layout()
plt.savefig(f"{ROOT}/figures/fig_region_by_group.png", dpi=300)
plt.savefig(f"{ROOT}/figures/fig_region_by_group.pdf")
# (4) report statistics
for c in ["findings_cn", "impression_cn"]:
    print(
        c,
        "characters median (IQR):",
        m[c].str.len().median(),
        m[c].str.len().quantile([0.25, 0.75]).tolist(),
    )
for c in ["findings_en", "impression_en"]:
    print(
        c,
        "words median (IQR):",
        m[c].str.split().str.len().median(),
        m[c].str.split().str.len().quantile([0.25, 0.75]).tolist(),
    )
print("unique impressions:", m.impression_cn.nunique(), "of", len(m))
