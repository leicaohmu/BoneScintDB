#!/usr/bin/env python3
"""Step 18: (i) gallery of benign mimics and rare categories; (ii) online-only table of descriptive
statistics per
fine-grained category."""

import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
m = pd.read_csv(f"{ROOT}/release/metadata.csv")
reg = pd.read_csv(f"{ROOT}/release/lesion_regions.csv").set_index("image_id")
SHOW = [
    "Fracture",
    "Hypertrophic pulmonary osteoarthropathy",
    "Post-radiotherapy change",
    "Post-arthroplasty change",
    "Avascular necrosis of femoral head",
    "Degenerative change",
    "Metabolic bone disease",
    "Soft-tissue calcification",
    "Superscan",
    "Typical bone metastasis",
]
fig, ax = plt.subplots(2, 5, figsize=(17, 14))
for a, lab in zip(ax.ravel(), SHOW):
    d = m[(m.label_fine == lab) & (m.acquisition_template == "T1")]
    d = d if len(d) else m[m.label_fine == lab]
    iid = d.sample(1, random_state=7).image_id.iloc[0]
    A = Image.open(f"{ROOT}/release/images/ANT/{iid}.png")
    P = Image.open(f"{ROOT}/release/images/POST/{iid}.png")
    t = Image.new("L", (A.width + P.width, max(A.height, P.height)), 255)
    t.paste(A, (0, 0))
    t.paste(P, (A.width, 0))
    a.imshow(t, cmap="gray")
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    n = (m.label_fine == lab).sum()
    co = d.label_coarse.iloc[0]
    a.set_title(f"{lab}\n({co}; n = {n})", fontsize=10)
    a.set_xlabel("ANT            POST", fontsize=8)
plt.tight_layout()
plt.savefig(f"{ROOT}/figures/fig_gallery.png", dpi=250)
plt.savefig(f"{ROOT}/figures/fig_gallery.pdf")
age = pd.to_numeric(m.age.replace("90+", 90))
m["n_regions"] = reg.loc[m.image_id].sum(1).values
order = ["Normal", "Benign", "Indeterminate", "Metastasis"]
rows = []
for (co, lab), d in sorted(
    m.groupby(["label_coarse", "label_fine"]), key=lambda x: (order.index(x[0][0]), -len(x[1]))
):
    a_ = age[d.index]
    rows.append(
        {
            "Coarse category": co,
            "Fine-grained category": lab,
            "Chinese label": d.label_fine_cn.iloc[0],
            "Examinations": len(d),
            "Patients": d.patient_id.nunique(),
            "Male, n (%)": f"{(d.sex == 'M').sum()} ({(d.sex == 'M').mean() * 100:.0f})",
            "Age, median (IQR)": (
                f"{a_.median():.0f} ({a_.quantile(.25):.0f}–{a_.quantile(.75):.0f})"
            ),
            "Regions with uptake, median (IQR)": (
                f"{d.n_regions.median():.0f} "
                f"({d.n_regions.quantile(.25):.0f}–{d.n_regions.quantile(.75):.0f})"
            ),
            "CV / test": f"{(d.split == 'cv').sum()} / {(d.split == 'test').sum()}",
        }
    )
T = pd.DataFrame(rows)
T.to_csv(f"{ROOT}/results/online_table_categories.csv", index=False)
print(T.to_string())
