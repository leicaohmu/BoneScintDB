#!/usr/bin/env python3
"""Step 16: descriptive figures/tables of the dataset."""

import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
FIG = f"{ROOT}/figures"
os.makedirs(FIG, exist_ok=True)
df = pd.read_csv(f"{ROOT}/release/metadata_cn.csv")
reg = pd.read_csv(f"{ROOT}/release/lesion_regions.csv")
CO = ["Normal", "Benign", "Indeterminate", "Metastasis"]
COL = dict(zip(CO, ["#4C9F70", "#4878CF", "#E8A33D", "#C44E52"]))

# Fig 1: example images, two per coarse class (ANT|POST)
fig, ax = plt.subplots(1, 8, figsize=(16, 6.2))
k = 0
for c in CO:
    for iid in df[df.label_coarse == c].sample(2, random_state=3).image_id:
        a = Image.open(f"{ROOT}/release/images/ANT/{iid}.png")
        p = Image.open(f"{ROOT}/release/images/POST/{iid}.png")
        t = Image.new("L", (a.width + p.width, max(a.height, p.height)), 255)
        t.paste(a, (0, 0))
        t.paste(p, (a.width, 0))
        ax[k].imshow(t, cmap="gray")
        ax[k].set_xticks([])
        ax[k].set_yticks([])
        lab = df.set_index("image_id").label_fine[iid]
        ax[k].set_title(f"{c}\n{lab}", fontsize=8.5, color=COL[c])
        ax[k].set_xlabel("ANT        POST", fontsize=8)
        for s in ax[k].spines.values():
            s.set_visible(False)
        k += 1
plt.tight_layout()
plt.savefig(f"{FIG}/fig_examples.png", dpi=300)
plt.savefig(f"{FIG}/fig_examples.pdf")

# Fig 2: label distribution + age/sex + region frequency
fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(2, 3)
a = fig.add_subplot(gs[0, :2])
vc = df.groupby(["label_fine", "label_coarse"]).size().reset_index(name="n")
vc["o"] = vc.label_coarse.map({c: i for i, c in enumerate(CO)})
vc = vc.sort_values(["o", "n"], ascending=[True, False])
a.barh(range(len(vc)), vc.n, color=[COL[c] for c in vc.label_coarse])
a.set_yticks(range(len(vc)))
a.set_yticklabels(vc.label_fine, fontsize=8)
a.invert_yaxis()
for i, n in enumerate(vc.n):
    a.text(n + 1, i, str(n), va="center", fontsize=8)
a.set_xlabel("Number of examinations")
a.set_title("a  Diagnostic categories", loc="left", fontweight="bold")
a.legend(
    handles=[plt.Rectangle((0, 0), 1, 1, color=COL[c]) for c in CO],
    labels=CO,
    frameon=False,
    fontsize=8,
    loc="lower right",
)
b = fig.add_subplot(gs[0, 2])
age = pd.to_numeric(df.age.replace("90+", 90))
for s, c in [("M", "#4878CF"), ("F", "#C44E52")]:
    b.hist(
        age[df.sex == s],
        bins=range(30, 100, 5),
        alpha=0.65,
        color=c,
        label={"M": "Male", "F": "Female"}[s],
    )
b.set_xlabel("Age (years)")
b.set_ylabel("Examinations")
b.legend(frameon=False)
b.set_title("b  Age and sex", loc="left", fontweight="bold")
c = fig.add_subplot(gs[1, :])
f = reg.iloc[:, 1:].sum().sort_values(ascending=False)
c.bar(range(len(f)), f.values, color="#7f7f7f")
c.set_xticks(range(len(f)))
c.set_xticklabels([x.replace("_", " ") for x in f.index], rotation=45, ha="right", fontsize=8)
c.set_ylabel("Examinations")
c.set_title(
    "c  Skeletal regions with increased uptake reported in the findings",
    loc="left",
    fontweight="bold",
)
plt.tight_layout()
plt.savefig(f"{FIG}/fig_distribution.png", dpi=300)
plt.savefig(f"{FIG}/fig_distribution.pdf")

# Table 1
age = pd.to_numeric(df.age.replace("90+", 90))
t = []
for g, d in [("All", df)] + [(c, df[df.label_coarse == c]) for c in CO]:
    a_ = age[d.index]
    t.append(
        {
            "Group": g,
            "n": len(d),
            "Patients": d.patient_id.nunique(),
            "Male, n (%)": f"{(d.sex=='M').sum()} ({(d.sex=='M').mean()*100:.1f})",
            "Age, median (IQR)": (
                f"{a_.median():.0f} ({a_.quantile(.25):.0f}–{a_.quantile(.75):.0f})"
            ),
            "Template T2, n": (d.acquisition_template != "T1").sum(),
        }
    )
pd.DataFrame(t).to_csv(f"{FIG}/table1.csv", index=False)
print(pd.DataFrame(t).to_string())
print(df.exam_year.value_counts().sort_index().to_dict())
print(df.clinical_diagnosis.value_counts().head(15).to_string())
