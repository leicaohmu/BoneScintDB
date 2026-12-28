#!/usr/bin/env python3
"""Step 10: per-region AUC of report-supervised skeletal-region localisation, and the view
comparison."""

import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
r = pd.read_csv(f"{ROOT}/results/summary_regions.csv").set_index("model")
reg = [c for c in r.columns if c not in ("CV_meanAUC", "Test_meanAUC")]
order = r.loc["ConvNeXt-S", reg].sort_values(ascending=False).index
fig, ax = plt.subplots(2, 1, figsize=(13, 8.5))
for lab, c, off in [("ConvNeXt-S", "#4878CF", -0.2), ("ResNet-50", "#E8A33D", 0.2)]:
    ax[0].bar(
        np.arange(len(order)) + off,
        r.loc[lab, order],
        0.4,
        color=c,
        label=f"{lab} (mean {float(r.loc[lab,'Test_meanAUC']):.3f})",
    )
ax[0].axhline(0.5, ls="--", c="grey", lw=1)
ax[0].set_ylim(0.4, 1)
ax[0].set_ylabel("Test AUC")
ax[0].set_xticks(range(len(order)))
ax[0].set_xticklabels([o.replace("_", " ") for o in order], rotation=40, ha="right", fontsize=8.5)
ax[0].legend(frameon=False, fontsize=9, loc="lower left")
ax[0].set_title(
    "a  Skeletal-region localisation supervised by report findings", loc="left", fontweight="bold"
)
for lab, c, off in [
    ("resnet50_ANT", "#9BB7E0", -0.27),
    ("resnet50_POST", "#5C7FB8", 0),
    ("ResNet-50", "#1F3D73", 0.27),
]:
    name = {
        "resnet50_ANT": "Anterior only",
        "resnet50_POST": "Posterior only",
        "ResNet-50": "Anterior + posterior",
    }[lab]
    ax[1].bar(
        np.arange(len(order)) + off,
        r.loc[lab, order],
        0.27,
        color=c,
        label=f"{name} (mean {float(r.loc[lab,'Test_meanAUC']):.3f})",
    )
ax[1].axhline(0.5, ls="--", c="grey", lw=1)
ax[1].set_ylim(0.4, 1)
ax[1].set_ylabel("Test AUC")
ax[1].set_xticks(range(len(order)))
ax[1].set_xticklabels([o.replace("_", " ") for o in order], rotation=40, ha="right", fontsize=8.5)
ax[1].legend(frameon=False, fontsize=9, loc="lower left", ncol=3)
ax[1].set_title(
    "b  Contribution of anterior and posterior views (ResNet-50)", loc="left", fontweight="bold"
)
plt.tight_layout()
plt.savefig(f"{ROOT}/figures/fig_regions.png", dpi=300)
plt.savefig(f"{ROOT}/figures/fig_regions.pdf")
print("ok")
