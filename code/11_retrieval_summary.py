#!/usr/bin/env python3
"""Step 11: summarise image-report retrieval over seeds."""

import glob
import json
import os

import pandas as pd

R = os.environ.get("BONESCINTDB_ROOT", "..") + "/results/retrieval"
rows = []
for s in ["zeroshot", "biomedclip", "convnext"]:
    js = [json.load(open(f)) for f in sorted(glob.glob(f"{R}/{s}_s*.json"))]
    if not js:
        continue
    df = pd.DataFrame([j["test"] for j in js])
    r = {"setting": s, "n_seeds": len(js)}
    for c in df.columns:
        r[c] = f"{df[c].mean():.3f}" if len(js) == 1 else f"{df[c].mean():.3f} ± {df[c].std():.3f}"
    rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(f"{R}/../summary_retrieval.csv", index=False)
print(t.T.to_string())
