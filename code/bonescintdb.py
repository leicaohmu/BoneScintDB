"""Minimal loader for BoneScintDB (no dependencies beyond numpy, pandas and Pillow; PyTorch
optional).

Example
-------
>>> from bonescintdb import BoneScintDB
>>> db = BoneScintDB("/path/to/BoneScintDB")
>>> train = db.subset(split="cv", exclude_fold=0)          # folds 1-9 for training
>>> val   = db.subset(split="cv", fold=0)                   # fold 0 for validation
>>> test  = db.subset(split="test")                         # independent test set
>>> img, rec = db.load(train.image_id.iloc[0], invert=True) # (H, 2W) array: anterior | posterior
>>> rec["impression_en"], rec["label_coarse"]
"""

import os

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

TASKS = {  # benchmark definitions used in the paper
    "metastasis": (
        "label_coarse",
        lambda d: d[d.label_coarse != "Indeterminate"].assign(
            target=lambda x: (x.label_coarse == "Metastasis").astype(int)
        ),
    ),
    "binary": ("label_binary", None),
    "coarse": ("label_coarse", None),
    "fine": ("label_fine", "min14"),  # categories with >= 14 examinations in the whole dataset
}


class BoneScintDB:
    def __init__(self, root):
        self.root = root
        self.meta = pd.read_csv(os.path.join(root, "metadata.csv"))
        self.regions = pd.read_csv(os.path.join(root, "lesion_regions.csv")).set_index("image_id")

    def subset(self, split=None, fold=None, exclude_fold=None):
        d = self.meta
        if split is not None:
            d = d[d.split == split]
        if fold is not None:
            d = d[d.fold == fold]
        if exclude_fold is not None:
            d = d[d.fold != exclude_fold]
        return d.reset_index(drop=True)

    def task(self, name, df=None):
        """Return (dataframe, list of class names, integer targets) for a benchmark task."""
        col, filt = TASKS[name]
        d = self.meta if df is None else df
        if filt == "min14":
            vc = self.meta.label_fine.value_counts()
            keep = sorted(vc[vc >= 14].index)
            d = d[d.label_fine.isin(keep)]
            return (
                d.reset_index(drop=True),
                keep,
                d.label_fine.map({c: i for i, c in enumerate(keep)}).values,
            )
        if filt is not None:
            d = filt(d)
        if name == "metastasis":
            return d.reset_index(drop=True), ["Normal/Benign", "Metastasis"], d.target.values
        classes = sorted(d[col].unique())
        y = d[col].map({c: i for i, c in enumerate(classes)}).values
        return d.reset_index(drop=True), classes, y

    def load(self, image_id, invert=True, size=None):
        """Load the anterior and posterior views side by side. invert=True gives bright uptake on a
        dark
        background; size=(H, W_per_view) resizes each view."""
        views = []
        for v in ("ANT", "POST"):
            im = Image.open(os.path.join(self.root, "images", v, f"{image_id}.png")).convert("L")
            if invert:
                im = ImageOps.invert(im)
            if size is not None:
                im = im.resize((size[1], size[0]), Image.BILINEAR)
            views.append(np.asarray(im))
        h = max(v.shape[0] for v in views)
        views = [np.pad(v, ((0, h - v.shape[0]), (0, 0))) for v in views]
        rec = self.meta.set_index("image_id").loc[image_id].to_dict()
        rec["regions"] = [r for r, v in self.regions.loc[image_id].items() if v]
        return np.concatenate(views, axis=1), rec


try:
    import torch

    class TorchDataset(torch.utils.data.Dataset):
        """PyTorch dataset returning (3 x H x 2W tensor in [0, 1], target)."""

        def __init__(self, db, df, targets, size=(518, 189), transform=None):
            self.db, self.ids, self.y, self.size, self.tf = (
                db,
                list(df.image_id),
                targets,
                size,
                transform,
            )

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, i):
            x, _ = self.db.load(self.ids[i], invert=True, size=self.size)
            x = torch.from_numpy(x.astype(np.float32) / 255)[None].repeat(3, 1, 1)
            return (self.tf(x) if self.tf else x), self.y[i]

except ImportError:
    pass

if __name__ == "__main__":
    import sys

    db = BoneScintDB(sys.argv[1] if len(sys.argv) > 1 else ".")
    for t in TASKS:
        d, cls, y = db.task(t, db.subset(split="test"))
        print(f"{t:10s} test n={len(d):3d} classes={cls}")
    img, rec = db.load(db.meta.image_id.iloc[0])
    print(img.shape, rec["label_fine"], rec["regions"][:5])
