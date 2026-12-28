#!/usr/bin/env python3
"""Step 8: baseline classifiers (technical validation).
python 08_train.py --task coarse --model resnet50 --fold 0 --gpu 0
Input = anterior and posterior views placed side by side (inverted grayscale, 518x378)."""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.v2 as T
from PIL import Image, ImageOps

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="coarse")
ap.add_argument("--model", default="resnet50")
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--gpu", default="0")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--patience", type=int, default=8)
ap.add_argument("--view", default="both", choices=["both", "ANT", "POST"])
ap.add_argument("--frac", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--bs", type=int, default=16)
args = ap.parse_args()
os.environ["HF_HUB_OFFLINE"] = "1"
torch.manual_seed(args.fold)
np.random.seed(args.fold)
ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
dev = f"cuda:{args.gpu}"
OUTD = (
    f"{ROOT}/results/{args.task}/{args.model}"
    + (f"_lr{args.lr:g}" if args.lr != 1e-4 else "")
    + (f"_{args.view}" if args.view != "both" else "")
    + (f"_frac{args.frac:g}" if args.frac < 1 else "")
)
os.makedirs(OUTD, exist_ok=True)
H, W = 518, 378

df = pd.read_csv(f"{ROOT}/release/metadata_cn.csv")
col = {
    "regions": "label_coarse",
    "coarse": "label_coarse",
    "binary": "label_binary",
    "fine": "label_fine",
    "metastasis": "label_coarse",
}[args.task]
if args.task == "metastasis":  # Metastasis vs Normal/Benign; Indeterminate excluded
    df = df[df.label_coarse != "Indeterminate"].assign(
        label_coarse=lambda d: d.label_coarse.where(d.label_coarse == "Metastasis", "Normal/Benign")
    )
if args.task == "fine":  # fine-grained benchmark: classes with >= 14 examinations
    vc = df.label_fine.value_counts()
    df = df[df.label_fine.isin(vc[vc >= 14].index)]
if (
    args.task == "regions"
):  # multi-label: skeletal regions with reported increased uptake (>= 20 positive exams)
    reg = pd.read_csv(f"{ROOT}/release/lesion_regions.csv")
    rc = [c for c in reg.columns[1:] if reg[c].sum() >= 20]
    df = df.merge(reg[["image_id"] + rc], on="image_id")
    classes = rc
    df = df.assign(y=list(df[rc].values.astype("float32"))).reset_index(drop=True)
else:
    classes = sorted(df[col].unique())
    cidx = {c: i for i, c in enumerate(classes)}
    df = df.assign(y=df[col].map(cidx)).reset_index(drop=True)


def load(iid):
    ps = [
        ImageOps.invert(Image.open(f"{ROOT}/release/images/{v}/{iid}.png").convert("L"))
        for v in ("ANT", "POST")
    ]
    ps = [p.resize((W // 2, H), Image.BILINEAR) for p in ps]
    return [torch.from_numpy(np.asarray(p)).float().div(255)[None] for p in ps]


IM = {i: load(i) for i in df.image_id}

aug = T.Compose(
    [
        T.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.95, 1.05)),
        T.ColorJitter(brightness=0.2, contrast=0.2),
    ]
)
MEAN, STD = (
    torch.tensor([0.485, 0.456, 0.406])[:, None, None],
    torch.tensor([0.229, 0.224, 0.225])[:, None, None],
)


class DS(torch.utils.data.Dataset):
    def __init__(s, d, train):
        s.d, s.train = d.reset_index(drop=True), train

    def __len__(s):
        return len(s.d)

    def __getitem__(s, i):
        a, p = IM[s.d.image_id[i]]
        if s.train:
            a, p = aug(a), aug(p)
            if np.random.rand() < 0.5:
                a, p = a.flip(-1), p.flip(-1)
        x = {"both": torch.cat([a, p], -1), "ANT": a, "POST": p}[args.view].repeat(3, 1, 1)
        return (x - MEAN) / STD, s.d.y[i]


class Dino(nn.Module):
    def __init__(s, n):
        super().__init__()
        from transformers import AutoModel

        s.b = AutoModel.from_pretrained("facebook/dinov2-small")
        s.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * s.b.config.hidden_size, n))

    def forward(s, x):
        o = s.b(pixel_values=x).last_hidden_state
        return s.h(torch.cat([o[:, 0], o[:, 1:].mean(1)], 1))


def build(name, n):
    ck = torch.hub.get_dir() + "/checkpoints/"
    if name == "resnet50":
        m = torchvision.models.resnet50()
        m.load_state_dict(torch.load(ck + "resnet50-11ad3fa6.pth"))
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, n))
    elif name == "convnext_s":
        m = torchvision.models.convnext_small()
        m.load_state_dict(torch.load(ck + "convnext_small-0c510722.pth"))
        m.classifier[2] = nn.Sequential(nn.Dropout(0.3), nn.Linear(768, n))
    elif name == "dinov2_s":
        m = Dino(n)
    return m


cv, test = df[df.split == "cv"], df[df.split == "test"]
tr, va = cv[cv.fold != args.fold], cv[cv.fold == args.fold]
if args.frac < 1:  # learning curve: keep a stratified, patient-level fraction of the training folds
    pats = tr.groupby("patient_id")[col].first()
    rs = np.random.RandomState(100 + args.fold)
    keep = (
        pats.groupby(pats)
        .apply(lambda g: g.sample(max(1, int(round(len(g) * args.frac))), random_state=rs))
        .index.get_level_values(-1)
    )
    tr = tr[tr.patient_id.isin(keep)]


def L(d, t):
    return torch.utils.data.DataLoader(
        DS(d, t), batch_size=args.bs, shuffle=t, num_workers=4, drop_last=t and len(d) > args.bs
    )


m = build(args.model, len(classes)).to(dev)
ML = args.task == "regions"
if ML:
    Y = np.stack(tr.y.values)
    w = torch.tensor(
        ((len(Y) - Y.sum(0)) / Y.sum(0).clip(1)) ** 0.5, dtype=torch.float32, device=dev
    )
    crit = nn.BCEWithLogitsLoss(pos_weight=w)
else:
    w = torch.tensor(
        len(tr) / (len(classes) * np.bincount(tr.y, minlength=len(classes)).clip(1)),
        dtype=torch.float32,
        device=dev,
    )
    crit = nn.CrossEntropyLoss(weight=w)
act = (lambda z: z.float().sigmoid()) if ML else (lambda z: z.float().softmax(1))
opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
scaler = torch.cuda.amp.GradScaler()


def predict(d):
    m.eval()
    P = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, _ in L(d, False):
            x = x.to(dev)
            P.append(((act(m(x)) + act(m(x.flip(-1)))) / 2).cpu())
    return torch.cat(P).numpy()


best, bad, log, t0 = 1e9, 0, [], time.time()
for ep in range(args.epochs):
    m.train()
    tl = 0
    for x, y in L(tr, True):
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = crit(m(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        tl += loss.item() * len(y)
    sch.step()
    pv = torch.tensor(predict(va))
    if ML:
        vl = nn.functional.binary_cross_entropy(
            pv.clamp(1e-6, 1 - 1e-6), torch.tensor(np.stack(va.y.values)), weight=None
        ).item()
    else:
        vl = nn.functional.nll_loss(
            torch.log(pv + 1e-8), torch.tensor(va.y.values), weight=w.cpu()
        ).item()
    log.append(dict(epoch=ep, train_loss=tl / len(tr), val_loss=vl))
    if vl < best - 1e-4:
        best, bad = vl, 0
        torch.save(m.state_dict(), f"{OUTD}/fold{args.fold}.pt")
    else:
        bad += 1
        if bad >= args.patience:
            break
m.load_state_dict(torch.load(f"{OUTD}/fold{args.fold}.pt"))
for name, d in [("val", va), ("test", test)]:
    p = predict(d)
    out = pd.DataFrame(p, columns=[f"p_{c}" for c in classes])
    if ML:
        for j, c in enumerate(classes):
            out.insert(j, f"y_{c}", np.stack(d.y.values)[:, j])
    else:
        out.insert(0, "y", d.y.values)
    out.insert(0, "image_id", d.image_id.values)
    out.to_csv(f"{OUTD}/pred_{name}_fold{args.fold}.csv", index=False)
os.remove(f"{OUTD}/fold{args.fold}.pt")
json.dump(
    dict(
        classes=classes,
        log=log,
        minutes=(time.time() - t0) / 60,
        n_train=len(tr),
        n_val=len(va),
        n_test=len(test),
    ),
    open(f"{OUTD}/log_fold{args.fold}.json", "w"),
    indent=1,
)
print(
    args.task,
    args.model,
    args.fold,
    "done",
    f"{(time.time()-t0)/60:.1f} min, epochs {len(log)}, best val loss {best:.3f}",
)
