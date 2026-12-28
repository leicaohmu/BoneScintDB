#!/usr/bin/env python3
"""Step 10: image-report retrieval benchmark (vision-language task).
Settings: (a) zero-shot BiomedCLIP; (b) BiomedCLIP fine-tuned contrastively; (c) ConvNeXt-S image
encoder at native
resolution + BiomedCLIP text encoder, trained contrastively. Train = cross-validation partition
(fold 0 for early
stopping), evaluation = independent test set (103 image-report pairs).
python 10_retrieval.py --setting zeroshot|biomedclip|convnext --gpu 0"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageOps

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import open_clip

ap = argparse.ArgumentParser()
ap.add_argument("--setting", default="convnext")
ap.add_argument("--gpu", default="0")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = f"cuda:{args.gpu}"
ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
OUT = f"{ROOT}/results/retrieval"
os.makedirs(OUT, exist_ok=True)
m = pd.read_csv(f"{ROOT}/release/metadata.csv")
m["text"] = (
    "Impression: "
    + m.impression_en.fillna("")
    + " Findings: "
    + m.findings_en.fillna("").str.replace(
        "Whole-body anterior and posterior bone scans were acquired after intravenous injection "
        "of the radiotracer. ",
        "",
        regex=False,
    )
)
clip, _, _ = open_clip.create_model_and_transforms(
    "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
)
tok = open_clip.get_tokenizer("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
CM, CS = (
    torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None],
    torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None],
)
IM_, IS_ = (
    torch.tensor([0.485, 0.456, 0.406])[:, None, None],
    torch.tensor([0.229, 0.224, 0.225])[:, None, None],
)
H, W = (224, 224) if args.setting != "convnext" else (518, 378)


def load(i):
    ps = [
        ImageOps.invert(Image.open(f"{ROOT}/release/images/{v}/{i}.png").convert("L")).resize(
            (W // 2, H)
        )
        for v in ("ANT", "POST")
    ]
    x = torch.from_numpy(np.concatenate([np.asarray(p) for p in ps], 1).astype(np.float32) / 255)[
        None
    ].repeat(3, 1, 1)
    return (x - CM) / CS if args.setting != "convnext" else (x - IM_) / IS_


X = torch.stack([load(i) for i in m.image_id])
T = tok(list(m.text), context_length=256)


class ConvNeXtCLIP(nn.Module):
    def __init__(s, clip):
        super().__init__()
        b = torchvision.models.convnext_small()
        b.load_state_dict(
            torch.load(torch.hub.get_dir() + "/checkpoints/convnext_small-0c510722.pth")
        )
        b.classifier[2] = nn.Identity()
        s.img = b
        s.proj = nn.Linear(768, 512)
        s.text = clip.text
        s.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def encode_image(s, x):
        return s.proj(s.img(x))

    def encode_text(s, t):
        return s.text(t)


net = clip if args.setting in ("zeroshot", "biomedclip") else ConvNeXtCLIP(clip)
net = net.to(dev)


@torch.no_grad()
def embed(idx):
    net.eval()
    Im, Tt = [], []
    for b in range(0, len(idx), 16):
        j = idx[b : b + 16]
        with torch.autocast("cuda", dtype=torch.float16):
            Im.append(F.normalize(net.encode_image(X[j].to(dev)).float(), dim=-1))
            Tt.append(F.normalize(net.encode_text(T[j].to(dev)).float(), dim=-1))
    return torch.cat(Im).cpu(), torch.cat(Tt).cpu()


def evaluate(idx):
    Im, Tt = embed(idx)
    S = (Im @ Tt.T).numpy()
    n = len(idx)
    lab = m.label_coarse.values[idx]
    fine = m.label_fine.values[idx]
    res = {}
    for name, s in [("i2t", S), ("t2i", S.T)]:
        ranks = np.array([(np.argsort(-s[k]) == k).nonzero()[0][0] + 1 for k in range(n)])
        res[f"{name}_R@1"], res[f"{name}_R@5"], res[f"{name}_R@10"] = [
            (ranks <= k).mean() for k in (1, 5, 10)
        ]
        res[f"{name}_MedR"] = float(np.median(ranks))
        top = np.argsort(-s, 1)
        # diagnosis-consistent precision: retrieved items sharing the query's diagnostic category
        for k in (1, 5):
            res[f"{name}_coarseP@{k}"] = np.mean(
                [(lab[top[q, :k]] == lab[q]).mean() for q in range(n)]
            )
            res[f"{name}_fineP@{k}"] = np.mean(
                [(fine[top[q, :k]] == fine[q]).mean() for q in range(n)]
            )
    res["chance_R@10"] = 10 / n
    res["chance_coarseP"] = float(sum((lab == c).mean() ** 2 for c in np.unique(lab)))
    res["chance_fineP"] = float(sum((fine == c).mean() ** 2 for c in np.unique(fine)))
    return res, S


te = np.where(m.split == "test")[0]
va = np.where(m.fold == 0)[0]
tr = np.where((m.split == "cv") & (m.fold != 0))[0]
log = []
if args.setting != "zeroshot":
    opt = torch.optim.AdamW(
        [
            {"params": [p for n_, p in net.named_parameters() if "text" in n_], "lr": 1e-5},
            {"params": [p for n_, p in net.named_parameters() if "text" not in n_], "lr": 5e-5},
        ],
        weight_decay=0.05,
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    scaler = torch.cuda.amp.GradScaler()
    best, bad = -1, 0
    for ep in range(args.epochs):
        net.train()
        perm = np.random.permutation(tr)
        tl = 0
        for b in range(0, len(perm) - 7, 32):
            j = perm[b : b + 32]
            x = X[j].to(dev)
            if np.random.rand() < 0.5:
                x = x.flip(-1)
            with torch.autocast("cuda", dtype=torch.float16):
                i = F.normalize(net.encode_image(x), dim=-1)
                t = F.normalize(net.encode_text(T[j].to(dev)), dim=-1)
                lg = net.logit_scale.exp().clamp(max=100) * i @ t.T
                y = torch.arange(len(j), device=dev)
                loss = (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y)) / 2
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item()
        sch.step()
        r, _ = evaluate(va)
        score = r["i2t_R@10"] + r["t2i_R@10"] + r["i2t_coarseP@5"]
        log.append(
            dict(
                epoch=ep,
                loss=tl,
                **{k: round(v, 3) for k, v in r.items() if "R@10" in k or "P@5" in k},
            )
        )
        if score > best:
            best, bad = score, 0
            torch.save(net.state_dict(), f"{OUT}/{args.setting}_s{args.seed}.pt")
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(torch.load(f"{OUT}/{args.setting}_s{args.seed}.pt"))
    os.remove(f"{OUT}/{args.setting}_s{args.seed}.pt")
res, S = evaluate(te)
I_all, T_all = embed(
    np.arange(len(m))
)  # embeddings of every examination, used by the report-generation baselines
np.save(f"{OUT}/emb_img_{args.setting}_s{args.seed}.npy", I_all.numpy())
np.save(f"{OUT}/emb_txt_{args.setting}_s{args.seed}.npy", T_all.numpy())
np.save(f"{OUT}/sim_{args.setting}_s{args.seed}.npy", S)
json.dump(
    dict(
        setting=args.setting,
        seed=args.seed,
        epochs=len(log),
        test={k: float(v) for k, v in res.items()},
        log=log,
    ),
    open(f"{OUT}/{args.setting}_s{args.seed}.json", "w"),
    indent=1,
)
print(args.setting, args.seed, "epochs", len(log), {k: round(float(v), 3) for k, v in res.items()})
