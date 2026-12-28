#!/usr/bin/env python3
"""Step 19: publication versions of Figs 3-8 and Supplementary Fig. S1, drawn at final print size
(double column 180 mm, fonts 6-8 pt) and saved as editable SVG (text kept as text), vector PDF and
600-dpi PNG.
Reads only saved results / released data. An optional Grad-CAM panel (not part of the paper) is
drawn only if results/gradcam_cases_seed9.npz exists.
"""

import glob
import json
import os
import textwrap

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
R = f"{ROOT}/results"
OUT = f"{ROOT}/figures/final"
os.makedirs(OUT, exist_ok=True)
MM = 1 / 25.4
FULL = 180 * MM
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "figure.dpi": 150,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)
CO = ["Normal", "Benign", "Indeterminate", "Metastasis"]
COL = dict(zip(CO, ["#3E9A6A", "#4878CF", "#E39B2D", "#C44E52"]))
MCOL = {"ResNet-50": "#E39B2D", "ConvNeXt-S": "#4878CF", "DINOv2 ViT-S/14": "#6A4C93"}


def save(fig, name):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


def pretty(r):
    return {
        "ankle_foot": "ankle/foot",
        "forearm_hand": "forearm/hand",
        "sacrum_coccyx": "sacrum/coccyx",
        "tibia_fibula": "tibia/fibula",
        "maxilla_mandible": "maxilla/mandible",
        "vertebrae_unspecified": "vertebrae (unspecified)",
    }.get(r, r.replace("_", " "))


def letter(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def pair(iid):
    A = Image.open(f"{ROOT}/release/images/ANT/{iid}.png").convert("L")
    P = Image.open(f"{ROOT}/release/images/POST/{iid}.png").convert("L")
    t = Image.new("L", (A.width + P.width + 8, max(A.height, P.height)), 255)
    t.paste(A, (0, 0))
    t.paste(P, (A.width + 8, 0))
    return t


m = pd.read_csv(f"{ROOT}/release/metadata.csv")
reg = pd.read_csv(f"{ROOT}/release/lesion_regions.csv")

# --- Fig. 2: benign mimics and rare categories, each with the report sentence behind its label ---
# One representative examination per category whose report names the labelled diagnosis; the key
# sentence is the
# released English translation (abridged), with the diagnostic phrase highlighted in the colour of
# the triage level.
CASES = [
    (
        "BS0048",
        "Impression",
        "Increased bone metabolism at right 5th–6th anterior ribs; [[possible fracture]].",
    ),
    (
        "BS0309",
        "Impression",
        "Increased bone metabolism in the cortex of the limb bones, consistent with "
        "[[hypertrophic pulmonary osteoarthropathy]].",
    ),
    (
        "BS0491",
        "Impression",
        "Decreased bone metabolism in parts of the thoracic and lumbar spine, [[likely "
        "post-radiotherapy changes]].",
    ),
    (
        "BS0052",
        "Impression",
        "Abnormal bone metabolism in the right knee joint, consistent with "
        "[[post-knee-arthroplasty changes]].",
    ),
    (
        "BS0128",
        "Impression",
        "Increased bone metabolism in the left femoral head, considering: (1) [[ischemic change "
        "of the femoral head]]; (2) bone metastases.",
    ),
    (
        "BS0092",
        "Impression",
        "Mildly increased bone metabolism at cervical spine; [[possible degenerative changes]].",
    ),
    (
        "BS0484",
        "Impression",
        "Multifocal increased bone metabolism, considering: (1) [[metabolic bone disease]]; (2) "
        "bone metastases.",
    ),
    (
        "BS0115",
        "Impression",
        "Mildly increased metabolism in the cervical spine region and bilateral 1st ribs, "
        "[[possible calcification]].",
    ),
    (
        "BS0157",
        "Findings",
        "Bilateral kidneys not visualized; the whole-body skeleton shows a [[“superscan” "
        "appearance]].",
    ),
    (
        "BS0398",
        "Impression",
        "Multifocal increased bone metabolism, [[consistent with bone metastases]].",
    ),
]
mi = m.set_index("image_id")


def rich(fig, x0, y0, width, prefix, text, col, size=6.2, lh=1.32):
    """Draw wrapped text in figure coordinates; [[...]] is drawn bold in `col`. Returns the y of the
    last baseline."""
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    toks = [(prefix + " ", "#6B7280", "bold")]
    for k, seg in enumerate(text.split("[[")):
        if k == 0:
            toks += [(w + " ", "#2B2F36", "normal") for w in seg.split()]
            continue
        hl, rest = seg.split("]]")
        toks += [(w + " ", col, "bold") for w in hl.split()]
        rest_words = rest.split()
        if rest_words and not rest.startswith(" "):  # punctuation glued to the highlighted phrase
            toks[-1] = (toks[-1][0].rstrip(), col, "bold")
            toks.append((rest_words[0] + " ", "#2B2F36", "normal"))
            rest_words = rest_words[1:]
        toks += [(w + " ", "#2B2F36", "normal") for w in rest_words]
    x, y = x0, y0
    line_h = size * lh / 72 * fig.dpi / H
    for t, c, wt in toks:
        tt = fig.text(x, y, t, fontsize=size, color=c, fontweight=wt, va="top", ha="left")
        w = tt.get_window_extent(renderer=r).width / W
        if x + w > x0 + width and x > x0:
            x, y = x0, y - line_h
            tt.set_position((x, y))
        x += w
    return y


fig = plt.figure(figsize=(FULL, 172 * MM))
cols, rows = 5, 2
L, Rm, T0, Bm = 0.005, 0.005, 0.985, 0.0
cw_ = (1 - L - Rm) / cols
rh_ = (T0 - Bm) / rows
for k, (iid, kind, txt) in enumerate(CASES):
    r_, c_ = divmod(k, cols)
    x0 = L + c_ * cw_
    ytop = T0 - r_ * rh_
    lab, co = mi.label_fine[iid], mi.label_coarse[iid]
    n = (m.label_fine == lab).sum()
    fig.text(
        x0 + cw_ / 2,
        ytop - 0.030,
        "\n".join(textwrap.wrap(lab, 24)),
        fontsize=6.8,
        fontweight="bold",
        ha="center",
        va="bottom",
        color="#2B2F36",
        linespacing=1.1,
    )
    fig.text(
        x0 + cw_ / 2,
        ytop - 0.034,
        f"{co} · n = {n}",
        fontsize=6.2,
        ha="center",
        va="top",
        color=COL[co],
    )
    ax_ = fig.add_axes([x0 + 0.006, ytop - 0.058 - rh_ * 0.60, cw_ - 0.012, rh_ * 0.60])
    ax_.imshow(pair(iid), cmap="gray", interpolation="lanczos")
    ax_.set_xticks([])
    ax_.set_yticks([])
    for sp in ax_.spines.values():
        sp.set_visible(False)
    ax_.text(
        0.25,
        -0.012,
        "ANT",
        transform=ax_.transAxes,
        ha="center",
        va="top",
        fontsize=5.8,
        color="#6B7280",
    )
    ax_.text(
        0.75,
        -0.012,
        "POST",
        transform=ax_.transAxes,
        ha="center",
        va="top",
        fontsize=5.8,
        color="#6B7280",
    )
    yb = ytop - 0.058 - rh_ * 0.60 - 0.022
    ylast = rich(fig, x0 + 0.018, yb, cw_ - 0.030, kind, txt, COL[co])
    fig.add_artist(
        plt.Line2D([x0 + 0.012, x0 + 0.012], [yb + 0.002, ylast - 0.016], color=COL[co], lw=1.2)
    )
    assert ylast > ytop - rh_ + 0.004, (iid, ylast)
save(fig, "Fig3_gallery")

# ---------------- Fig. 4: dataset composition ----------------
mc = pd.read_csv(f"{ROOT}/release/metadata_cn.csv")
fig = plt.figure(figsize=(FULL, 118 * MM))


def flet(x, y, s):
    fig.text(x, y, s, fontsize=9, fontweight="bold", va="top", ha="left")


# (a) fine-grained categories
a = fig.add_axes([0.285, 0.535, 0.335, 0.455])
vc = mc.groupby(["label_fine", "label_coarse"]).size().reset_index(name="n")
vc["o"] = vc.label_coarse.map({c: i for i, c in enumerate(CO)})
vc = vc.sort_values(["o", "n"], ascending=[True, False])
a.barh(range(len(vc)), vc.n, color=[COL[c] for c in vc.label_coarse], height=0.72)
a.set_yticks(range(len(vc)))
a.set_yticklabels(vc.label_fine, fontsize=6.3)
a.invert_yaxis()
a.tick_params(axis="y", length=0)
for i, n in enumerate(vc.n):
    a.text(n + 2, i, str(n), va="center", fontsize=6.2)
a.set_xlabel("Examinations")
a.set_xlim(0, vc.n.max() * 1.15)
a.set_ylim(len(vc) - 0.4, -0.6)
a.legend(
    handles=[plt.Rectangle((0, 0), 1, 1, color=COL[c]) for c in CO],
    labels=CO,
    frameon=False,
    loc="lower right",
    handlelength=1,
    handleheight=1,
)
# (b) age-sex pyramid
age = pd.to_numeric(mc.age.replace("90+", 90))
bins = list(range(30, 100, 10))
lab_b = [f"{lo}–{lo+9}" if lo < 90 else "90+" for lo in bins]
cnt = {
    s: pd.cut(age[mc.sex == s], bins=bins + [200], right=False, labels=lab_b)
    .value_counts()
    .reindex(lab_b)
    .fillna(0)
    .values
    for s in ("M", "F")
}
bx = fig.add_axes([0.715, 0.535, 0.27, 0.42])
yy = np.arange(len(lab_b))
bx.barh(yy, -cnt["M"], color="#4878CF", height=0.72, label=f"Male (n = {(mc.sex == 'M').sum()})")
bx.barh(yy, cnt["F"], color="#C44E52", height=0.72, label=f"Female (n = {(mc.sex == 'F').sum()})")
for i in range(len(yy)):
    if cnt["M"][i]:
        bx.text(-cnt["M"][i] - 2, i, f"{int(cnt['M'][i])}", ha="right", va="center", fontsize=6)
    if cnt["F"][i]:
        bx.text(cnt["F"][i] + 2, i, f"{int(cnt['F'][i])}", ha="left", va="center", fontsize=6)
mx = max(cnt["M"].max(), cnt["F"].max()) * 1.3
bx.set_xlim(-mx, mx)
bx.set_yticks(yy)
bx.set_yticklabels(lab_b)
bx.tick_params(axis="y", length=0)
bx.axvline(0, color="#2B2F36", lw=0.6)
bx.set_xticks([-100, -50, 0, 50, 100])
bx.set_xticklabels(["100", "50", "0", "50", "100"])
bx.set_xlabel("Examinations")
bx.set_ylabel("Age (years)")
bx.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, handlelength=1)
bx.set_ylim(-0.6, len(yy) - 0.4)
# (c) skeletal regions, stacked by triage level
cx = fig.add_axes([0.075, 0.135, 0.91, 0.29])
R2 = reg.set_index("image_id").loc[mc.image_id]
R2.index = mc.index
order = R2.sum().sort_values(ascending=False).index
bot = np.zeros(len(order))
for co in CO:
    v = R2[mc.label_coarse == co][order].sum().values
    cx.bar(
        range(len(order)),
        v,
        bottom=bot,
        color=COL[co],
        width=0.74,
        label=co,
        edgecolor="white",
        linewidth=0.3,
    )
    bot += v
cx.set_xticks(range(len(order)))
cx.set_xticklabels([pretty(x) for x in order], rotation=40, ha="right", rotation_mode="anchor")
cx.set_ylabel("Examinations")
cx.set_xlim(-0.6, len(order) - 0.4)
cx.legend(frameon=False, ncol=4, loc="upper right", handlelength=1, handleheight=1)
flet(0.005, 0.998, "a")
flet(0.645, 0.998, "b")
flet(0.005, 0.455, "c")
save(fig, "Fig4_composition")

# ---------------- Fig. 4: baseline performance ----------------
MODELS = {
    "resnet50": "ResNet-50",
    "convnext_s": "ConvNeXt-S",
    "dinov2_s": "DINOv2 ViT-S/14",
    "dinov2_s_lr2e-05": "DINOv2 ViT-S/14",
}
TASKS = {
    "metastasis": "Metastasis detection",
    "coarse": "Four-level triage",
    "fine": "Fine-grained diagnosis",
}


def auc(y, P):
    return (
        roc_auc_score(y, P[:, 1])
        if P.shape[1] == 2
        else roc_auc_score(y, P, multi_class="ovr", average="macro", labels=range(P.shape[1]))
    )


def ens(t, mname):
    d = f"{R}/{t}/{mname}"
    te = [pd.read_csv(f"{d}/pred_test_fold{k}.csv") for k in range(10)]
    return te[0].y.values, np.mean([x.filter(like="p_").values for x in te], 0)


def cvauc(t, mname):
    d = f"{R}/{t}/{mname}"
    return np.nanmean(
        [
            (
                auc(v.y.values, v.filter(like="p_").values)
                if v.y.nunique() == v.filter(like="p_").shape[1]
                else np.nan
            )
            for v in (pd.read_csv(f"{d}/pred_val_fold{k}.csv") for k in range(10))
        ]
    )


def boot_ci(y, P, n=1000):
    rs = np.random.RandomState(0)
    out = []
    for _ in range(n):
        i = rs.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == P.shape[1]:
            out.append(auc(y[i], P[i]))
    return np.percentile(out, [2.5, 97.5])


fig = plt.figure(figsize=(FULL, 132 * MM))
gs = fig.add_gridspec(
    2,
    3,
    height_ratios=[1, 1.02],
    hspace=0.42,
    wspace=0.38,
    left=0.07,
    right=0.985,
    top=0.965,
    bottom=0.08,
)
SHOWN = {}
for i, t in enumerate(TASKS):
    a = fig.add_subplot(gs[0, i])
    dv = [
        x
        for x in ["dinov2_s", "dinov2_s_lr2e-05"]
        if len(glob.glob(f"{R}/{t}/{x}/pred_test_fold*.csv")) == 10
    ]
    show = ["resnet50", "convnext_s"] + ([max(dv, key=lambda x: cvauc(t, x))] if dv else [])
    SHOWN[t] = show
    for mname in show:
        y, P = ens(t, mname)
        lab = MODELS[mname]
        if P.shape[1] == 2:
            fpr, tpr, _ = roc_curve(y, P[:, 1])
        else:
            fpr = np.linspace(0, 1, 201)
            tpr = np.mean(
                [np.interp(fpr, *roc_curve(y == c, P[:, c])[:2]) for c in range(P.shape[1])], 0
            )
        a.plot(fpr, tpr, color=MCOL[lab], label=f"{lab} ({auc(y, P):.3f})")
    a.plot([0, 1], [0, 1], ls="--", c="#9AA3AF", lw=0.8)
    a.set_aspect("equal")
    a.set_xlim(0, 1)
    a.set_ylim(0, 1.01)
    a.set_title(TASKS[t], fontsize=7.5)
    a.set_xlabel("False positive rate")
    a.set_ylabel("True positive rate" if i == 0 else "")
    a.legend(
        loc="lower right",
        frameon=False,
        fontsize=6,
        title="Model (AUC)",
        title_fontsize=6,
        handlelength=1.4,
    )
    letter(a, "abc"[i], x=-0.12, y=1.04)
# (d) test AUC with 95% bootstrap CI, all tasks and models
gsb = gs[1, :].subgridspec(1, 2, width_ratios=[1, 1.3], wspace=0.55)
d_ = fig.add_subplot(gsb[0])
yl, k = [], 0
for t in TASKS:
    for mname in SHOWN[t]:
        y, P = ens(t, mname)
        A = auc(y, P)
        lo, hi = boot_ci(y, P)
        lab = MODELS[mname]
        d_.plot([lo, hi], [k, k], color=MCOL[lab], lw=1.6, solid_capstyle="round")
        d_.plot(A, k, "o", color=MCOL[lab], ms=4)
        k += 1
    yl.append((k - len(SHOWN[t]) / 2 - 0.5, TASKS[t]))
    k += 0.8
d_.set_yticks([p for p, _ in yl])
d_.set_yticklabels(["\n".join(textwrap.wrap(n, 12)) for _, n in yl])
d_.tick_params(axis="y", length=0)
d_.invert_yaxis()
d_.axvline(0.5, ls="--", c="#9AA3AF", lw=0.8)
d_.set_xlim(0.45, 1.0)
d_.set_xlabel("Test AUC (95% CI)")
d_.legend(
    handles=[plt.Line2D([], [], color=MCOL[m], marker="o", ms=3.5, lw=1.4) for m in MCOL],
    labels=list(MCOL),
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.45, 1.2),
    ncol=3,
    fontsize=5.8,
    handlelength=1.2,
    columnspacing=0.8,
)
letter(d_, "d", x=-0.30, y=1.06)
# (e) per-class one-vs-rest AUC, fine-grained diagnosis, ConvNeXt-S
cl = json.load(open(f"{R}/fine/convnext_s/log_fold0.json"))["classes"]
y, P = ens("fine", "convnext_s")
co_of = m.drop_duplicates("label_fine").set_index("label_fine").label_coarse
rows_ = sorted(
    [
        (roc_auc_score(y == j, P[:, j]), c, int((y == j).sum()))
        for j, c in enumerate(cl)
        if 0 < (y == j).sum() < len(y)
    ],
    reverse=True,
)
e_ = fig.add_subplot(gsb[1])
for j, (A, c, n) in enumerate(rows_):
    e_.barh(j, A, color=COL[co_of[c]], height=0.68, alpha=1 if n >= 5 else 0.45)
    e_.text(A + 0.008, j, f"{A:.2f}", va="center", fontsize=6)
SHORT = {
    "Avascular necrosis of femoral head": "Avascular necrosis",
    "Hypertrophic pulmonary osteoarthropathy": "Pulmonary osteoarthropathy",
    "Increased focal uptake, indeterminate": "Increased focal uptake",
}
e_.set_yticks(range(len(rows_)))
e_.set_yticklabels([f"{SHORT.get(c, c)} ({n})" for _, c, n in rows_], fontsize=6.2)
e_.tick_params(axis="y", length=0)
e_.invert_yaxis()
e_.set_xlim(0.4, 1.06)
e_.axvline(0.5, ls="--", c="#9AA3AF", lw=0.8)
e_.set_xlabel("One-vs-rest test AUC (ConvNeXt-S)")
e_.legend(
    handles=[
        plt.Rectangle((0, 0), 1, 1, color=COL[c])
        for c in CO
        if c in set(co_of[[c for _, c, _ in rows_]])
    ],
    labels=[c for c in CO if c in set(co_of[[c for _, c, _ in rows_]])],
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.3, 1.2),
    ncol=4,
    fontsize=5.8,
    handlelength=1,
    handleheight=1,
    columnspacing=0.8,
)
letter(e_, "e", x=-0.47, y=1.06)
save(fig, "Fig5_performance")

# ---------------- Fig. 5: region localisation ----------------
r = pd.read_csv(f"{R}/summary_regions.csv").set_index("model")
regs = [c for c in r.columns if c not in ("CV_meanAUC", "Test_meanAUC")]
order = r.loc["ConvNeXt-S", regs].sort_values(ascending=False).index
x = np.arange(len(order))
fig, ax = plt.subplots(2, 1, figsize=(FULL, 118 * MM), gridspec_kw=dict(hspace=0.75))
for lab, c, off in [("ConvNeXt-S", "#4878CF", -0.2), ("ResNet-50", "#E39B2D", 0.2)]:
    ax[0].bar(
        x + off,
        r.loc[lab, order].astype(float),
        0.4,
        color=c,
        label=f"{lab} (mean {float(r.loc[lab, 'Test_meanAUC']):.3f})",
    )
for lab, c, off in [
    ("resnet50_ANT", "#A9C0EA", -0.27),
    ("resnet50_POST", "#5C7FB8", 0),
    ("ResNet-50", "#1F3D73", 0.27),
]:
    name = {
        "resnet50_ANT": "Anterior only",
        "resnet50_POST": "Posterior only",
        "ResNet-50": "Anterior + posterior",
    }[lab]
    ax[1].bar(
        x + off,
        r.loc[lab, order].astype(float),
        0.27,
        color=c,
        label=f"{name} (mean {float(r.loc[lab, 'Test_meanAUC']):.3f})",
    )
for i, a in enumerate(ax):
    a.axhline(0.5, ls="--", c="#9AA3AF", lw=0.8)
    a.set_ylim(0.4, 1.0)
    a.set_ylabel("Test AUC")
    a.set_xlim(-0.6, len(order) - 0.4)
    a.set_xticks(x)
    a.set_xticklabels([pretty(o) for o in order], rotation=40, ha="right", rotation_mode="anchor")
    a.legend(frameon=False, loc="upper right", ncol=3 if i else 2, bbox_to_anchor=(1, 1.2))
    letter(a, "ab"[i], x=-0.05, y=1.06)
save(fig, "Fig6_regions")

# ---------------- Fig. 6: Grad-CAM ----------------
gp = f"{R}/gradcam_cases_seed{os.environ.get('GC_SEED', '9')}.npz"
if os.path.exists(gp):
    g = np.load(gp, allow_pickle=True)
    fig, ax = plt.subplots(
        2, 4, figsize=(FULL, 158 * MM), gridspec_kw=dict(wspace=0.08, hspace=0.22)
    )
    for a, img, cam, iid, p, txt in zip(
        ax.ravel(), g["img"], g["cam"], g["ids"], g["prob"], g["text"]
    ):
        a.imshow(img, cmap="gray")
        a.imshow(np.ma.masked_less(cam, 0.3), cmap="jet", alpha=0.35, vmin=0, vmax=1)
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        a.set_title(f"{iid}   p = {p:.2f}", fontsize=6.8, loc="center")
        w = textwrap.wrap(str(txt).strip(), 34)
        if len(w) > 4:
            w = w[:4]
            w[-1] = w[-1].rstrip(",;. ") + " …"
        a.set_xlabel(
            "\n".join(w), fontsize=6, linespacing=1.2, color="#2B2F36", va="top", labelpad=3
        )
    save(fig, "Fig7_gradcam")
else:
    print("no gradcam npz; run 09_gradcam.py first")

# ---------------- Fig. 8: learning curves ----------------
L = pd.read_csv(f"{R}/learning_curve.csv")
FR = [0.25, 0.5, 0.75, 1.0]


def fold_aucs(t, f):
    d = f"{R}/{t}/resnet50" + ("" if f == 1 else f"_frac{f:g}")
    out = []
    for k in range(10):
        v = pd.read_csv(f"{d}/pred_val_fold{k}.csv")
        P = v.filter(like="p_").values
        out.append(auc(v.y.values, P) if v.y.nunique() == P.shape[1] else np.nan)
    return np.array(out)


fig, ax = plt.subplots(
    1, 3, figsize=(FULL, 62 * MM), gridspec_kw=dict(wspace=0.38, width_ratios=[1, 1, 0.9], top=0.80)
)
TT = []
TC = {"metastasis": "#C44E52", "coarse": "#E39B2D"}
rs = np.random.RandomState(1)
for i, (t, ttl) in enumerate(
    [("metastasis", "Metastasis detection"), ("coarse", "Four-level triage")]
):
    a = ax[i]
    d = L[L.task == t].sort_values("fraction")
    xs = d.n_train.values
    a.fill_between(xs, d.lo, d.hi, color="#1F3D73", alpha=0.12, lw=0)
    a.plot(xs, d.test_auc, "-o", color="#1F3D73", ms=3.5, lw=1.4, label="Test set (95% CI)")
    for x_, f in zip(xs, FR):
        fa = fold_aucs(t, f)
        fa = fa[~np.isnan(fa)]
        a.scatter(
            x_ + rs.uniform(-0.035, 0.035, len(fa)) * (xs.max() - xs.min()),
            fa,
            s=5,
            color=TC[t],
            alpha=0.55,
            lw=0,
            zorder=3,
        )
    a.plot(xs, d.cv_mean, "--s", color=TC[t], ms=3, lw=1.1, label="CV folds (mean)")
    a.set_xlabel("Training examinations")
    a.set_ylabel("AUC" if i == 0 else "")
    TT.append((a, "ab"[i], ttl))
    a.set_ylim(0.5, 1.02)
    a.set_xticks(xs)
    a.set_xticklabels([f"{int(x_)}" for x_ in xs])
    sec = a.secondary_xaxis("top")
    sec.set_xticks(xs)
    sec.set_xticklabels(["25%", "50%", "75%", "100%"], fontsize=6)
    sec.tick_params(length=2)
    sec.spines["top"].set_visible(False)
    a.legend(frameon=False, loc="lower right", fontsize=6, handlelength=1.6)
c = ax[2]
for t, ttl in [("metastasis", "Metastasis detection"), ("coarse", "Four-level triage")]:
    d = L[L.task == t].sort_values("fraction")
    pct = np.array(FR) * 100
    c.plot(
        pct,
        d.test_auc - d.test_auc.iloc[0],
        "-o",
        color=TC[t],
        ms=3.5,
        lw=1.4,
        label=f"{ttl}, test",
    )
    c.plot(
        pct,
        d.cv_mean - d.cv_mean.iloc[0],
        "--s",
        color=TC[t],
        ms=3,
        lw=1.1,
        alpha=0.8,
        label=f"{ttl}, CV",
    )
c.axhline(0, color="#9AA3AF", lw=0.8, ls=":")
c.set_xticks([25, 50, 75, 100])
c.set_xticklabels(["25%", "50%", "75%", "100%"])
c.set_xlabel("Fraction of training data")
c.set_ylabel("AUC gain over 25% subset")
TT.append((c, "c", "Gain with more data"))
c.set_ylim(-0.02, 0.16)
c.legend(
    [
        Line2D([], [], color=TC["metastasis"], lw=1.4),
        Line2D([], [], color=TC["coarse"], lw=1.4),
        Line2D([], [], color="#6B7280", lw=1.4, marker="o", ms=3),
        Line2D([], [], color="#6B7280", lw=1.1, ls="--", marker="s", ms=3),
    ],
    ["Metastasis", "Triage", "Test set", "CV mean"],
    frameon=False,
    loc="upper left",
    fontsize=6,
    ncol=2,
    handlelength=1.8,
    columnspacing=1.0,
)
for a_, l_, t_ in TT:
    p_ = a_.get_position()
    fig.text(p_.x0 - 0.045, 0.985, l_, fontsize=9, fontweight="bold", va="top", ha="left")
    fig.text(p_.x0, 0.985, t_, fontsize=7.5, fontweight="bold", va="top", ha="left")
save(fig, "Fig8_learning_curve")

# --- Supplementary Fig. S1: clinical plausibility of report-derived regions ---
Rg = reg.set_index("image_id").loc[m.image_id]
Rg.index = m.index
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
SP = ["vertebrae_unspecified", "cervical_spine", "thoracic_spine", "lumbar_spine", "sacrum_coccyx"]
order = AX + JT + [c for c in Rg.columns if c not in AX + JT]
Hm = pd.DataFrame({c: Rg[m.label_coarse == c].mean() * 100 for c in CO}).loc[order]
fig = plt.figure(figsize=(FULL, 118 * MM))


def flet(x, y, s):
    fig.text(x, y, s, fontsize=9, fontweight="bold", va="top", ha="left")


# (a) heat map
a = fig.add_axes([0.165, 0.035, 0.36, 0.86])
im = a.imshow(Hm.values, cmap="Reds", aspect="auto", vmin=0, vmax=100)
a.set_xticks(range(4))
a.set_xticklabels(CO, rotation=30, ha="left", rotation_mode="anchor")
a.xaxis.tick_top()
a.set_yticks(range(len(order)))
a.set_yticklabels([pretty(o) for o in order])
a.tick_params(length=0)
for sp_ in a.spines.values():
    sp_.set_visible(False)
for i in range(Hm.shape[0]):
    for j in range(4):
        a.text(
            j,
            i,
            f"{Hm.values[i, j]:.0f}",
            ha="center",
            va="center",
            fontsize=6,
            color="white" if Hm.values[i, j] > 60 else "black",
        )
a.axhline(len(AX) - 0.5, c="k", lw=0.8)
a.axhline(len(AX) + len(JT) - 0.5, c="k", lw=0.8, ls=":")
cax = fig.add_axes([0.535, 0.30, 0.012, 0.34])
cb = plt.colorbar(im, cax=cax)
cb.set_label("Examinations with reported uptake (%)", fontsize=6.2)
cb.outline.set_linewidth(0.5)
cb.ax.tick_params(labelsize=6)
# (b) number of regions per examination
b = fig.add_axes([0.69, 0.60, 0.30, 0.33])
nreg = Rg.sum(1)
nax = Rg[AX].sum(1)
data_b = [nreg[m.label_coarse == c].values for c in CO]
bp = b.boxplot(
    data_b,
    positions=np.arange(4) - 0.18,
    widths=0.3,
    patch_artist=True,
    showfliers=False,
    medianprops=dict(color="black", lw=1),
)
for p_, c in zip(bp["boxes"], CO):
    p_.set_facecolor(COL[c])
    p_.set_alpha(0.85)
    p_.set_linewidth(0.5)
bp2 = b.boxplot(
    [nax[m.label_coarse == c].values for c in CO],
    positions=np.arange(4) + 0.18,
    widths=0.3,
    patch_artist=True,
    showfliers=False,
    medianprops=dict(color="black", lw=1),
)
for p_, c in zip(bp2["boxes"], CO):
    p_.set_facecolor("white")
    p_.set_edgecolor(COL[c])
    p_.set_hatch("////")
    p_.set_linewidth(0.8)
b.set_xticks(range(4))
b.set_xticklabels(CO, fontsize=6.3)
b.set_ylabel("Regions per examination")
b.legend(
    [
        plt.Rectangle((0, 0), 1, 1, fc="#9AA3AF"),
        plt.Rectangle((0, 0), 1, 1, fc="white", ec="#6B7280", hatch="////"),
    ],
    ["All regions", "Axial regions"],
    frameon=False,
    loc="upper left",
    fontsize=6,
    handlelength=1.2,
)
# (c) spine vs peripheral-joint involvement
c_ = fig.add_axes([0.69, 0.10, 0.30, 0.33])
spine = Rg[SP].sum(1) > 0
joint = Rg[JT].sum(1) > 0
vals = [
    [spine[m.label_coarse == c].mean() * 100 for c in CO],
    [joint[m.label_coarse == c].mean() * 100 for c in CO],
]
for k, (v, nm) in enumerate(zip(vals, ["Spine", "Peripheral joints"])):
    for j, c in enumerate(CO):
        kw = (
            dict(color=COL[c])
            if k == 0
            else dict(color="white", edgecolor=COL[c], hatch="////", linewidth=0.8)
        )
        c_.bar(j + (k - 0.5) * 0.36, v[j], 0.34, **kw)
        c_.text(
            j + (k - 0.5) * 0.36, v[j] + 2, f"{v[j]:.0f}", ha="center", va="bottom", fontsize=5.8
        )
c_.set_xticks(range(4))
c_.set_xticklabels(CO, fontsize=6.3)
c_.set_ylim(0, 112)
c_.set_ylabel("Examinations (%)")
c_.legend(
    [
        plt.Rectangle((0, 0), 1, 1, fc="#9AA3AF"),
        plt.Rectangle((0, 0), 1, 1, fc="white", ec="#6B7280", hatch="////"),
    ],
    ["Spine involved", "Peripheral joint involved"],
    frameon=False,
    loc="upper left",
    fontsize=6,
    ncol=2,
    handlelength=1.2,
    bbox_to_anchor=(0, 1.12),
)
flet(0.005, 0.995, "a")
flet(0.625, 0.995, "b")
flet(0.625, 0.495, "c")
save(fig, "FigS1_region_by_group")
