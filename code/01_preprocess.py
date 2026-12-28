#!/usr/bin/env python3
"""Step 1: de-identification, image extraction and report parsing.

Input : RAW/<class>/<patient>/{*.bmp, *.dcm, *.doc|*.docx}
Output: OUT/images/{ANT,POST}/<image_id>.png  (grayscale, PHI-free panels)
        OUT/metadata_raw.csv               (structured, de-identified fields, Chinese report text)
        PRIV/id_map.csv                    (private link table; never released)
"""

import glob
import hashlib
import os
import random
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
from PIL import Image

RAW = os.environ.get("BONESCINTDB_ROOT", "..") + "/data"
OUT = os.environ.get("BONESCINTDB_ROOT", "..") + "/release"
PRIV = os.environ.get("BONESCINTDB_ROOT", "..") + "/private"
for d in [f"{OUT}/images/ANT", f"{OUT}/images/POST", PRIV, f"{PRIV}/docx"]:
    os.makedirs(d, exist_ok=True)

SID = re.compile(r"\((\d{11})\)")


def load_rgb(bmp, dcm):
    if bmp and os.path.exists(bmp):
        return np.asarray(Image.open(bmp).convert("RGB"))
    import pydicom

    return pydicom.dcmread(dcm).pixel_array


def layout(a):
    """Return (layout_name, y0, y1): image rows between the header bar and the footer labels."""
    col = a[:, 10].astype(int)
    lav = (np.abs(col[:, 0] - 190) < 25) & (col[:, 2] > 200) & (col[:, 1] < 215)
    ys = np.where(lav)[0]
    if len(ys) and ys.min() > 30:  # layout A: patient line + bar at ~37-57, footer at ~828
        return "A", ys.max() + 3, 826
    return "B", ys.max() + 3, 845  # layout B: bar at ~1-21, footer at ~848


def panels(a):
    name, y0, y1 = layout(a)
    a = a.astype(int)
    out = {}
    for view, (x0, x1) in {"ANT": (0, 283), "POST": (283, 566)}.items():
        p = a[y0:y1, x0:x1]
        colored = (np.abs(p[..., 0] - p[..., 1]) > 8) | (np.abs(p[..., 1] - p[..., 2]) > 8)
        g = p.mean(-1)
        g[colored] = 255  # remove red ROI frame / colour overlays
        g[:, :2] = 255
        g[:, -2:] = 255  # remove panel separator lines
        out[view] = Image.fromarray(g.astype(np.uint8))
    return name, out


def doc_to_docx(path):
    if path.endswith(".docx"):
        return path
    h = hashlib.md5(path.encode()).hexdigest()
    dst = f"{PRIV}/docx/{h}.docx"
    if not os.path.exists(dst):
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(
                ["soffice", "--headless", "--convert-to", "docx", "--outdir", td, path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120,
            )
            f = glob.glob(f"{td}/*.docx")
            if f:
                shutil.move(f[0], dst)
    return dst if os.path.exists(dst) else None


LABELS = {
    "姓名": "name",
    "性别": "sex",
    "年龄": "age",
    "检查号": "study_id",
    "科室": "department",
    "住院号": "inpatient_no",
    "病床": "bed",
    "检查日期": "exam_date",
    "检查部位": "body_part",
    "显像剂": "tracer",
    "剂量": "dose",
    "采集方式": "acquisition",
    "临床诊断": "clinical_diagnosis",
    "仪器": "device",
    "给药途径": "route",
    "报告日期": "report_date",
}


def norm(s):
    return re.sub(r"[\s　:：]", "", s)


def parse_report(path):
    import docx

    d = docx.Document(path)
    rows = []
    for t in d.tables:
        for r in t.rows:
            cells, prev = [], None
            for c in r.cells:
                tx = c.text.strip()
                if tx != prev:
                    cells.append(tx)
                prev = tx
            rows.append(cells)
    rows += [[p.text.strip()] for p in d.paragraphs if p.text.strip()]
    rec, mode = {}, None
    for cells in rows:
        if len(cells) == 1 and norm(cells[0]) in ("影像所见", "诊断意见"):
            mode = "findings" if "所见" in cells[0] else "impression"
            continue
        if mode and len(cells) == 1 and cells[0]:
            rec[mode] = (rec.get(mode, "") + "\n" + cells[0]).strip()
            continue
        mode = None if any(norm(c) in LABELS for c in cells) else mode
        for i, c in enumerate(cells):
            k = LABELS.get(norm(c))
            if k and i + 1 < len(cells) and norm(cells[i + 1]) not in LABELS:
                rec.setdefault(k, cells[i + 1])
    return rec


rows, priv = [], []
for cls in sorted(os.listdir(RAW)):
    for pdir in sorted(glob.glob(f"{RAW}/{cls}/*/")):
        files = os.listdir(pdir)
        dcms = sorted(f for f in files if f.lower().endswith(".dcm"))
        docs = sorted(f for f in files if f.lower().endswith((".doc", ".docx")))
        for dcm in dcms:
            m = SID.search(dcm)
            sid = m.group(1) if m else None
            bmp = next((f for f in files if f.lower().endswith(".bmp") and sid and sid in f), None)
            a = load_rgb(os.path.join(pdir, bmp) if bmp else None, os.path.join(pdir, dcm))
            lay, pn = panels(a)
            doc = next(
                (f for f in docs if sid and sid in f),
                (
                    docs[0]
                    if len(docs) == 1
                    else (docs[dcms.index(dcm)] if len(docs) == len(dcms) else None)
                ),
            )
            rep = {}
            if doc:
                dx = doc_to_docx(os.path.join(pdir, doc))
                if dx:
                    try:
                        rep = parse_report(dx)
                    except Exception as e:
                        rep = {"parse_error": str(e)[:80]}
            rows.append(
                dict(
                    raw_class=cls,
                    folder=os.path.basename(pdir.rstrip("/")),
                    study_id=sid or rep.get("study_id"),
                    layout=lay,
                    has_bmp=bmp is not None,
                    has_report=bool(rep),
                    panels=pn,
                    **{k: v for k, v in rep.items() if k != "study_id"},
                )
            )

df = pd.DataFrame(rows)
# patient grouping key: name (from report, else folder name without suffix) + sex
df["pname"] = df.get("name", pd.Series(index=df.index, dtype=object)).fillna(
    df.folder.str.replace(r"[-(（].*", "", regex=True)
)
df["pkey"] = df.pname.astype(str) + "|" + df.get("sex", "").fillna("").astype(str)
random.seed(2026)
pkeys = sorted(df.pkey.unique())
random.shuffle(pkeys)
pmap = {k: f"P{i+1:04d}" for i, k in enumerate(pkeys)}
df["patient_id"] = df.pkey.map(pmap)
order = list(df.index)
random.shuffle(order)
df.loc[order, "image_id"] = [f"BS{i+1:04d}" for i in range(len(order))]
for _, r in df.iterrows():
    for v, im in r.panels.items():
        im.save(f"{OUT}/images/{v}/{r.image_id}.png", optimize=True)
df.drop(columns=["panels"]).to_csv(
    f"{PRIV}/full_records.csv", index=False
)  # private, contains identifiers
df[
    ["image_id", "patient_id", "raw_class", "folder", "study_id", "pname"]
    + [c for c in ["inpatient_no"] if c in df]
].to_csv(f"{PRIV}/id_map.csv", index=False)
print(df.groupby(["raw_class"]).size().to_string())
print(
    "records",
    len(df),
    "patients",
    df.patient_id.nunique(),
    "layout",
    df.layout.value_counts().to_dict(),
    "no_bmp",
    (~df.has_bmp).sum(),
    "no_report",
    (~df.has_report).sum(),
)
print("columns", list(df.columns))
print("missing per field:\n", df.drop(columns=["panels"]).isna().sum().to_string())
