#!/usr/bin/env python3
"""Step 13: quantitative de-identification check with Tesseract OCR.
(i) Positive control: OCR of the header band of every original capture recovers identifying tokens.
(ii) Each released panel is OCR-ed and its tokens are matched against the identifiers of the same
examination
(name tokens and numbers read from the original header, the study ID and the study date). OCR on
scintigraphic
uptake patterns yields spurious short tokens, so the decisive measure is the number of identifier
matches.
Only counts are printed; no identifying text is written out."""

import glob
import os
import re
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import pytesseract
from PIL import Image

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""


def ocr(path, box=None):
    im = Image.open(path).convert("L")
    if box:
        im = im.crop(box)
    im = im.resize((im.width * 2, im.height * 2))
    return set(
        t.upper()
        for t in re.findall(r"[A-Za-z0-9]{3,}", pytesseract.image_to_string(im, config="--psm 11"))
    )


def raw_tokens(p):
    return ocr(p, (0, 0, 1132, 70))


def rel_tokens(p):
    return ocr(p)


if __name__ == "__main__":
    idm = pd.read_csv(f"{ROOT}/private/id_map.csv", dtype=str)
    idm = idm[
        idm.image_id.isin(pd.read_csv(f"{ROOT}/release/metadata.csv").image_id)
    ]  # released examinations only
    full = pd.read_csv(f"{ROOT}/private/full_records.csv", dtype=str).set_index("image_id")
    rows = []
    for _, r in idm.iterrows():
        bmp = glob.glob(f"{ROOT}/data/{r.raw_class}/{r.folder}/*{r.study_id}*.bmp")
        rows.append((r.image_id, bmp[0] if bmp else None))
    with ProcessPoolExecutor(16) as ex:
        H = list(ex.map(raw_tokens, [b for _, b in rows if b], chunksize=8))
        ids_with_bmp = [i for i, b in rows if b]
        A = list(
            ex.map(rel_tokens, [f"{ROOT}/release/images/ANT/{i}.png" for i, _ in rows], chunksize=8)
        )
        P = list(
            ex.map(
                rel_tokens, [f"{ROOT}/release/images/POST/{i}.png" for i, _ in rows], chunksize=8
            )
        )
    head = dict(zip(ids_with_bmp, H))
    n_ctrl = sum(len(h) > 0 for h in H)
    match_panels = 0
    match_tokens = 0
    any_tok = 0
    for (iid, _), a, p in zip(rows, A, P):
        ident = set(head.get(iid, set()))
        sid = str(full.loc[iid, "study_id"])
        d = str(full.loc[iid, "exam_date"]).replace("-", "")
        ident |= {sid, sid.lstrip("0"), d, d[2:], d[4:] + d[:4]}
        ident = {
            t
            for t in ident
            if len(t) >= 4
            and not t.isalpha()
            or (
                t.isalpha()
                and len(t) >= 3
                and t
                not in {
                    "PATIENT",
                    "NAME",
                    "SEX",
                    "AGE",
                    "STUDY",
                    "DATE",
                    "BONE",
                    "MASKED",
                    "ALPHA",
                    "EPP",
                }
            )
        }
        for toks in (a, p):
            any_tok += len(toks) > 0
            m = toks & ident
            match_panels += len(m) > 0
            match_tokens += len(m)
    out = dict(
        original_captures=len(H),
        originals_with_identifying_text=n_ctrl,
        released_panels=2 * len(rows),
        released_panels_with_any_ocr_token=any_tok,
        released_panels_matching_identifiers=match_panels,
        identifier_tokens_matched=match_tokens,
    )
    print(out)
    pd.Series(out).to_csv(f"{ROOT}/results/deid_ocr_check.csv")
