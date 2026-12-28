#!/usr/bin/env python3
"""Step 3: rule-based extraction of skeletal regions with abnormal uptake from the Chinese findings
text."""

import os
import re

import pandas as pd

ROOT = os.environ.get("BONESCINTDB_ROOT", "..") + ""
df = pd.read_csv(f"{ROOT}/release/metadata_cn.csv")
REG = {  # region: Chinese keywords
    "skull": ["颅骨", "额骨", "顶骨", "枕骨", "颞骨", "颅"],
    "maxilla_mandible": ["上颌骨", "下颌骨", "颌骨"],
    "cervical_spine": ["颈椎"],
    "vertebrae_unspecified": ["椎体", "脊柱"],
    "thoracic_spine": ["胸椎"],
    "lumbar_spine": ["腰椎"],
    "sacrum_coccyx": ["骶骨", "尾骨", "骶椎"],
    "ribs": ["肋"],
    "sternum": ["胸骨"],
    "clavicle": ["锁骨"],
    "scapula": ["肩胛"],
    "pelvis": ["髂骨", "坐骨", "耻骨", "骨盆", "髋臼", "骶髂"],
    "humerus": ["肱骨"],
    "forearm_hand": ["尺骨", "桡骨", "腕", "手骨", "掌骨", "指骨"],
    "femur": ["股骨"],
    "tibia_fibula": ["胫骨", "腓骨"],
    "ankle_foot": ["踝", "足骨", "跟骨", "跖骨"],
    "shoulder_joint": ["肩关节"],
    "elbow_joint": ["肘关节"],
    "hip_joint": ["髋关节"],
    "knee_joint": ["膝关节"],
}
POS = re.compile(r"浓聚|活跃|增高|异常")


def regions(text):
    hits = set()
    for s in re.split(r"[。；\n]", str(text)):
        if not POS.search(s) or "余全身骨" in s:
            continue
        for r, kws in REG.items():
            if any(k in s for k in kws):
                hits.add(r)
    return hits


H = df.findings.map(regions)
out = pd.DataFrame({r: H.map(lambda h: int(r in h)) for r in REG})
out.insert(0, "image_id", df.image_id)
out.to_csv(f"{ROOT}/release/lesion_regions.csv", index=False)
print("exams with >=1 region:", (out.iloc[:, 1:].sum(1) > 0).sum(), "/", len(out))
print(out.iloc[:, 1:].sum().sort_values(ascending=False).to_string())
