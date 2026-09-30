"""
make_split.py

Writes the split files the U-Net pipeline needs, using exactly the same
subject assignment as the 3D stages:

    splits/holdout.json   170 train / 15 val / 15 test  (same test subjects as always)
    splits/cv{k}.json     fold k of the 185 non-test subjects as val, rest train
    splits/all.json       all 200 as train (val = holdout val, monitoring only)

    python make_split.py
"""

import os
import json
from common import load_split, cv_folds, list_subjects_with_landmarks

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits")
os.makedirs(out, exist_ok=True)
split = load_split(None)

def dump(name, train, val, test):
    json.dump({"train": train, "val": val, "test": test, "seed": split["seed"]},
              open(os.path.join(out, name), "w"), indent=2)
    print(f"{name:14s} train={len(train)} val={len(val)} test={len(test)}")

dump("holdout.json", split["train"], split["val"], split["test"])
for k, f in enumerate(cv_folds(split, 5)):
    dump(f"cv{k}.json", f["train"], f["val"], split["test"])
dump("all.json", list_subjects_with_landmarks(), split["val"], [])
