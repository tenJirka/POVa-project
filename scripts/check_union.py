#!/usr/bin/env python
"""Integrity checks for the built union dataset (run after union_dataset).

Counts must match datasets/README.md exactly; any drift means the conversion
broke somewhere. Full-build expectations (IGNORE instances excluded --
default/test.json itself carries 955 of them: 4 393 - 955 = 3 438 scored,
matching mapping/summary.txt):
  DFG train 40 640 boxes (aug/train.json has no ignore instances),
  DFG test   3 438, GTSDB train 658 / val 189 (5 'bend' dropped) / test 359.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pova.common import dfg_coco
from pova.common.labels import count_boxes, load_classes
from pova.common.mapping import build_union_space

EXPECT_CLASSES = 365 + 33 + 19  # Czech + DFG-only + composite units


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--union", default="datasets/union")
    ap.add_argument("--full", action="store_true", help="check full-build counts")
    args = ap.parse_args()
    union = Path(args.union)
    us = build_union_space(union.parent)
    fails: list[str] = []

    def check(name: str, got, want):
        ok = got == want
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {got}" + ("" if ok else f" (want {want})"))
        if not ok:
            fails.append(name)

    classes = load_classes(union / "classes_union.txt")
    check("union classes", len(classes), EXPECT_CLASSES)
    check("names match mapping module", classes, us.names)
    check("dfg_to_union covers", len(us.dfg_to_union), 200)
    check("gtsdb_to_union covers", len(us.gtsdb_to_union), 42)

    # DFG: count the label tree that was built; in --full mode it must match
    # the JSONs exactly. Also spot-check random images box-for-box.
    import random
    random.seed(0)
    for split, jpath in (("train", union.parent / "DFG/annotations/aug/train.json"),
                         ("test", union.parent / "DFG/annotations/default/test.json")):
        built = sorted((union / f"dfg/labels/{split}").glob("*.txt"))
        got = sum(count_boxes(l) for l in built)
        coco = dfg_coco.load_coco(jpath)
        if args.full:
            want = sum(1 for a in coco.anns if not dfg_coco.is_ignore(a))
            check(f"DFG {split} label boxes", got, want)
            check(f"DFG {split} label files", len(built), len(coco.images))
        per_img: dict[str, int] = {}
        for iid, anns in dfg_coco.grouped_anns(coco).items():
            stem = Path(coco.images[iid]["file_name"]).stem
            per_img[stem] = sum(1 for a in anns if not dfg_coco.is_ignore(a))
        sample = random.sample([l for l in built if l.stem in per_img],
                               min(10, len(built)))
        bad = [l.stem for l in sample if count_boxes(l) != per_img[l.stem]]
        check(f"DFG {split} spot-check box counts (10 imgs)", bad, [])

    # GTSDB: 1211 boxes minus the 5 unmappable 'bend' boxes in val
    got = {"train": 0, "val": 0, "test": 0}
    for split in got:
        for lbl in (union / "gtsdb/labels" / split).glob("*.txt"):
            n = count_boxes(lbl)
            assert n >= 0
            got[split] += n
    if args.full:
        check("GTSDB train boxes", got["train"], 658)
        check("GTSDB val boxes", got["val"], 194 - 5)
        check("GTSDB test boxes", got["test"], 359)
        check("DFG train boxes",
              sum(1 for a in dfg_coco.load_coco(
                  union.parent / "DFG/annotations/aug/train.json").anns
                  if not dfg_coco.is_ignore(a)), 40640)

    # every image in the split lists exists and has a label file
    n_img = 0
    for split in ("train", "val", "test"):
        for line in open(union / f"{split}.txt", encoding="utf-8"):
            p = Path(line.strip())
            if not p.is_file():
                fails.append(f"missing image {p}")
            lp = Path(str(p).replace("/images/", "/labels/")).with_suffix(".txt")
            if not lp.is_file():
                fails.append(f"missing label {lp}")
            n_img += 1
    print(f"splits total images: {n_img}")
    if fails:
        print("FAILURES:", *fails[:10], sep="\n  ")
        return 1
    print("union dataset OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
