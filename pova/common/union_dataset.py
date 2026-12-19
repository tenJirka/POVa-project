"""Materialise the UNION training dataset (derived artifact, git-ignored).

    datasets/union/
      classes_union.txt        365 Czech + 33 DFG-only + 19 UNIT ids (line = id)
      dataset.yaml             ultralytics config (train.txt / val.txt / test.txt)
      train.txt val.txt test.txt   absolute image paths
      dfg/images/{train,test}/     symlinks into DFG/JPEGImages/
      dfg/labels/{train,test}/     COCO -> YOLO with UNION class ids
      gtsdb/images/{train,val,test}/  symlinks into GTSDB/images/
      gtsdb/labels/{train,val,test}/  GTSDB ids -> UNION ids
      gt/dfg_test.json             typed, ignore-dropped DFG GT for scoring
      gt/gtsdb_test.json           GTSDB GT in COCO shape for scoring

Splits (fixed by design, see the plan in AGENTS.md context):
  train = school train.txt  + DFG aug/train.json   + GTSDB train (480)
  val   = school val.txt    + GTSDB val (120)
  test  = school test.txt   + DFG default/test.json + GTSDB test (official 299)
DFG has no val split -- its test set is NEVER used for checkpoint selection.
Image lists for DFG come from the JSONs only (README §2 gotcha #1).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

from . import dfg_coco, gtsdb
from .labels import load_split, read_labels, write_labels
from .mapping import build_union_space


def _symlink(target: Path, link: Path) -> None:
    if link.parent not in _DIRS:
        link.parent.mkdir(parents=True, exist_ok=True)
        _DIRS.add(link.parent)
    # resolve() is REQUIRED: os.symlink interprets a relative target against
    # the LINK's directory, not the cwd
    try:
        os.symlink(str(Path(target).resolve()), str(link))
    except FileExistsError:
        pass


_DIRS: set[Path] = set()


def _limit(items: list, n: int) -> list:
    return items[:n] if n else items


def build(datasets_dir: Path, out: Path, *, limit_train=0, limit_val=0,
          limit_test=0, skip_school=False, school_train_stride=1,
          quiet=False) -> dict:
    us = build_union_space(datasets_dir)
    school_root = datasets_dir / "school-data/dataset_by_source"
    dfg_root = datasets_dir / "DFG"
    gtsdb_root = datasets_dir / "GTSDB"
    out.mkdir(parents=True, exist_ok=True)

    # ---- classes ----
    (out / "classes_union.txt").write_text("\n".join(us.names) + "\n", encoding="utf-8")

    stats: dict[str, object] = {"n_union_classes": us.n}

    # ---- DFG -> YOLO with union ids (train from aug/, test from default/) ----
    dfg_jobs = [("train", dfg_root / "annotations/aug/train.json"),
                ("test", dfg_root / "annotations/default/test.json")]
    for split, json_path in dfg_jobs:
        coco = dfg_coco.load_coco(json_path)
        img_dir, lbl_dir = out / "dfg/images" / split, out / "dfg/labels" / split
        n_boxes = 0
        ids = sorted(coco.images)
        for iid in _limit(ids, {"train": limit_train, "test": limit_test}.get(split, 0)):
            img = coco.images[iid]
            src = dfg_root / "JPEGImages" / img["file_name"]
            _symlink(src, img_dir / img["file_name"])
            rows = dfg_coco.coco_to_yolo_rows(coco, iid, us)
            write_labels(lbl_dir / (Path(img["file_name"]).stem + ".txt"), rows)
            n_boxes += len(rows)
        stats[f"dfg_{split}"] = {"images": len(_limit(ids, {"train": limit_train, "test": limit_test}.get(split, 0)) or ids),
                                 "boxes": n_boxes}

    # ---- GTSDB -> union ids (train+val train, test kept) ----
    for split in ("train", "val", "test"):
        img_dir, lbl_dir = out / "gtsdb/images" / split, out / "gtsdb/labels" / split
        recs = [r for r in gtsdb.load_manifest(gtsdb_root / "gtsdb.ndjson")[1]
                if r["split"] == split]
        lim = {"train": limit_train, "val": limit_val, "test": limit_test}[split]
        recs = _limit(recs, lim)
        n_boxes = n_dropped = 0
        for rec in recs:
            stem = Path(rec["file"]).stem
            _symlink(gtsdb_root / "images" / split / rec["file"], img_dir / rec["file"])
            rows = []
            for cls, cx, cy, w, h in read_labels(
                    gtsdb_root / "labels" / split / f"{stem}.txt"):
                if cls in us.gtsdb_to_union:
                    rows.append((us.gtsdb_to_union[cls], cx, cy, w, h))
                else:
                    n_dropped += 1  # 'bend' (partial): no Czech twin
            write_labels(lbl_dir / f"{stem}.txt", rows)
            n_boxes += len(rows)
        stats[f"gtsdb_{split}"] = {"images": len(recs), "boxes": n_boxes,
                                   "dropped_unmappable": n_dropped}

    # ---- splits (absolute paths) ----
    def school_list(name: str) -> list[Path]:
        if skip_school:
            return []
        lim = {"train": limit_train, "val": limit_val, "test": limit_test}[name]
        paths = _limit(load_split(school_root / f"{name}.txt"), lim)
        if name == "train" and school_train_stride > 1:
            # every Nth photo of the TRAIN split only (the annotator order is
            # source-grouped, so this stays deterministic and keeps the mix of
            # positive and reviewed-negative frames). val/test are NEVER
            # thinned -- they define the scored school numbers.
            paths = paths[::school_train_stride]
            stats["school_train_stride"] = school_train_stride
        missing = [p for p in paths if not p.is_file()]
        assert not missing, f"school {name}.txt has missing files, e.g. {missing[:3]}"
        return paths

    def tree_list(sub: Path) -> list[Path]:
        # NOTE: absolute() but NOT resolve() -- the entries stay symlink paths
        # under union/*/images/, so ultralytics' /images/ -> /labels/ rule works
        # (symlinks themselves are followed by imread).
        return sorted(p.absolute() for p in sub.glob("*") if p.suffix == ".jpg")

    train = school_list("train") + tree_list(out / "dfg/images/train") \
        + tree_list(out / "gtsdb/images/train")
    val = school_list("val") + tree_list(out / "gtsdb/images/val")
    test = school_list("test") + tree_list(out / "dfg/images/test") \
        + tree_list(out / "gtsdb/images/test")
    for name, lst in (("train", train), ("val", val), ("test", test)):
        (out / f"{name}.txt").write_text("\n".join(map(str, lst)) + "\n", encoding="utf-8")
    stats["splits"] = {"train": len(train), "val": len(val), "test": len(test)}

    # ---- dataset.yaml ----
    cfg = {
        "path": str(out.resolve()),
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "nc": us.n,
        "names": {i: n for i, n in enumerate(us.names)},
    }
    with open(out / "dataset.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    # ---- scoring ground truth (typed, ignore-dropped) ----
    if not quiet:
        stats["gt_dfg_test"] = dfg_coco.normalize_gt_json(
            dfg_root / "annotations/default/test.json", out / "gt/dfg_test.json")
        stats["gt_gtsdb_test"] = gtsdb.gt_coco_json(
            gtsdb_root, "test", out / "gt/gtsdb_test.json")
    return stats


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--datasets", default="datasets")
    p.add_argument("--out", default="datasets/union")
    p.add_argument("--limit-train", type=int, default=0,
                   help="cap images PER SOURCE in train (smoke builds)")
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--limit-test", type=int, default=0)
    p.add_argument("--skip-school", action="store_true",
                   help="omit school-data (tiny smoke builds)")
    p.add_argument("--school-train-stride", type=int, default=1,
                   help="keep every Nth school TRAIN image only (val/test "
                        "untouched); 2 halves the Czech training load")
    p.add_argument("--no-gt", action="store_true", help="skip GT jsons (smoke)")
    args = p.parse_args(argv)
    stats = build(Path(args.datasets), Path(args.out),
                  limit_train=args.limit_train, limit_val=args.limit_val,
                  limit_test=args.limit_test, skip_school=args.skip_school,
                  school_train_stride=args.school_train_stride,
                  quiet=args.no_gt)
    import json
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
