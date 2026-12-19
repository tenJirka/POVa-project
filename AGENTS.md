# AGENTS.md — POVa

Traffic sign detection & recognition: video in, signs detected + classified out.
Proposal in `POVa-Proposal.pdf`. Pipeline per proposal: YOLO detector + a
ResNet/ViT classifier, evaluated on the DFG benchmark.

## Repository facts
- Branch `master`, remote `origin` = github.com/tenJirka/POVa-project.
- Everything under `datasets/` is git-ignored except `datasets/README.md`,
  `datasets/mapping/` and `datasets/GTSDB/download_gtsdb.py` (see `.gitignore`
  lines 3–9). Dataset bodies are produced locally; `datasets/README.md` is the
  single source of truth for layout, fetch commands and integrity checks.

## Layout
    POVa-Proposal.pdf               project proposal (PDF)
    pova/                           code: common/ (union label space, COCO
                                    converters, excluded-sign inpaint renderer),
                                    online/ (YOLO-only pipeline + excluded-sign
                                    miner), offline/ (YOLO boxes + ViT classes),
                                    eval/ (COCO scoring with class equivalence)
    scripts/                        check_union.py, make_clip.py, smoke.sh
    requirements.txt                pip deps (.venv --system-site-packages;
                                    torch/ROCm stay SYSTEM, see constraints.txt)
    datasets/README.md              full dataset documentation – read it first
    datasets/school-data/           our corpus, YOLO: 54 895 imgs, 116 521 boxes, 365 classes
    datasets/DFG/                   Slovenian benchmark: 16 264 imgs, 200 classes, COCO jsons
    datasets/GTSDB/                 German benchmark: 899 imgs, 43 classes (YOLO)
    datasets/mapping/               Czech↔DFG↔GTSDB crosswalk: CSVs, label_space.json,
                                    build_class_mapping.py, class_review.pdf

## Hard rules (all of these have already bitten someone)
- YOLO labels `class cx cy w h`, ids = line index in `classes.txt` (0-based).
  Empty label file = reviewed, sign-free frame. Missing file ≠ negative.
- school-data splits are fixed (annotator split.json): train/val/test/synval/unassigned
  via `dataset.yaml`; never re-split. Czech ids 337–340 are zero-box aliases — keep
  them so later ids don't shift, never annotate to them.
- DFG: build image lists from the COCO JSONs, never by globbing `JPEGImages/`
  (532 images have no annotation → false negatives). Every JSON number is a
  string; `bbox` is `[x,y,w,h]` px; drop `ignore=True` instances; `classnames.txt`
  is 1-based vs 0-based `category_id`. Train `aug/train.json`, score `default/test.json`.
- Cross-dataset scoring goes through `datasets/mapping/` (tiers `same`+`variant`
  only, via `merge_into` / `label_space.json`). A class with no twin is dropped
  from the score, never mapped to the nearest look-alike.
- Datasets are read-only inputs; derived artifacts live under `datasets/` (ignored).
- school-data has ~76 745 deliberately-unannotated "excluded" signs (the annotator's
  `.excluded.txt` never left their machine). Train on the rendered copy instead:
  pass-1 union model -> `pova.online.mine_excluded` (tracks >=15 frames with zero
  GT overlap) -> `pova.common.inpaint_excluded` -> `datasets/school-data-rendered/`
  -> `union_dataset --school-root` -> pass-2. Never inpaint a region overlapping
  an annotated box.
- DFG `aug/train.json` has 366 degenerate boxes (w/h = -1, upstream bug). The
  converter clamps boxes to the image rect and drops them: train counts are
  40 640 in the JSON but 40 274 usable. `default/test.json` has none -- scoring
  is untouched. Ultralytics otherwise silences WHOLE images (359 went negative).
- Precision is pinned per stage in `pova/common/precision.py`, never inherited
  from a library default: YOLO `--amp fp16` (conv fwd+bwd 32.5 vs 26.5 TF bf16
  on gfx1201), ViT `--amp bf16` (matmul +2-6%, no GradScaler), scoring **fp32**
  (reported mAP must not depend on autocast), mining fp16. Re-measure with
  `scripts/precision_bench.py` after a ROCm/torch/driver upgrade -- RDNA4 bf16
  conv kernels changed once already. Each run writes `precision.json`.

## Commands
    bash scripts/smoke.sh                       # end-to-end smoke, CPU-only, ~5 min
    .venv/bin/python -m pova.common.union_dataset && .venv/bin/python scripts/check_union.py --full
    # training always goes through the union dataset, never a single corpus yaml:
    .venv/bin/python -m pova.online.train --name union11s   # yolo11s, imgsz=1280, batch=-1
    # excluded-sign two-pass flow (see README "Excluded signs" + hard rule above):
    .venv/bin/python -m pova.online.mine_excluded --weights runs/union11s_pass1/weights/best.pt
    .venv/bin/python -m pova.common.inpaint_excluded
    .venv/bin/python -m pova.common.union_dataset --school-root datasets/school-data-rendered
    cd datasets/GTSDB && python3 download_gtsdb.py --verify-only
    cd datasets/mapping && python3 build_class_mapping.py && python3 make_review_pdf.py

## Docs language
Upstream docs are mixed Czech/English (`school-data/**/README.md` is Czech);
`datasets/README.md` and this file are English. Keep each file in its language.
