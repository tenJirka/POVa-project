# Datasets

Traffic-sign detection + recognition data for POVa (see `../POVa-Proposal.pdf`).
This directory is **git-ignored** (`.gitignore` line 3 is `datasets/*`); only this
README, the fetch script below and the small text/CSV files in `mapping/` are
tracked via the `!` exceptions. Everything else has to be produced or downloaded
locally — instructions below.

| Directory | What it is | Images | Boxes | Classes | Size | Status |
|---|---|---:|---:|---:|---:|---|
| `school-data/dataset_by_source/` | our own annotated corpus (dashcam + legacy hand-made) | 54 895 | 116 521 | 365 | 22 GB | complete |
| `DFG/` | ViCOS DFG Traffic Sign Dataset (Slovenia) | 16 264 | 44 091 in train+test | 200 | 15 GB (7.0 GB archive + 7.1 GB images + 383 MB crops) | complete |
| `GTSDB/` | German Traffic Sign Detection Benchmark, Ultralytics export | 899 | 1 211 | 43 | 231 MB | complete |
| `mapping/` | the crosswalk between the three taxonomies + its visual audit sheet | — | — | 177 union labels | 6.6 MB | complete |
| — | BTSD / BelgiumTS frames (`btsd.ethz.ch`) | | | | 248 MB – 22 GB | **not downloaded** |
| — | onboard video, South Moravia (S. Nosko) | | | | ? | **not delivered** |

Three different taxonomies are in play (365 Czech / 43 German / 200 Slovenian
names). They are **not** interchangeable — `mapping/` (§4) is the crosswalk that
makes a cross-dataset score mean anything.

---

## 1. `school-data/` — our own corpus

```
school-data/
  dataset_by_source/            YOLO dataset, exported 2026-11-12 from sdz-annotator
    <source>/images/<name>.jpg  original frame, nothing painted over or inserted
    <source>/labels/<name>.txt  its annotation (YOLO, one line per sign)
    classes.txt                 class names, line index == class id (0-based)
    dataset.yaml                ultralytics config (nc: 365 + the split lists below)
    train.txt val.txt test.txt  splits, paths relative to dataset_by_source/
    synval.txt unassigned.txt   see Splits below
    export_info.json            export stats + original annotator name of every image
    README.md                   full upstream documentation (Czech) – read it
  prehled_trid.pdf              34-page overview of the 362 classes / 934 shape
                                templates used for synthetic data (VL 6.1 vectors)
```

Sources inside `dataset_by_source/` (408 427 recording frames exist upstream, only
the ones a human reviewed in the annotator are exported):

| Source folder | Frames | Boxes | Origin |
|---|---:|---:|---|
| `2025-03-19-07-54-57/` | 16 558 | 24 259 | 3840×2160 dashcam, Brno corridor, 48.9 km |
| `2025-03-19-12-03-05/` | 8 835 | 14 484 | 3840×2160 dashcam, Prague, 20.5 km |
| `2026-04-10-12-52-58/` | 152 | 277 | 3840×2160 dashcam, Brno, 1.2 km |
| `2026-04-10-13-21-19/` | 300 | 437 | 3840×2160 dashcam, Brno, 8.2 km |
| `dataset_with_labels/` | 29 006 | 76 928 | legacy hand-annotated set, UUID names, mixed sizes |
| `upload/` | 44 | 136 | single photos uploaded by hand in the annotator |

**Label format** – `class x_center y_center width height`, normalised 0–1 (standard
YOLO). An **empty file** means the frame was reviewed and contains no sign
(3 889 such negatives); never treat a missing file as a negative.

**Splits** are fixed by the annotator's `config/split.json`, so they are stable
across re-exports: train 42 107 / val 2 579 / test 2 599 / `synval.txt` 4 062
(reserved for the synthetic-sign validation) / `unassigned.txt` 3 548 (new frames
not in the split yet — assign or ignore).

**Classes** – 365 ids, 343 carry at least one box, 22 are empty. Family sizes:
IS 68, IP 45, A 44, B 40, C 34, E 33, Z 33, IJ 27, IZ 20, BACK 9 (sign backs),
P 8, plus MOST / RADIO / ZRCADLO / TURISTICKA. Ids 337–340 (`…__alias337` … ) are
duplicated names from the annotator codelist: they hold **zero** boxes, keep them
so later ids do not shift, and never annotate to them. Most frequent classes:
`Z11b` 7 992, `E13` 6 769, `P2` 4 538, `P4` 4 195, `Z11a` 4 044.

**Training** (note `imgsz`, the dashcam frames are 3840×2160):

```bash
yolo detect train data=datasets/school-data/dataset_by_source/dataset.yaml model=yolov8m.pt imgsz=1280
```

The corpus also contains *excluded* signs: real signs deliberately left
unannotated, because the annotator judged them not recognisable to a human. That
is an annotation policy, not a gap: the model is supposed to behave the same way
and not detect them, so those visible-but-unlabelled signs are **correct
negatives** and we train on the corpus exactly as delivered. The corpus README's
advice to first render a copy with them inpainted out (`--synthetic none`)
belongs to the corpus's synthetic-sign-injection workflow and is deliberately
**not** reproduced here — see repo README, "Unannotated signs are negatives, not
label noise".

### Missing from `school-data/` — only on the annotator machine

The export came from `/mnt/HDD/sdz-annotator` (not mounted on this workstation, and
`/mnt/disk` is empty). Not present here:

| Missing | What it holds |
|---|---|
| `dataset_by_source_synthetic/<src>/<img>.excluded.txt` | 76 745 deliberately excluded detections (YOLO) |
| `dataset_by_source_synthetic/<src>/<img>.synthetic.json` | 47 287 `{cls, box, patch, val}` placements for synthetic signs |
| `dataset_by_source_synthetic/_patches/` | transparent PNGs of the synthetic signs |
| `config/data.yaml`, `config/split.json` | annotator class list + fixed split |
| `tools/render_synthetic.py` (+ `compose.py`), `tools/export_by_source.py` | render / export generators |

Nothing here needs recovering. Because an excluded sign is a *negative*, the
missing `.excluded.txt` costs us nothing: training already sees the right target
(no detection there), and at scoring time a prediction inside such a region is a
correct false positive that *should* be penalised. The synthetic-sign injection
step (`.synthetic.json` + `_patches/`) is not reproducible and is simply skipped
— synthetic signs were never part of our corpus.

---

## 2. `DFG/` — DFG Traffic Sign Dataset (ViCOS, Slovenia)

CC BY-NC-SA 4.0. Cite: Tabernik & Skočaj, *Deep Learning for Large-Scale
Traffic-Sign Detection and Recognition*, IEEE T-ITS 2019,
doi:10.1109/TITS.2019.2913588. Docs: <https://www.vicos.si/resources/dfg/>.

```
DFG/
  JPEGImages.tar.bz2          7 491 490 842 B – archive, keep as restore path
  JPEGImages/                 unpacked: 0000001.jpg … 016264.jpg (16 264 files)
  DFG-tsd-annot-json.zip                     default annotations
  DFG-tsd-aug-annot-json.zip                 annotations incl. augmented images
  DFG-tsd-aug-annot-json-with-difficult-samples.zip   + small "ignore" instances
  DFG-tsd-category-info.tar.bz2              363 031 684 B
  category-info/                             unpacked: 200 dirs, 17 659 PNG crops
    classnames.txt                           "Traffic sign class N - <name>"
  annotations/{default,aug,aug-difficult}/   unpacked COCO jsons + RELEASE notes
```

### How to obtain

```bash
cd datasets/DFG
curl -L -C - https://go.vicos.si/dfgannot       -o DFG-tsd-annot-json.zip
curl -L -C - https://go.vicos.si/dfgaugannot    -o DFG-tsd-aug-annot-json.zip
curl -L -C - https://go.vicos.si/dfgaugannotdiff \
     -o DFG-tsd-aug-annot-json-with-difficult-samples.zip
curl -L -C - https://go.vicos.si/dfgimages      -o JPEGImages.tar.bz2      # 7.5 GB
curl -L -C - https://go.vicos.si/dfgcat         -o DFG-tsd-category-info.tar.bz2
tar xjf JPEGImages.tar.bz2                       # -> JPEGImages/  (16 264 jpg)
mkdir -p category-info
tar xjf DFG-tsd-category-info.tar.bz2 -C category-info
```

The `go.vicos.si` links redirect (301) to `data.vicos.si/skokec/villard/…`; the
redirect is followed by `curl -L`, and `-C -` resumes an interrupted pull.

### sha256 of what is on disk

```
2115fcd12d3db1d105a300677e6e17a194455d3d503e680265030685d562bd15  DFG-tsd-annot-json.zip
1ea9310593ce1e33a39ec51c938d688ee20020da5ea451647e9aa45b0f4b534e  DFG-tsd-aug-annot-json.zip
d558fd6161e23a9c2b77c506faa845c56e012aed46e4ff2672648c5a46906672  DFG-tsd-aug-annot-json-with-difficult-samples.zip
6ca486b7a8c8303e1b78b48f6e2b78668b0ce2beddbb9b2f936521d3cb6262cc  JPEGImages.tar.bz2
5db795939134abbdf9ea4ea4234b1c2ce43c7f9382601f70a046c3c43982ac39  DFG-tsd-category-info.tar.bz2
```

### What is inside

* **Images** – ids `0000001`–`016264`, contiguous, no gaps.
  * `0000001`–`007489` original Slovenian photos: 1920×1080 (6 794), 720×576 (162), 864×691 (1)
  * `007490`–`016264` 8 775 **augmented** frames (signs pasted into BelgiumTS
    frames, distorted in shape/brightness), all 1628×1236
* **Annotations** – COCO-flavoured JSON:

  | File | Images | Annotations |
  |---|---:|---:|
  | `default/train.json` | 5 254 | 9 815 |
  | `default/test.json` | 1 703 | 4 393 |
  | `aug/train.json` | 14 029 | 40 640 |
  | `aug-difficult/train-difficult.json` | 14 029 | 44 091 (+3 451 `ignore`) |

  Augmented train keeps ≥200 instances for every one of the 200 categories
  (min 198, median 200). Categories follow the Slovenian numbering:
  I 37, II 44, III 74, IV 26, VI 6, VII 9, X 4.
* **category-info/** – per-category PNG crops (instance images, 17 659 of them),
  useful for building a classification-only set or a gallery.

### Gotchas (all of these have already bitten someone)

1. **532 images have no annotation anywhere.** They are inside `JPEGImages/`
   (all in the original id range) but referenced by none of the three JSONs —
   signs that were not planar, categories below 20 samples, boxes below 15 px.
   Build train/val/test **from the JSONs**, never by globbing the folder, or those
   signs become false negatives.
2. **Every numeric value in the JSONs is a string**, e.g.
   `"bbox": "[299, 528, 46, 126]"`, `"area": "5796"`, `"ignore": "False"`.
   Parse with `json.loads(value)` / compare `str(ann["ignore"]) == "True"`;
   `bbox` is `[x, y, w, h]` in pixels, not YOLO.
3. **Difficult samples**: in `aug-difficult` the extra 3 451 annotations carry
   `ignore=True` (median max side 29 px). They must be neither trained on nor
   scored — the official protocol ignores them.
4. **`category-info/classnames.txt` is 1-based**, COCO `category_id` is 0-based:
   `class 1 - I-1` == `category_id 0`. Verified consistent for all 200 classes.
5. **`default` vs `aug`** – `test.json` is byte-identical in both archives
   (sha256 `29ec282c…f393`) and the 200 category definitions are the same object;
   only the training side differs (5 254 vs 14 029 images). `aug` is what the
   published results use, so use `aug` or `aug-difficult` for training and
   `default/test.json` for scoring.

---

## 3. `GTSDB/` — German Traffic Sign Detection Benchmark

Houben et al., *Detection of Traffic Signs in Real-World Images: The German Traffic
Sign Detection Benchmark*, IJCNN 2013. Source page:
<https://platform.ultralytics.com/ultralytics/datasets/gtsdb>.

```
GTSDB/
  gtsdb.ndjson        manifest = source of truth (1 dataset record + 899 image records)
  download_gtsdb.py   fetches the images and writes the tree below
  classes.txt         43 names, line index == class id
  dataset.yaml        ultralytics config: images/{train,val,test}
  images/<split>/     480 train / 120 val / 299 test, all 1360×800
  labels/<split>/     YOLO boxes from the manifest (159 files are empty on purpose)
  checksums.sha256    one line per image file
```

The manifest carries the class names, splits, image sizes, **the annotations
already normalised to YOLO**, and a signed CDN URL per image — but no pixels.
The pixel data is therefore produced here:

```bash
cd datasets/GTSDB
python3 download_gtsdb.py --workers 8     # resumable, stdlib only
python3 download_gtsdb.py --verify-only    # 899/899 images, 1211 boxes, 0 problems
```

`gtsdb.ndjson` says `bytes: 236975912`; on disk it is 228 MB of images + 2.9 MB of
labels, 899 images and 1 211 boxes, matching the manifest.

> **The signed CDN URLs in `gtsdb.ndjson` expire on 2026-12-26 09:00 UTC**
> (`?Expires=1798275600`). If the download has to be repeated after that, export a
> fresh manifest from the Ultralytics platform first, then re-run the script.

Details worth knowing:

* 740 images carry boxes, **159 are deliberately sign-free** (65 test / 93 train /
  1 val) and are written as empty label files — good negatives for the detector.
* 43 classes in the fine-grained GTSRB taxonomy (`speed limit 50`,
  `no overtaking (trucks)`, …); they cut across our Czech codelist, so a detector
  trained on GTSDB cannot be scored against `dataset.yaml` without a mapping —
  that crosswalk is §4.
* The Ultralytics split (480/120/299) is *not* the official 700/299 split — the
  official training set was split into train+val, the official test set is kept.

---

## 4. `mapping/` — the class mapping (Czech ↔ DFG ↔ GTSDB)

Tracked in git (small text files + one PDF). It answers the question "which DFG /
GTSDB class is the *same sign* as this Czech class", because the proposal's target
metric (max recall / mAP 50 on DFG) is only meaningful after that merge.

```
mapping/
  build_class_mapping.py   the crosswalk itself (curated MAP: 200 DFG rows,
                           GTSDB_MAP: 43 rows) + the generator of everything below
  class_mapping.csv        one row per DFG class: id;class;family;name;tier;
                           merge_into;nearest_cz;train;test;note   (";" separated)
  cz_mapping.csv           one row per Czech class (365), with the DFG/GTSDB
                           classes that fold into it
  gtsdb_mapping.csv        one row per GTSDB class (43)
  label_space.json         the union label space to score in: "merged" keyed by
                           Czech class, "other_only" for dataset-only classes
  summary.txt              the coverage numbers, regenerated with the CSVs
  dfg_sign_names.json      Slovenian names, taken from the regulation text
  cz_sign_names.json       Czech captions, from school-data/prehled_trid.pdf
  make_review_pdf.py       builds the audit sheet below
  class_review.pdf         177 rows × 3 columns (Czech · DFG · GTSDB), one crop
                           per dataset, tier printed on every caption
```

**Tier** — how safe the merge is, and it is per class pair, never global:

| tier | meaning |
|---|---|
| `same` | the same sign in both countries (same Vienna-Convention design) |
| `variant` | same meaning, different national design (colour, layout, wording) |
| `partial` | the class extents differ, one side is broader — **not** merged, `nearest_cz` records the closest Czech class |
| `none` | no counterpart; the class stays dataset-only (`dfg_only` / `gtsdb_only`) |

`same` + `variant` is the merged space. A Czech class that has no safe twin in
DFG/GTSDB simply stays out of that direction — nothing is force-paired.

**Regenerate** (needs Pillow and a Noto or DejaVu font for the PDF):

```bash
cd datasets/mapping
python3 build_class_mapping.py       # writes the CSVs, label_space.json, summary.txt
python3 make_review_pdf.py           # writes class_review.pdf (177 rows, 36 pages)
# datasets/ elsewhere: POVA_DATASETS=/path/to/datasets python3 build_class_mapping.py
```

**Coverage** (run of 2026-12-19, see `summary.txt`):

| | classes | tier same | variant | partial | none | merged test boxes |
|---|---:|---:|---:|---:|---:|---:|
| DFG → Czech | 200 | 105 | 62 | 18 | 15 | 83.3 % of 3 438 |
| GTSDB → Czech | 43 | 31 | 11 | 1 | 0 | 99.6 % of 1 211 |

Union label space: **177 labels** = 143 merged (keyed by the Czech class) + 34
dataset-only. Of the merged ones, **32 labels are covered by all three datasets**
(819 DFG test boxes, 717 GTSDB boxes, 23 887 Czech boxes), 140 are covered by
Czech + DFG (2 863 DFG test boxes, 61 942 Czech boxes) and 35 by Czech + GTSDB
(846 GTSDB boxes, 25 013 Czech boxes). 146/365 Czech classes have a DFG
counterpart, 37/365 a GTSDB one; all 43 GTSDB classes except `bend` fold into a
Czech label (`bend` = German *kurvenreiche Strecke*, 5 boxes, `partial`).

**Scoring DFG with our model** — the practical recipe, all of it already verified:

1. train on `DFG/annotations/aug/train.json` (14 029 images, 40 640 boxes), score
   `DFG/annotations/default/test.json` (1 703 images, 4 393 boxes) — `test.json` is
   byte-identical in both archives;
2. drop `ignore=True` (3 451 difficult instances), they are neither trained nor scored;
3. build the image list from the JSONs only — 532 images in `JPEGImages/` have no
   annotation and would turn into false negatives;
4. convert our Czech output class to a DFG class **through `class_mapping.csv`**
   (`merge_into`, tiers `same`+`variant`); a Czech class with no twin must be
   dropped from the score, not mapped to the nearest-looking DFG class.

**Audit findings — the pairs that look obvious and are wrong.** Every direction
call below was made from pixels (per-crop symbol mass left/right of the sign's
centre, validated against classes whose Czech caption names the direction in
words), not from reading thumbnails, because the review PDF caught real errors:

* `II-45.1` / `II-45.2`: the wiki text for the Slovenian codelist calls 45.1
  *turn left*, every DFG image of 45.1 is a **right** arrow. Mapping follows the
  images: `II-45.1 → C2b`, `II-45.2 → C2c`, and GTSDB `go right` / `go left` were
  re-pointed to match.
* `II-28` is **no overtaking** → `B21a`, not the U-turn ban: the U-turn ban is law
  code `II-27` and DFG has no such class, so Czech `B25` has no DFG twin. (The old
  wiki-derived name "prepovedano obračanje" on `II-28` is what caused the error;
  its counterpart `III-16` = *end of no overtaking* → `B21b` confirms the fix.)
* falling rocks `I-13` / `I-13.1` → **`A18`** *Kamení na vozovce* only. `A17`
  *Odlétávající štěrk* (flying gravel, symbol = vehicle + spray) is a different
  sign and has no DFG twin.
* `C5b` is the **end** of the snow-chain duty (chain disc with a red slash), not a
  second chains sign: `II-39 → C5a`, `IV-6 → C15a` (winter-equipment panel).
* `B11` verified from crops as *zákaz vjezdu všech motorových vozidel* (red disc
  with car + motorcycle) → `II-18`; the one-way sign is `IP4a`/`IP4b` (DFG `III-2`).
* DFG has **no** `II-20`, `II-24`, `II-25` — the regulation lists those codes only
  as examples of value panels, they are absent from the 200 categories and from
  `category-info/`. Don't hunt for crops of them.
* DFG numbering is the **pre-2024** Pravilnik (PISRS PRAV2547). The 2024
  amendment renumbers the signs, so a source newer than the dataset will disagree.
* GTSDB class **ids** follow the alphabetical Ultralytics `classes.txt`
  (`27 road narrows`, `13 keep left`, `41 traffic signal`); an earlier export of
  the same data used GTSRB sign numbers. `build_class_mapping.py` keys on names,
  so it is immune — hand-made crop sheets are not, always re-read `classes.txt`.

`class_review.pdf` is the evidence: one row per mapped label, one crop per
dataset (auto-picked, the box closest to 250 px tall), tier printed in every
caption, empty cell = the label does not exist in that dataset. Rows fixed after
the first pass are marked in red; keep it in sync when the crosswalk changes.

---

## Not obtained yet

* **BTSD / BelgiumTS** – <https://btsd.ethz.ch/shareddata/>. We do **not** need it
  for the DFG augmented images (those frames are already inside
  `JPEGImages.tar.bz2`). Only fetch it if raw BTSD sequences are wanted:
  `BelgiumTSC_Training.zip` + `BelgiumTSC_Testing.zip` (248 MB, cropped signs for
  classification), `Annotations/annotations.tar` + `BelgiumTSD_annotations.zip`
  (~1.2 GB, detection-only) or the full sequences (~22 GB, 15 004 frames × 8
  cameras). Big split archives need `cat part* | tar -x`.
* **Onboard video from South Moravia (Svetozár Nosko)** – listed in the proposal as
  "not delivered yet". Nothing to fetch; chase the team. It is the intended
  motion-blur / "Liberecká perla" style evaluation material.

---

## Integrity checks

```bash
# school corpus: every split path resolves, image/label pairs match
cd datasets/school-data/dataset_by_source
for f in train val test synval unassigned; do
  while read -r p; do [ -f "$p" ] || echo "missing $p"; done < $f.txt
done

# DFG archive intact end-to-end (dir entry + 16 264 jpg) and matches the JSONs
tar tjf datasets/DFG/JPEGImages.tar.bz2 | wc -l          # 16 265

# GTSDB – re-hashes every image against checksums.sha256
python3 datasets/GTSDB/download_gtsdb.py --verify-only
cd datasets/GTSDB && sha256sum -c checksums.sha256

# mapping – rebuild the crosswalk tables and the audit sheet from the datasets
cd datasets/mapping
python3 build_class_mapping.py
python3 make_review_pdf.py
```

Results of the run on 2026-12-19:

* school splits 42 107 / 2 579 / 2 599 / 4 062 / 3 548 – every path resolves, image
  and label counts match per source, 0 malformed label rows, no class id outside
  0–364, 54 852 JPG + 43 PNG.
* DFG `JPEGImages.tar.bz2` reads to the end: 16 264 JPEGs, ids `0000001`–`016264`
  with no gaps. All 15 732 names referenced by the five annotation files are on
  disk (0 missing); the 532 unannotated files are all in the original id range
  (`0000001`–`007489`) and are ordinary readable 1920×1080 JPEGs. A 60-image random
  spot-check matched the COCO `width`/`height` exactly.
* GTSDB `--verify-only` → `images=899/899 boxes=1211 classes=43 problems=0`;
  `sha256sum -c checksums.sha256` → 899/899 OK, exit 0.
* `mapping/` regenerates from the three datasets alone, no hand-edited tables
  involved: 200 DFG rows, 43 GTSDB rows, 365 Czech rows, 177 union labels; the
  built-in sanity check (every DFG class appears in the crosswalk, every Czech
  class named by the crosswalk exists in `classes.txt`) passes; `class_review.pdf`
  comes out at 177 rows / 36 pages.
