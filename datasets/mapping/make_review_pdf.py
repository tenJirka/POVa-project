#!/usr/bin/env python3
"""Visual audit sheet: one page-row per mapped label, one crop per dataset.

Run:  python3 make_review_pdf.py            ->  class_review.pdf (next to this script)
Reads label_space.json produced by build_class_mapping.py.
Crops are chosen automatically: the box closest to ~250 px tall per class.
"""
import csv
import json
import math
import os
import random
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("POVA_DATASETS") or os.path.dirname(HERE)
SPLITS = ("train", "val", "test")
FONTS = ("/usr/share/fonts/noto/NotoSans-Regular.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FONTS_B = ("/usr/share/fonts/noto/NotoSans-Bold.ttf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def pick_font(paths, size):
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


W, H = 1754, 1242                 # A4 landscape at 150 dpi
ROWS = 5
ROW = 226
TW, TH = 380, 172                 # thumbnail box
# rows corrected after the visual audit of the first review print (2026-12-19):
# the Slovenian left/right arrow pair is numbered the other way round in the
# wiki text than in the DFG images, II-28 is no-overtaking (the U-turn ban is
# II-27, which DFG does not have), falling rocks is CZ A18 only, C5b is the END
# of the snow-chain duty, and GTSDB was re-exported with new class ids.
AUDIT_DFG = {"II-45.1", "II-45.2", "I-13", "I-13.1", "II-28", "II-39", "IV-6"}
AUDIT_GTS = {"go left", "go right", "no overtaking", "road narrows"}

COLS = [(340, "Czech"), (760, "DFG (Slovenia)"), (1180, "GTSDB (Germany)")]

dfg_tier = {r["dfg_class"]: r["tier"] for r in csv.DictReader(
    open(os.path.join(HERE, "class_mapping.csv"), encoding="utf-8"), delimiter=";")}
gts_tier = {r["gtsdb_class"]: r["tier"] for r in csv.DictReader(
    open(os.path.join(HERE, "gtsdb_mapping.csv"), encoding="utf-8"), delimiter=";")}

f_big = pick_font(FONTS_B, 18)
f_txt = pick_font(FONTS, 15)
f_cap = pick_font(FONTS, 14)


def wrap(d, text, width, font):
    out, line = [], ""
    for word in str(text).split():
        if d.textlength(line + " " + word, font) < width:
            line = (line + " " + word).strip()
        else:
            out.append(line); line = word
    out.append(line)
    return out


def paste(canvas, path, ybox, col_x, row_y, margin=0.25):
    """crop a YOLO box out of an image and paste it centred in the cell"""
    try:
        im = Image.open(path).convert("RGB")
    except OSError:
        return False
    iw, ih = im.size
    bcx, bcy, bw, bh = ybox
    x0, y0 = int((bcx - bw / 2) * iw), int((bcy - bh / 2) * ih)
    x1, y1 = int((bcx + bw / 2) * iw), int((bcy + bh / 2) * ih)
    m = int(margin * max(x1 - x0, 1))
    x0, y0 = max(0, x0 - m), max(0, y0 - m)
    x1, y1 = min(iw, x1 + m), min(ih, y1 + m)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    cr = im.crop((x0, y0, x1, y1))
    cr.thumbnail((TW, TH))
    canvas.paste(cr, (col_x + (TW - cr.width) // 2, row_y + (TH - cr.height) // 2))
    return True


def find_images(stem):
    for e in (".jpg", ".jpeg", ".png"):
        if os.path.exists(stem + e):
            return stem + e
    return None


# ---------------------------------------------------------------- candidates --
def cz_candidates(want, per_class=40, seed=3):
    """cz id -> list of (image, box) samples"""
    root = os.path.join(DATA, "school-data", "dataset_by_source")
    out = {i: [] for i in want}
    for src in sorted(os.listdir(root)):
        lp = os.path.join(root, src, "labels")
        ip = os.path.join(root, src, "images")
        if not os.path.isdir(lp):
            continue
        files = sorted(os.listdir(lp))
        random.Random(seed + len(src)).shuffle(files)
        for fn in files:
            if all(len(v) >= per_class for v in out.values()):
                return out
            stem = os.path.splitext(fn)[0]
            img = find_images(os.path.join(ip, stem))
            if not img:
                continue
            for line in open(os.path.join(lp, fn)):
                p = line.split()
                if len(p) >= 5:
                    c = int(p[0])
                    if c in out and len(out[c]) < per_class:
                        out[c].append((img, [float(x) for x in p[1:5]]))
    return out


def gtsdb_candidates(per_class=12, seed=5):
    root = os.path.join(DATA, "GTSDB")
    out = {}
    for sp in SPLITS:
        lp = os.path.join(root, "labels", sp)
        files = sorted(os.listdir(lp))
        random.Random(seed).shuffle(files)
        for fn in files:
            stem = os.path.join(root, "images", sp, fn[:-4])
            img = find_images(stem)
            if not img:
                continue
            for line in open(os.path.join(lp, fn)):
                p = line.split()
                if len(p) >= 5:
                    out.setdefault(int(p[0]), []).append((img, [float(x) for x in p[1:5]]))
    return out


def best(cands):
    """pick the crop whose height is nearest 250 px"""
    scored = []
    for path, box in cands:
        try:
            iw, ih = Image.open(path).size
        except OSError:
            continue
        h = box[3] * ih
        if h < 20:
            continue
        scored.append((abs(math.log(h / 250.0)), path, box))
    if not scored:
        return None
    return min(scored)[1:]


def dfg_crop(name, keep=6):
    """DFG ships ready-made crops; pick one about 200-400 px tall"""
    d = os.path.join(DATA, "DFG", "category-info", name)
    if not os.path.isdir(d):
        return None
    files = [os.path.join(d, f) for f in sorted(os.listdir(d))]
    random.Random(1).shuffle(files)
    scored = []
    for p in files[:120]:
        try:
            iw, ih = Image.open(p).size
        except OSError:
            continue
        scored.append((abs(math.log(ih / 300.0)), p))
    return min(scored)[1] if scored else None


# ------------------------------------------------------------------- render --
def main():
    space = json.load(open(os.path.join(HERE, "label_space.json"), encoding="utf-8"))
    dfg_names = json.load(open(os.path.join(HERE, "dfg_sign_names.json"), encoding="utf-8"))
    rows = []

    for cz, v in sorted(space["merged"].items(), key=lambda kv: kv[1]["cz_id"]):
        rows.append({"cz": cz, "cz_id": v["cz_id"], "cz_name": v["cz_name"],
                     "cz_boxes": v["cz_boxes"], "dfg": v["dfg"], "gtsdb": v.get("gtsdb"),
                     "note": ""})
    for key, v in sorted(space["other_only"].items(), key=lambda kv: kv[0]):
        if key.startswith("GTSDB:"):
            rows.append({"cz": None, "cz_name": v.get("nearest_cz", ""), "cz_near": True,
                         "cz_id": None, "cz_boxes": None, "dfg": [],
                         "gtsdb": key[6:], "note": "GTSDB-only (%s): %s" % (v["tier"], v["note"])})
        else:
            rows.append({"cz": None, "cz_name": v.get("nearest_cz", ""), "cz_near": True,
                         "cz_id": None, "cz_boxes": None,
                         "dfg": [key], "gtsdb": None,
                         "note": "DFG-only (%s): %s" % (v["tier"], v["note"])})

    cz_ids = {r["cz"] for r in rows if r["cz"]}
    names = [l.strip() for l in open(os.path.join(DATA, "school-data",
             "dataset_by_source", "classes.txt"))]
    import re
    want = {i for i, n in enumerate(names)
            if re.sub(r"__alias\d+$", "", n) in cz_ids or n in cz_ids}
    near_ids = {x.strip() for r in rows if r["cz"] is None for x in r["cz_name"].split()}
    cznear = cz_candidates({i for i, n in enumerate(names)
                            if n in near_ids or re.sub(r"__alias\d+$", "", n) in near_ids},
                           per_class=8)
    print("collecting crops for %d Czech classes ..." % len(want))
    czc = cz_candidates(want)
    gtc = gtsdb_candidates()
    gts_names = [l.strip() for l in open(os.path.join(DATA, "GTSDB", "classes.txt"))]

    pages, page = [], None
    d = None
    for idx, r in enumerate(rows):
        if page is None or (idx // ROWS) != ((idx - 1) // ROWS):
            page = Image.new("RGB", (W, H), "white")
            d = ImageDraw.Draw(page)
            d.text((20, 18), "POVa – cross-dataset class mapping, visual check",
                   font=f_big, fill="black")
            d.text((20, 44), "%d mapped labels · one crop per dataset (auto-selected, "
                   "nearest to 250 px tall) · rows marked in red were fixed after the "
                   "first visual review" % len(rows), font=f_cap, fill=(90, 90, 90))
            d.line((20, 70, W - 20, 70), fill=(160, 160, 160))
            pages.append(page)
        y = 84 + (idx % ROWS) * ROW + 26
        for cx, title in COLS:
            d.text((cx, y - 22), title, font=f_cap, fill=(90, 90, 90))
        head = (r["cz"] or ("DFG " + r["dfg"][0] if r["dfg"] else "GTSDB " + r["gtsdb"])
                or "?")
        if r["cz"] is None:
            head += "   (no Czech twin - own label)"
        d.text((20, y - 2), head, font=f_big, fill="black")
        if (set(r["dfg"] or []) & AUDIT_DFG) or (r["gtsdb"] in AUDIT_GTS):
            d.text((24 + d.textlength(head, font=f_big), y - 2),
                   "◀ fixed after the first visual review", font=f_cap, fill=(190, 0, 0))
        lines = []
        if r["cz"]:
            lines.append("cz id %d · %s boxes" % (r["cz_id"], r["cz_boxes"]))
            if r["cz_name"]:
                lines.append(r["cz_name"])
        if r["dfg"]:
            lines.append("DFG: " + ", ".join("%s (%s)" % (n, dfg_tier.get(n, "?")) for n in r["dfg"]))
        if r["gtsdb"]:
            lines.append("GTSDB: %s (%s)" % (r["gtsdb"], gts_tier.get(r["gtsdb"], "?")))
        if r["note"]:
            lines.append(r["note"])
        yy = y + 22
        for ln in lines[:5]:
            for sub in wrap(d, ln, 300, f_txt)[:2]:
                d.text((20, yy), sub, font=f_txt, fill=(60, 60, 60))
                yy += 17

        got = {}
        if r["cz"]:
            cands = [c for cid in (i for i, n in enumerate(names)
                                   if n == r["cz"] or re.sub(r"__alias\d+$", "", n) == r["cz"])
                     for c in czc.get(cid, [])]
            got["cz"] = best(cands)
        elif r["cz_name"]:
            near = {x.strip() for x in r["cz_name"].split()}
            cands = [c for cid in (i for i, n in enumerate(names)
                                   if n in near or re.sub(r"__alias\d+$", "", n) in near)
                     for c in cznear.get(cid, [])]
            got["cz"] = best(cands)
        if r["dfg"]:
            got["dfg"] = dfg_crop(sorted(r["dfg"], key=lambda n: dfg_names.get(n, {}).get("id", 0))[0])
        if r["gtsdb"]:
            i = gts_names.index(r["gtsdb"])
            got["gtsdb"] = best(gtc.get(i, []))

        for (cx, title), key in zip(COLS, ("cz", "dfg", "gtsdb")):
            box = (cx, y, cx + TW, y + TH)
            if got.get(key):
                ok = thumb(page, got[key], cx, y) if key == "dfg" else paste(page, got[key][0], got[key][1], cx, y)
                d.rectangle((cx, y, cx + TW, y + TH), outline=(120, 120, 120))
                if not ok:
                    d.text((cx + 8, y + 8), "crop failed", font=f_cap, fill=(200, 0, 0))
            else:
                d.rectangle((cx, y, cx + TW, y + TH), outline=(200, 200, 200))
                d.text((cx + 12, y + TH // 2 - 10), "not in this dataset", font=f_cap,
                       fill=(190, 190, 190))
            cap = caption(key, r, dfg_names, names)
            if d.textlength(cap, font=f_cap) > TW - 4:      # keep it inside the column
                keep = ""
                for word in cap.split():
                    if d.textlength(keep + " " + word, font=f_cap) > TW - 8:
                        break
                    keep = (keep + " " + word).strip()
                cap = keep.rstrip(" ,-") + " …"
            d.text((cx, y + TH + 2), cap, font=f_cap, fill=(40, 40, 40))
        d.line((20, y - 26, W - 20, y - 26), fill=(215, 215, 215))

    for n, p in enumerate(pages, 1):
        ImageDraw.Draw(p).text((W - 120, 18), "page %d / %d" % (n, len(pages)),
                               font=f_cap, fill=(90, 90, 90))
    out = os.path.join(HERE, "class_review.pdf")
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=150.0)
    print("wrote", out, "-", len(rows), "rows,", len(pages), "pages")


def thumb(canvas, path, cx, y):
    im = Image.open(path).convert("RGB")
    im.thumbnail((TW, TH))
    canvas.paste(im, (cx + (TW - im.width) // 2, y + (TH - im.height) // 2))
    return True


def caption(key, r, dfg_names, names, tiers=None):
    if key == "cz":
        return r["cz"] or ("nearest CZ: " + r["cz_name"] if r["cz_name"] else "—")
    if key == "dfg":
        if not r["dfg"]:
            return "—"
        n = sorted(r["dfg"], key=lambda x: dfg_names.get(x, {}).get("id", 0))[0]
        return "%s (%s) · %s" % (n, (tiers or dfg_tier).get(n, "?"),
                                 dfg_names.get(n, {}).get("en", ""))
    if not r["gtsdb"]:
        return "—"
    return "%s (%s)" % (r["gtsdb"], (tiers or gts_tier).get(r["gtsdb"], "?"))


if __name__ == "__main__":
    main()
