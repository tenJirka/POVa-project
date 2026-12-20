"""YOLO label IO and the fixed dataset splits.

Format (AGENTS.md hard rules): ``class cx cy w h``, normalised 0..1, class id =
line index in classes.txt (0-based). An EMPTY label file means the frame was
reviewed and contains no sign (a negative). A MISSING label file is never a
negative -- never synthesise one.
"""
from __future__ import annotations

from pathlib import Path

# (cls, cx, cy, w, h), normalised
Box = tuple[int, float, float, float, float]


def load_classes(path: str | Path) -> list[str]:
    """Read a classes.txt (line index == class id; names may contain spaces)."""
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def load_split(split_txt: str | Path, root: str | Path | None = None) -> list[Path]:
    """Read a train/val/test.txt image list; resolve entries against the
    directory of the txt (or an explicit root)."""
    split_txt = Path(split_txt)
    root = Path(root) if root is not None else split_txt.parent
    out = []
    with open(split_txt, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                # Union image symlinks have their own remapped labels.
                out.append((root / line).absolute())
    return out


def img2label(img: str | Path) -> Path:
    """Ultralytics convention: ``/images/`` -> ``/labels/``, ext -> ``.txt``.
    Falls back to ``<parent-of-parent>/labels/<name>.txt`` for trees without an
    ``images`` directory component (never used for our derived trees)."""
    s = str(img)
    if "/images/" in s:
        p = Path(s.replace("/images/", "/labels/"))
    else:
        img = Path(img)
        p = img.parent.parent / "labels" / img.name
    return p.with_suffix(".txt")


def read_labels(label: str | Path) -> list[Box]:
    """Parse a YOLO label file. Missing file -> KeyError by design: callers
    must decide what a missing label means (it is never a negative)."""
    label = Path(label)
    rows: list[Box] = []
    with open(label, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            cls = int(float(parts[0]))
            rows.append((cls, *(float(p) for p in parts[1:5])))
    return rows


def count_boxes(label: str | Path) -> int:
    try:
        return len(read_labels(label))
    except FileNotFoundError:
        return -1  # missing: NOT a negative, flag it


def write_labels(label: str | Path, rows: list[Box]) -> None:
    """Write a YOLO label file (empty list -> empty file = reviewed negative)."""
    label = Path(label)
    label.parent.mkdir(parents=True, exist_ok=True)
    with open(label, "w", encoding="utf-8") as f:
        for cls, cx, cy, w, h in rows:
            f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
