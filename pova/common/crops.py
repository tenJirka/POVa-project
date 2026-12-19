"""Crop geometry shared by the crop builder and the offline video pipeline.

Box crops are squared and expanded by ``margin`` fractions of the side before
being fed to the classifier (context around the sign helps: mounting, pole,
occluders) -- both crop BUILD time and inference time must use the same rule.
"""
from __future__ import annotations


def square_expand(x1: float, y1: float, x2: float, y2: float,
                  W: int, H: int, margin: float = 0.35
                  ) -> tuple[int, int, int, int]:
    """Return integer pixel rect: box -> square -> grow by margin, clipped."""
    cx, cy = (x1 + x2) / 2, (y1 + y2)  / 2
    side = max(x2 - x1, y2 - y1) * (1.0 + margin)
    half = side / 2
    X1 = max(0, int(round(cx - half)))
    Y1 = max(0, int(round(cy - half)))
    X2 = min(W, int(round(cx + half)))
    Y2 = min(H, int(round(cy + half)))
    return X1, Y1, X2, Y2
