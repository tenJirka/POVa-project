"""Pipeline B on video: YOLO boxes + ByteTrack, classes assigned by the ViT.

Per frame: detector proposes boxes -> ByteTrack keeps sign identity -> every
crop goes through the ViT (same margin rule as build_crops) -> the FINAL class
of a sign is the majority-vote argmax of accumulated per-class probabilities
over all frames its track has seen. The vote also kills per-frame label
flicker, which is the classic offline-pipeline win.

JSONL per detection carries BOTH classifications (ablation for the report):

    {"frame": 40, "track_id": 7, "yolo_cls": "P2", "vit_cls": "P4",
     "conf": 0.91, "box": [...], "votes_top3": [["P4", 12.4], ...]}

    .venv/bin/python -m pova.offline.run_video --detector runs/union11s/weights/best.pt \
        --vit runs/vit/vitb16/best.pt --video clips/drive.mp4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from ultralytics import YOLO
from ultralytics.utils import LOGGER

from pova.common.crops import square_expand
from pova.common.labels import load_classes
from pova.common.precision import resolve_device
from pova.offline.train_vit import make_transforms

LOGGER.setLevel(40)


@torch.no_grad()
def vit_probs(model, transform, device, crops: list[np.ndarray]) -> np.ndarray:
    if not crops:
        return np.zeros((0, 0))
    from PIL import Image
    x = torch.stack([transform(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                     for c in crops]).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(x)
    p = torch.softmax(logits.float(), dim=1)
    return p.cpu().numpy()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--detector", required=True, help="union YOLO checkpoint")
    p.add_argument("--vit", required=True, help="runs/vit/<name>/best.pt")
    p.add_argument("--video", required=True)
    p.add_argument("--classes", default="datasets/union/classes_union.txt")
    p.add_argument("--out", default="")
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.35,
                   help="MUST match the margin used by build_crops")
    p.add_argument("--device", default="0")
    p.add_argument("--vit-device", default="", help="default: same as --device")
    p.add_argument("--frames", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()

    video = Path(args.video)
    out_dir = Path(args.out) if args.out else \
        Path("runs/tracks") / f"{video.stem}_{Path(args.detector).stem}_vit"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = load_classes(args.classes)
    vit_device = resolve_device(args.vit_device or args.device)

    ck = torch.load(args.vit, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    vit = timm.create_model(meta["model"], pretrained=False,
                            num_classes=len(meta["uids"]))
    vit.load_state_dict(ck["state_dict"])
    vit.to(vit_device).eval()
    transform = make_transforms(meta["imgsz"], meta["mean"], meta["std"], train=False)
    uids = meta["uids"]

    det = YOLO(args.detector)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        p.error(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(
            str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
            fps / args.stride,
            (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
             int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))

    votes: dict[int, np.ndarray] = {}
    n_frames = n_det = 0
    track_ids: set[int] = set()
    with open(out_dir / "tracks.jsonl", "w", encoding="utf-8") as log:
        results = det.track(source=str(video), stream=True, persist=True,
                            tracker=args.tracker, imgsz=args.imgsz, conf=args.conf,
                            iou=args.iou, device=str(args.device), verbose=False,
                            vid_stride=args.stride, max_det=100)
        for i, r in enumerate(results):
            n_frames += 1
            frame_no = i * args.stride
            im0 = r.orig_img
            H, W = im0.shape[:2]
            dets = []
            for b in r.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                tid = int(b.id.item()) if b.id is not None else -1
                dets.append({"yolo_cls": int(b.cls.item()),
                             "yolo_conf": float(b.conf.item()), "tid": tid,
                             "xyxy": (x1, y1, x2, y2)})
            crops = []
            for d in dets:
                X1, Y1, X2, Y2 = square_expand(*d["xyxy"], W, H, args.margin)
                crops.append(im0[Y1:Y2, X1:X2])
            probs = vit_probs(vit, transform, vit_device, crops)
            entries = []
            for d, pvec in zip(dets, probs):
                tid = d["tid"]
                n_det += 1
                if tid >= 0:
                    track_ids.add(tid)
                    if tid not in votes:
                        votes[tid] = np.zeros(len(uids), dtype=np.float64)
                    votes[tid] += pvec
                    acc = votes[tid]
                else:
                    acc = pvec
                head_idx = int(acc.argmax())
                uid = uids[head_idx]
                top3 = np.argsort(-acc)[:3]
                entries.append({
                    "frame": frame_no, "t": round(frame_no / fps, 3),
                    "track_id": tid,
                    "cls_id": uid, "cls_name": names[uid],
                    "conf": round(float(acc[head_idx] / max(acc.sum(), 1e-9)), 4),
                    "yolo_cls_id": d["yolo_cls"],
                    "yolo_cls_name": names[d["yolo_cls"]],
                    "yolo_conf": round(d["yolo_conf"], 4),
                    "box": [int(v) for v in d["xyxy"]],
                    "votes_top3": [[names[uids[int(h)]], round(float(acc[int(h)]), 3)]
                                   for h in top3],
                })
                if writer is not None:
                    x1, y1, x2, y2 = (int(v) for v in d["xyxy"])
                    color = (30 + (uid * 53) % 200, 120, 220 - (uid * 29) % 180)
                    cv2.rectangle(im0, (x1, y1), (x2, y2), color, 2)
                    label = f"#{tid} {names[uid]} {entries[-1]['conf']:.2f}"
                    cv2.putText(im0, label, (x1, max(15, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
            log.write(json.dumps({"frame": frame_no, "signs": entries}) + "\n")
            if writer is not None:
                writer.write(im0)
            if args.frames and n_frames >= args.frames:
                break
    if writer is not None:
        writer.release()
    cap.release()
    summary = {"frames": n_frames, "detections": n_det,
               "unique_tracks": len(track_ids),
               "video": str(out_dir / "annotated.mp4") if writer else None}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
