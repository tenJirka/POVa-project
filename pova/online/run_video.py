"""Pipeline A on video: detect + classify + track signs, one YOLO pass.

Writes an annotated video and a JSONL track log (one line per detection):

    {"frame": 12, "t": 0.4, "track_id": 3, "cls_id": 303, "cls_name": "P2",
     "conf": 0.87, "box": [x1, y1, x2, y2]}

Sign identity: Ultralytics' ByteTrack association (persist across frames).
A track_id = one sign appearance; forward-facing dashcam footage almost never
re-shows a sign after it left the frame, which makes this the practical
notion of "identity" (see the plan).

    .venv/bin/python -m pova.online.run_video --weights runs/union11l/weights/best.pt \
        --video clips/drive.mp4 --imgsz 1280
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO
from ultralytics.utils import LOGGER

LOGGER.setLevel(40)  # silence per-frame ultralytics chatter


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--out", default="", help="default: runs/tracks/<video>_<wstem>/")
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--device", default="0")
    p.add_argument("--frames", type=int, default=0, help="limit frames (0 = all)")
    p.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    p.add_argument("--no-video", action="store_true", help="track log only")
    args = p.parse_args()

    video = Path(args.video)
    stem = video.stem
    out_dir = Path(args.out) if args.out else Path("runs/tracks") / f"{stem}_{Path(args.weights).stem}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        p.error(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    model = YOLO(args.weights)
    names = model.names

    writer = None
    if not args.no_video:
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps / args.stride,
                                 (vw, vh))

    n_det = n_frames = 0
    track_ids: set[int] = set()
    log_path = out_dir / "tracks.jsonl"
    with open(log_path, "w", encoding="utf-8") as log:
        results = model.track(source=str(video), stream=True, persist=True,
                              tracker=args.tracker, imgsz=args.imgsz,
                              conf=args.conf, iou=args.iou, device=args.device,
                              verbose=False, vid_stride=args.stride, max_det=100)
        for i, r in enumerate(results):
            n_frames += 1
            frame_no = i * args.stride
            entries = []
            im0 = r.orig_img
            for b in r.boxes:
                cls = int(b.cls.item())
                conf = float(b.conf.item())
                x1, y1, x2, y2 = (int(v) for v in b.xyxy[0])
                tid = int(b.id.item()) if b.id is not None else -1
                track_ids.add(tid)
                name = names[cls]
                entries.append({"frame": frame_no, "t": round(frame_no / fps, 3),
                                "track_id": tid, "cls_id": cls, "cls_name": name,
                                "conf": round(conf, 4), "box": [x1, y1, x2, y2]})
                n_det += 1
                if writer is not None:
                    color = (30 + (cls * 53) % 200, 120, 220 - (cls * 29) % 180)
                    cv2.rectangle(im0, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(im0, f"#{tid} {name} {conf:.2f}", (x1, max(15, y1 - 6)),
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
               "unique_tracks": len(track_ids - {-1}),
               "video": str(out_dir / "annotated.mp4") if writer else None}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
