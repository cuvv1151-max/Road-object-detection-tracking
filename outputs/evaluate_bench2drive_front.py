"""Score front-view detections and tracks against projected Bench2Drive labels."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

from compare_bench2drive_frame import iou

FIELDS = ["x1", "y1", "x2", "y2"]


def visible_boxes(annotation, width, height):
    camera = annotation["sensors"]["CAM_FRONT"]
    boxes = {}
    for actor in annotation["bounding_boxes"]:
        if actor["class"] != "vehicle" or "world_cord" not in actor:
            continue
        points = np.column_stack((actor["world_cord"], np.ones(8)))
        camera_points = points @ np.asarray(camera["world2cam"]).T
        optical = camera_points[:, [1, 2, 0]] * [1, -1, 1]
        if (optical[:, 2] <= 0.1).any():
            continue
        projected = optical @ np.asarray(camera["intrinsic"]).T
        pixels = projected[:, :2] / projected[:, 2:3]
        box = np.r_[pixels.min(0), pixels.max(0)].clip(0, [width, height, width, height])
        if (box[2:] > box[:2]).all():
            boxes[int(actor["id"])] = box
    return boxes


def load_rows(path, confidence):
    frames = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if float(row["confidence"]) >= confidence:
                frames.setdefault(int(row["frame"]), []).append(row)
    return frames


def save_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "detections", "tracks", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=19, help="Inclusive frame number")
    parser.add_argument("--confidence", type=float, default=0.1)
    args = parser.parse_args()
    if args.end < args.start or not 0 <= args.confidence <= 1:
        parser.error("Invalid frame range or confidence.")
    annotations = {int(p.name.split(".")[0]): p for p in
                   (args.scene / "anno").glob("*.json.gz")}
    images = {int(p.stem): p for p in (args.scene / "camera/rgb_front").glob("*.jpg")}
    sources = {"detection": load_rows(args.detections, args.confidence),
               "tracking": load_rows(args.tracks, args.confidence)}
    summary = {kind: dict(TP=0, FP=0, FN=0) for kind in sources}
    previous_track = {}
    id_changes = 0
    truth_rows, matches = [], []
    for frame in range(args.start, args.end + 1):
        image = cv2.imread(str(images[frame]))
        if image is None:
            raise OSError(f"Could not read frame {frame}")
        height, width = image.shape[:2]
        with gzip.open(annotations[frame], "rt", encoding="utf-8") as file:
            truth = visible_boxes(json.load(file), width, height)
        truth_rows.extend([frame, ident, *box] for ident, box in truth.items())
        for kind, source in sources.items():
            remaining = truth.copy()
            predictions = sorted(source.get(frame, []), key=lambda row: -float(row["confidence"]))
            for row in predictions:
                box = np.array([float(row[key]) for key in FIELDS])
                overlap, ident = max(((iou(box, gt), ident) for ident, gt in remaining.items()),
                                     default=(0, None))
                status = "TP" if overlap >= 0.5 else "FP"
                track_id = row.get("track_id", "")
                if status == "TP":
                    del remaining[ident]
                    if kind == "tracking":
                        id_changes += int(previous_track.get(ident, track_id) != track_id)
                        previous_track[ident] = track_id
                summary[kind][status] += 1
                matches.append([frame, kind, status, ident if status == "TP" else "",
                                track_id, row["confidence"], round(overlap, 4)])
            summary[kind]["FN"] += len(remaining)
            matches.extend([frame, kind, "FN", ident, "", "", ""] for ident in remaining)
    for values in summary.values():
        tp, fp, fn = (values[key] for key in ("TP", "FP", "FN"))
        values["precision"] = tp / (tp + fp) if tp + fp else None
        values["recall"] = tp / (tp + fn) if tp + fn else None
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / "front-truth.csv", ["frame", "gt_id", *FIELDS], truth_rows)
    save_csv(args.output / "front-matches.csv",
             ["frame", "source", "status", "gt_id", "track_id", "confidence", "iou"], matches)
    report = dict(start=args.start, end=args.end, confidence=args.confidence, iou=0.5,
                  truth="Projected vehicle boxes; no occlusion or CARLA subtype filtering",
                  matched_track_id_changes=id_changes, **summary)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
