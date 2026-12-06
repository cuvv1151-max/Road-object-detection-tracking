"""Audit projected vehicle boxes using the quantized front-camera depth."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "evaluation", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with (args.evaluation / "front-matches.csv").open() as file:
        matches = {(int(row["frame"]), int(row["gt_id"])): row["status"]
                   for row in csv.DictReader(file)
                   if row["source"] == "detection" and row["gt_id"]}
    args.output.mkdir(parents=True, exist_ok=True)
    previews = []
    with (args.output / "visibility-audit.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "gt_id", "detection_status", "sample_pixels",
                         "near_corner_m", "closer_depth_fraction", "review_flag"])
        for frame in sorted({frame for frame, _ in matches}):
            stem = f"{frame:05d}"
            with gzip.open(args.scene / "anno" / f"{stem}.json.gz", "rt") as stream:
                annotation = json.load(stream)
            depth = cv2.imread(str(args.scene / "camera/depth_front" / f"{stem}.png"), -1)
            rgb = cv2.imread(str(args.scene / "camera/rgb_front" / f"{stem}.jpg"))
            if depth is None or rgb is None or depth.ndim != 2 or depth.shape != rgb.shape[:2]:
                raise ValueError(f"Invalid or misaligned inputs for frame {frame}")
            sensor = annotation["sensors"]["CAM_FRONT"]
            height, width = depth.shape
            for actor in annotation["bounding_boxes"]:
                ident = int(actor["id"])
                status = matches.get((frame, ident))
                if status is None:
                    continue
                corners = np.column_stack((actor["world_cord"], np.ones(8)))
                camera = (corners @ np.asarray(sensor["world2cam"]).T)[:, [1, 2, 0]] * [1, -1, 1]
                projected = camera @ np.asarray(sensor["intrinsic"]).T
                pixels = projected[:, :2] / projected[:, 2:3]
                hull = cv2.convexHull(np.rint(pixels).astype(np.int32))
                mask = np.zeros((height, width), dtype=np.uint8)
                cv2.fillConvexPoly(mask, hull, 1)
                samples = depth[(mask != 0) & (depth > 0) & (depth < 255)]
                near = float(camera[:, 2].min())
                fraction = float(np.mean(samples < near - 2)) if samples.size else None
                flag = fraction is not None and fraction >= 0.8
                writer.writerow([frame, ident, status, samples.size, round(near, 3),
                                 round(fraction, 4) if fraction is not None else "", flag])
                color = (0, 190, 255) if flag else (70, 230, 90) if status == "TP" else (210, 180, 120)
                cv2.polylines(rgb, [hull], True, color, 2)
            if frame in (0, 4, 10, 19):
                cv2.putText(rgb, f"Frame {frame:04d}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX,
                            1.3, (255, 255, 255), 2)
                previews.append(cv2.resize(rgb, (640, 360)))
    if len(previews) == 4:
        grid = np.vstack([np.hstack(previews[:2]), np.hstack(previews[2:])])
        cv2.imwrite(str(args.output / "visibility-audit.jpg"), grid)


if __name__ == "__main__":
    main()
