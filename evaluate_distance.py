"""Measure car recall by KITTI camera-axis depth on the full validation split."""

import argparse
import csv
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def matched_labels(boxes, predictions):
    matched = np.zeros(len(boxes), dtype=bool)
    if not len(boxes):
        return matched
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    for *coords, score in sorted(predictions, key=lambda row: -row[-1]):
        box = np.asarray(coords)
        overlap = np.maximum(
            np.minimum(boxes[:, 2:], box[2:]) - np.maximum(boxes[:, :2], box[:2]), 0
        ).prod(axis=1)
        union = areas + np.prod(box[2:] - box[:2]) - overlap
        iou = overlap / union
        iou[matched] = -1
        best = int(iou.argmax())
        if iou[best] >= 0.5:
            matched[best] = True
    return matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    images = sorted(args.images.glob("*.png"))
    if not images:
        parser.error("No validation PNGs found.")

    model = YOLO(str(args.weights))
    car_id, = [key for key, name in model.names.items() if name.lower() == "car"]
    bins = ("0–<20 m", "20–<40 m", "40+ m")
    rows = []
    for size in (320, 640):
        totals = np.zeros((3, 2), dtype=int)
        for start in range(0, len(images), 8):
            batch = images[start:start + 8]
            results = model.predict(source=[str(path) for path in batch], imgsz=size,
                                    device="cpu", conf=0.25, classes=[car_id],
                                    verbose=False)
            for path, result in zip(batch, results, strict=True):
                labels = [line.split() for line in
                          (args.labels / (path.stem + ".txt")).read_text().splitlines()
                          if line.startswith("Car ")]
                height, width = result.orig_shape
                boxes = np.asarray([list(map(float, label[4:8])) for label in labels])
                if not len(boxes):
                    continue
                boxes = boxes.clip([0, 0, 0, 0], [width, height, width, height])
                depths = np.asarray([float(label[13]) for label in labels])
                valid = (depths > 0) & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
                sample_bins = np.digitize(depths[valid], [20, 40])
                predictions = np.column_stack((result.boxes.xyxy.cpu().numpy(),
                                               result.boxes.conf.cpu().numpy()))
                matches = matched_labels(boxes[valid], predictions)
                for index in range(3):
                    selected = sample_bins == index
                    totals[index] += [selected.sum(), (selected & matches).sum()]
        for label, (total, matched) in zip(bins, totals):
            rows.append([size, label, total, matched, total - matched,
                         round(100 * matched / total, 2) if total else ""])
        print(size, totals.tolist(), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["input_size", "depth_bin", "ground_truth", "matched",
                         "missed", "recall_pct"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
