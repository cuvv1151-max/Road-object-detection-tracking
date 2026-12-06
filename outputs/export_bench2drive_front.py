"""Export independent YOLO predictions and ByteTrack tracks for one route."""

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


def export(images, weights, destination, tracking):
    model = YOLO(str(weights))
    car, = [index for index, name in model.names.items() if name.lower() == "car"]
    columns = ["frame", "confidence", "x1", "y1", "x2", "y2"]
    if tracking:
        columns.append("track_id")
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for image in images:
            options = dict(imgsz=640, conf=0.10, classes=[car], device="cpu", verbose=False)
            if tracking:
                result, = model.track(str(image), persist=True, tracker="bytetrack.yaml", **options)
                if result.boxes.id is None:
                    continue
            else:
                result, = model.predict(str(image), **options)
            boxes = result.boxes
            for index, (box, score) in enumerate(zip(boxes.xyxy.tolist(), boxes.conf.tolist())):
                row = [int(image.stem), score, *box]
                if tracking:
                    row.append(int(boxes.id[index].item()))
                writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    images = sorted((args.scene / "camera/rgb_front").glob("*.jpg"), key=lambda p: int(p.stem))
    frames = [int(p.stem) for p in images]
    if not frames or frames != list(range(len(frames))):
        parser.error("Expected consecutive numbered front-camera JPGs starting at frame zero.")
    args.output.mkdir(parents=True, exist_ok=True)
    export(images, args.weights, args.output / "detections.csv", tracking=False)
    export(images, args.weights, args.output / "tracks.csv", tracking=True)
    print(f"Exported detections and tracks for {len(images)} frames to {args.output}")


if __name__ == "__main__":
    main()
