"""Compare front-camera tracks with Bench2Drive ground truth on CPU."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def transform(points, matrix):
    return np.column_stack((points, np.ones(len(points)))) @ np.asarray(matrix).T


def polygon(image, points, color):
    hull = cv2.convexHull(np.round(points).astype(np.int32))
    cv2.polylines(image, [hull], True, color, 2, cv2.LINE_AA)


def ground_truth(image, annotation):
    front = annotation["sensors"]["CAM_FRONT"]
    intrinsics = np.asarray(front["intrinsic"])
    actors = annotation["bounding_boxes"]
    ego = next(actor for actor in actors if actor["class"] == "ego_vehicle")
    bev = np.full_like(image, (28, 22, 16))
    origin = np.array([image.shape[1] / 2, image.shape[0] * 0.75])
    scale = image.shape[0] / 80
    cv2.circle(bev, tuple(origin.astype(int)), 5, (255, 255, 255), -1)
    for actor in actors:
        if actor["class"] != "vehicle" or "world_cord" not in actor:
            continue
        corners = np.asarray(actor["world_cord"], dtype=float)
        if corners.shape != (8, 3) or not np.isfinite(corners).all():
            raise ValueError(f"Invalid world corners for actor {actor.get('id')}")
        local = transform(corners, ego["world2ego"])
        polygon(bev, origin + scale * local[:, [1, 0]] * [1, -1], (80, 215, 255))
        camera = transform(corners, front["world2cam"])
        # CARLA camera axes (forward, right, up) to optical (right, down, forward).
        optical = camera[:, [1, 2, 0]] * [1, -1, 1]
        if np.all(optical[:, 2] > 0.1):
            pixels = optical @ intrinsics.T
            polygon(image, pixels[:, :2] / pixels[:, 2:3], (80, 215, 255))
    return bev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="Extracted route folder")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("runs/road/bench2drive_cpu"))
    args = parser.parse_args()
    frames = sorted((args.scene / "anno").glob("*.json.gz"), key=lambda p: int(p.name.split(".")[0]))
    if args.frames < 1 or not frames:
        parser.error("Provide an extracted route with anno/*.json.gz and a positive frame limit.")
    frame_dir = args.scene / "camera" / "rgb_front"
    images = {int(p.stem): p for p in frame_dir.iterdir()
              if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.stem.isdecimal()}
    selected = [(int(path.name.split(".")[0]), path) for path in frames[:args.frames]]
    if any(frame not in images for frame, _ in selected):
        parser.error("A selected annotation has no matching front-camera image.")

    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))
    car_id, = [i for i, name in model.names.items() if name.lower() == "car"]
    with (args.output / "tracks.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "track_id", "x1", "y1", "x2", "y2", "confidence"])
        for frame, path in selected:
            with gzip.open(path, "rt", encoding="utf-8") as annotation:
                data = json.load(annotation)
            result, = model.track(str(images[frame]), persist=True, tracker="bytetrack.yaml",
                                  imgsz=640, conf=0.1, classes=[car_id], device="cpu",
                                  verbose=False)
            front = result.orig_img.copy()
            bev = ground_truth(front, data)
            if result.boxes.id is not None:
                for ident, box, score in zip(result.boxes.id.int().tolist(),
                                             result.boxes.xyxy.tolist(),
                                             result.boxes.conf.tolist()):
                    writer.writerow([frame, ident, *box, score])
            panels = [result.plot(), front, bev]
            for panel, label in zip(panels, ["YOLO + ByteTrack", "Reprojected GT hulls", "GT BEV | ego at dot"]):
                cv2.putText(panel, f"{frame} | {label}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (255, 255, 255), 2)
            if not cv2.imwrite(str(args.output / f"{frame:06d}.png"), np.hstack(panels)):
                raise OSError(f"Could not write frame {frame}")
    print(f"Processed {len(selected)} frames: {args.output}")


if __name__ == "__main__":
    main()
