"""Compare trusted local SparseDriveV2 exports with front-camera tracks."""
import argparse
import csv
import json
import pickle
from itertools import product
from pathlib import Path

import cv2
import numpy as np


def projected_box(box, lidar_to_camera, intrinsic, image_shape):
    x, y, z, dx, dy, dz, yaw = box[:7]
    c, s = np.cos(yaw), np.sin(yaw)
    offsets = np.array(list(product((-0.5, 0.5), repeat=3))) * [dx, dy, dz]
    corners = offsets @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, z]
    camera = np.column_stack((corners, np.ones(8))) @ lidar_to_camera[:3].T
    if (camera[:, 2] <= 0.1).any():
        return None
    pixels = camera @ intrinsic.T
    pixels = pixels[:, :2] / pixels[:, 2:3]
    h, w = image_shape[:2]
    bounds = np.r_[pixels.min(0), pixels.max(0)].clip(0, [w - 1, h - 1, w - 1, h - 1])
    return bounds if (bounds[2:] > bounds[:2]).all() else None


def iou(a, b):
    intersection = np.maximum(np.minimum(a[2:], b[2:]) -
                              np.maximum(a[:2], b[:2]), 0).prod()
    return intersection / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "scene", "tracks", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.tracks.open() as file:
        tracks = list(csv.DictReader(file))
    with (args.predictions / "route_infos.pkl").open("rb") as file:
        records = {row["token"]: row for row in pickle.load(file)}
    run = json.loads((args.predictions / "run.json").read_text())
    frames = {records[row["token"]]["frame_idx"]: row for row in run["frames"]}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "front-car-matches.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "track_id", "projected_car_candidates", "best_iou",
                         "sparsedrive_score", "overlap_at_iou_0_5"])
        for track in tracks:
            frame = int(track["frame"])
            row = frames[frame]
            sensors = records[row["token"]]["sensors"]
            front = sensors["CAM_FRONT"]
            path = args.scene / "camera" / "rgb_front" / Path(front["data_path"]).name
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            matrix = np.linalg.inv(front["cam2ego"]) @ sensors["LIDAR_TOP"]["lidar2ego"]
            with (args.predictions / Path(row["png"]).with_suffix(".pkl")).open("rb") as prediction:
                pred = pickle.load(prediction)
            original = np.array([float(track[k]) for k in ("x1", "y1", "x2", "y2")])
            candidates = []
            for box, label, score in zip(pred["boxes_3d"], pred["labels_3d"], pred["scores_3d"]):
                if int(label) == 0 and float(score) >= run["threshold"]:
                    bounds = projected_box(np.asarray(box), matrix, front["intrinsic"], image.shape)
                    if bounds is not None:
                        candidates.append((iou(original, bounds), float(score), bounds))
            best = max(candidates, key=lambda item: item[0], default=None)
            writer.writerow([frame, track["track_id"], len(candidates),
                             f"{best[0]:.4f}" if best else "",
                             f"{best[1]:.4f}" if best else "", bool(best and best[0] >= 0.5)])
            for bounds, color in [(original, (255, 170, 30))] + (
                    [(best[2], (45, 230, 90))] if best else []):
                x1, y1, x2, y2 = np.round(bounds).astype(int)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
            note = f"Frame {frame:04d} | Blue: ByteTrack | Green: projected SparseDriveV2"
            if best:
                note += f" | IoU {best[0]:.2f}"
            cv2.putText(image, note, (16, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.78,
                        (255, 255, 255), 2, cv2.LINE_AA)
            if not cv2.imwrite(str(args.output / f"front-match-{frame:04d}.png"), image):
                raise OSError("Unable to save overlay")


if __name__ == "__main__":
    main()
