"""Compare full-box and central-box depth samples on one road image."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def median_depth(region):
    valid = region[np.isfinite(region) & (region > 0)]
    return float(np.median(valid)) if valid.size else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/road/depth_demo"))
    parser.add_argument("--depth-map", type=Path,
                        help="Optional precomputed NPY aligned to the original image")
    parser.add_argument("--checkpoint", default="depth-anything/DA3-SMALL")
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Cannot read image: {args.image}")

    if args.depth_map:
        depth = np.load(args.depth_map, allow_pickle=False)
        if depth.shape != image.shape[:2]:
            parser.error("The supplied depth map must match the image height and width.")
    else:
        try:
            from depth_anything_3.api import DepthAnything3
        except ModuleNotFoundError as error:
            parser.error(f"DA3 or one of its dependencies is unavailable: {error}")
        model = DepthAnything3.from_pretrained(args.checkpoint).to(device="cpu").eval()
        prediction = model.inference([str(args.image)])
        depth = prediction.depth[0]
        # Detect on DA3's processed view so cropping and resizing remain aligned.
        image = cv2.cvtColor(prediction.processed_images[0], cv2.COLOR_RGB2BGR)
        if depth.shape != image.shape[:2]:
            parser.error("DA3's processed image and depth dimensions differ.")

    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        parser.error("The depth map contains no positive finite samples.")
    low, high = np.percentile(depth[valid], [2, 98])
    scaled = np.zeros(depth.shape, dtype=np.uint8)
    if high > low:
        scaled[valid] = np.clip((depth[valid] - low) / (high - low) * 255, 0, 255)
    heat = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    heat[~valid] = 0

    model = YOLO(str(args.weights))
    car_id, = [index for index, name in model.names.items() if name.lower() == "car"]
    result, = model.predict(image, imgsz=640, device="cpu", classes=[car_id],
                            conf=0.25, verbose=False)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cars.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["car", "x1", "y1", "x2", "y2", "confidence",
                         "full_box_depth", "central_box_depth"])
        for index, (box, confidence) in enumerate(
            zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()), start=1
        ):
            x1, y1, x2, y2 = map(round, box)
            dx, dy = (x2 - x1) // 4, (y2 - y1) // 4
            central = (x1 + dx, y1 + dy, x2 - dx, y2 - dy)
            cx1, cy1, cx2, cy2 = central
            writer.writerow([index, x1, y1, x2, y2, confidence,
                             median_depth(depth[y1:y2, x1:x2]),
                             median_depth(depth[cy1:cy2, cx1:cx2])])
            for panel in (image, heat):
                cv2.rectangle(panel, (x1, y1), (x2, y2), (255, 255, 255), 2)
                cv2.putText(panel, str(index), (x1, max(14, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.rectangle(heat, (cx1, cy1), (cx2, cy2), (0, 255, 0), 2)

    np.save(args.output / "depth.npy", depth)
    if not cv2.imwrite(str(args.output / "comparison.png"), np.hstack((image, heat))):
        raise OSError(f"Could not write the comparison image to {args.output}")
    print(f"{len(result.boxes)} car detections. Relative-depth outputs: {args.output}")


if __name__ == "__main__":
    main()
