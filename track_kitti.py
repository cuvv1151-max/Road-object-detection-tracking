"""Export and optionally evaluate one KITTI Tracking sequence."""

import argparse
import shutil
from pathlib import Path
from time import perf_counter


def export_tracks(frames, weights, size, destination):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    car_id, = [i for i, name in model.names.items() if name.lower() == "car"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    start = perf_counter()
    rows = 0
    with temporary.open("w", encoding="ascii") as output:
        for frame, image in enumerate(frames):
            result, = model.track(
                source=str(image), persist=True, tracker="bytetrack.yaml",
                classes=[car_id], imgsz=size, conf=0.1, device="cpu", verbose=False,
            )
            boxes = result.boxes
            if boxes.id is None:
                continue
            for track_id, box, score in zip(
                boxes.id.int().tolist(), boxes.xyxy.tolist(), boxes.conf.tolist()
            ):
                coords = " ".join(f"{value:.4f}" for value in box)
                output.write(
                    f"{frame} {track_id} Car -1 -1 -10 {coords} "
                    f"-1 -1 -1 -1000 -1000 -1000 -10 {score:.6f}\n"
                )
                rows += 1
    temporary.replace(destination)
    elapsed = perf_counter() - start
    print(f"{size}: {len(frames)} frames, {rows} rows, {elapsed:.2f}s, "
          f"{len(frames) / elapsed:.2f} frames/s -> {destination}")


def evaluate(labels, sequence, frame_count, root, trackers):
    import numpy as np
    import trackeval

    # Older TrackEval releases use aliases removed in newer NumPy versions.
    for name, scalar_type in {"float": float, "int": int, "bool": bool}.items():
        if name not in vars(np):
            setattr(np, name, scalar_type)

    gt = root / "gt"
    (gt / "label_02").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(labels, gt / "label_02" / labels.name)
    (gt / "evaluate_tracking.seqmap.training").write_text(
        f"{sequence} empty 0 {frame_count}\n", encoding="ascii"
    )
    dataset = trackeval.datasets.Kitti2DBox({
        "GT_FOLDER": str(gt),
        "TRACKERS_FOLDER": str(root / "trackers"),
        "TRACKERS_TO_EVAL": trackers,
        "CLASSES_TO_EVAL": ["car"],
    })
    evaluator = trackeval.Evaluator({"PLOT_CURVES": False})
    evaluator.evaluate([dataset], [
        trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(),
        trackeval.metrics.Identity(),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=Path(
        "work/datasets/kitti_tracking/training"
    ))
    parser.add_argument("--sequence", default="0000")
    parser.add_argument("--weights", type=Path, default=Path(
        "runs/road/kitti_cpu_10epochs/weights/best.pt"
    ))
    parser.add_argument("--output", type=Path, default=Path("runs/road/kitti_tracking"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 320])
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Score existing exports without rerunning tracking")
    args = parser.parse_args()
    frame_dir = args.training / "image_02" / args.sequence
    frames = sorted(frame_dir.glob("*.png"))
    labels = args.training / "label_02" / f"{args.sequence}.txt"
    if not frames or not labels.is_file() or not args.weights.is_file():
        parser.error(f"Expected frames in {frame_dir}, labels at {labels}, "
                     f"and weights at {args.weights}")
    if any(path.stem != f"{index:06d}" for index, path in enumerate(frames)):
        parser.error("Expected consecutive six-digit frame names starting at 000000.png")
    label_frames = [int(line.split()[0]) for line in labels.read_text().splitlines()
                    if line.strip()]
    if not label_frames or min(label_frames) < 0 or max(label_frames) >= len(frames):
        parser.error("Label frame numbers do not match the image sequence")
    if args.evaluate or args.evaluate_only:
        try:
            import trackeval  # noqa: F401
        except ImportError as error:
            parser.error(f"TrackEval could not be imported: {error}")

    root = args.output / args.sequence
    trackers = [f"bytetrack_{size}" for size in args.sizes]
    if not args.evaluate_only:
        for size, name in zip(args.sizes, trackers):
            export_tracks(frames, args.weights, size,
                          root / "trackers" / name / "data" / labels.name)
    if args.evaluate or args.evaluate_only:
        evaluate(labels, args.sequence, len(frames), root, trackers)


if __name__ == "__main__":
    main()
