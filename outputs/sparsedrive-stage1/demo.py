"""Run the official B2D Stage 1 detector on a few frames from one validation clip."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mmcv
import numpy as np
import torch
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint, wrap_fp16_model
from mmdet.datasets import build_dataset
from mmdet.models import build_detector

import projects.mmdet3d_plugin  # Register upstream modules.


def camera_paths(info):
    return [(name, cam["data_path"]) for name, cam in info["sensors"].items()
            if name.startswith("CAM")]


def render(info, data_root, prediction, cfg, threshold, path):
    figure, axes = plt.subplots(3, 3, figsize=(14, 12), constrained_layout=True)
    for axis, (name, image) in zip(axes[:2].flat, camera_paths(info)):
        axis.imshow(plt.imread(data_root / image))
        axis.set_title(name)
        axis.axis("off")
    grid = axes[2, 0].get_subplotspec().get_gridspec()
    for axis in axes[2]:
        axis.remove()
    bev = figure.add_subplot(grid[2, :])
    for line, score in zip(prediction["vectors"], prediction["scores"]):
        if score >= threshold:
            bev.plot(line[:, 0], line[:, 1], color="slategray", linewidth=1)
    mask = prediction["scores_3d"] >= threshold
    unit_box = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5], [-.5, -.5]])
    for box, label in zip(prediction["boxes_3d"][mask].numpy(),
                          prediction["labels_3d"][mask].tolist()):
        x, y, _, dx, dy, _, yaw = box[:7]
        c, s = np.cos(yaw), np.sin(yaw)
        outline = (unit_box * [dx, dy]) @ np.array([[c, s], [-s, c]]) + [x, y]
        bev.plot(*outline.T, color="tab:blue", linewidth=1)
        bev.text(x, y, cfg.class_names[label], fontsize=7)
    bev.scatter(0, 0, marker="+", color="black")
    bev.set(xlim=(-45, 45), ylim=(-45, 45), aspect="equal",
            xlabel="LiDAR frame x (m)", ylabel="LiDAR frame y (m)",
            title=f"Stage 1 predictions | 3D box footprints and map vectors | score ≥ {threshold}")
    bev.grid(alpha=.2)
    figure.suptitle(str(info["token"]))
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return int(mask.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", required=True, help="Clip folder basename")
    parser.add_argument("--start-frame", type=int, default=0, help="First original frame number")
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=.25)
    parser.add_argument("--data-root", type=Path, default=Path("data/bench2drive"))
    parser.add_argument("--infos", type=Path, default=Path("data/infos/b2d_infos_val.pkl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("ckpt/sparsedrive_small_b2d_stage1.pth"))
    parser.add_argument("--output", type=Path, default=Path("demo-results"))
    args = parser.parse_args()
    if args.frames < 1 or args.stride < 1 or not 0 <= args.threshold <= 1:
        parser.error("Use positive frames and stride, and a threshold in [0, 1].")

    cfg = mmcv.Config.fromfile("projects/configs/sparsedrive_stage1.py")
    records = [row for row in mmcv.load(str(args.infos))
               if Path(row["folder"]).name == args.route]
    if not records:
        raise SystemExit(f"Route {args.route} is absent from {args.infos}.")
    records.sort(key=lambda row: row["frame_idx"])
    start = next((i for i, row in enumerate(records)
                  if row["frame_idx"] == args.start_frame), None)
    if start is None:
        parser.error(f"Frame {args.start_frame} is absent from the route.")
    indices = list(range(start, len(records), args.stride))[:args.frames]
    if len(indices) != args.frames:
        parser.error("The route has fewer frames than requested from the selected start.")
    for index in indices:
        cameras = camera_paths(records[index])
        if len(cameras) != 6:
            raise SystemExit(f"Expected six cameras, found {len(cameras)}.")
        for _, image in cameras:
            if not (args.data_root / image).is_file():
                raise SystemExit(f"Missing image: {args.data_root / image}")

    args.output.mkdir(parents=True, exist_ok=True)
    subset = args.output / "route_infos.pkl"
    # Keep neighboring records for the upstream dataset's ego metadata construction.
    mmcv.dump(records, str(subset))
    cfg.data.test.update(ann_file=str(subset), data_root=str(args.data_root))
    dataset = build_dataset(cfg.data.test)
    cfg.model.train_cfg = None
    cfg.model.img_backbone.pretrained = None
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16"):
        wrap_fp16_model(model)
    load_checkpoint(model, str(args.checkpoint), map_location="cpu", strict=True)
    model.cuda().eval()

    frames = []
    for index in indices:
        batch = scatter(collate([dataset[index]], samples_per_gpu=1), [0])[0]
        with torch.inference_mode():
            prediction = model(return_loss=False, rescale=True, **batch)[0]["img_bbox"]
        name = f"frame-{index:04d}"
        mmcv.dump(prediction, str(args.output / f"{name}.pkl"))
        count = render(records[index], args.data_root, prediction, cfg, args.threshold,
                       args.output / f"{name}.png")
        frames.append(dict(token=records[index]["token"], png=f"{name}.png",
                           boxes_above_threshold=count))
    sha = hashlib.sha256()
    with args.checkpoint.open("rb") as checkpoint:
        for block in iter(lambda: checkpoint.read(8 * 1024 * 1024), b""):
            sha.update(block)
    run = dict(route=args.route, checkpoint=args.checkpoint.name,
               checkpoint_sha256=sha.hexdigest(), gpu=torch.cuda.get_device_name(),
               torch=torch.__version__, mmcv=mmcv.__version__,
               threshold=args.threshold, frames=frames)
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
