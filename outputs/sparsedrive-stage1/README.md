# Six-Camera Perception with SparseDriveV2

This portfolio project wraps the official Bench2Drive Stage 1 checkpoint for a small offline perception demo. It reads six synchronized cameras from one CARLA-recorded validation clip and renders the model's 3D box footprints and vector map in a shared bird's-eye view. Compared with my YOLO26n + ByteTrack KITTI project, this demo adds calibrated multi-view fusion, metric 3D localization, and local map geometry alongside image-space road detection and tracking.

**Status:** CUDA compilation, Stage 1 checkpoint loading, and inference were verified on an AutoDL RTX 3090 with CUDA Toolkit 11.8, Python 3.8, PyTorch 2.0.1+cu118, and MMCV Full 1.7.2. The three completed route evaluations are linked from the repository overview. Any calibration perturbation described below is a proposed experiment.

## Reproduce on Linux

Use an NVIDIA CUDA 11.8 **development** environment with a working driver, nvcc, C++ compiler and Conda. A single 16–24 GB GPU is a starting allocation for batch size one. Peak VRAM is pending measurement. T4 or A10 are candidate cloud GPUs. The setup targets Python 3.8, PyTorch 2.0.1+cu118, torchvision 0.15.2+cu118, MMDetection 2.28.2 and NumPy 1.23.5. It uses MMCV Full 1.7.2 because the cu118/PyTorch 2.0 wheel listing offers 1.7.2 for Python 3.8. The upstream requirements specify 1.7.1. The run exports resolved package versions. The full checkpoint supplies the backbone parameters via strict loading.

Upload `demo.py` and `run-cloud.sh` into the same directory, then run there:

```bash
conda create -n sparsedrive-portfolio python=3.8 -y
conda activate sparsedrive-portfolio
FRAMES=3 bash run-cloud.sh
```

Use `FRAMES=1` for a one-frame smoke test. The default output root is `$PWD/sparsedrive-portfolio`. The launcher fetches these exact files:

| File | Destination relative to the default output root |
|---|---|
| `sparsedrive_small_b2d_stage1.pth` | `upstream/ckpt/` |
| `b2d_infos_val.pkl` | `upstream/data/infos/` |
| `kmeans_det_900.npy`, `kmeans_map_100.npy` | `upstream/data/kmeans/` |
| `AccidentTwoWays_Town12_Route1115_Weather23.tar.gz` | `downloads/` |

The expected dataset layout is `upstream/data/bench2drive/v1/<clip>/camera/rgb_*/`. Public asset pages are linked below. If a cloud service requires login, sign in to that service first. If shell downloads fail, use the linked file pages to download and upload the files to the destinations above, then rerun the same command.

A successful run writes frame PNGs, raw prediction PKLs, `run.json` with frame tokens and checkpoint SHA-256, and `pip-freeze.txt` under `results/`. Each PNG pairs the six raw input views with a LiDAR-coordinate BEV of predicted box footprints and map polylines. The display applies a score threshold of 0.25 to each head. The upstream model uses temporal instance memory, so the selected frames run in chronological order.

## Calibration and fusion

The dataset projects a shared 3D point using the camera intrinsic matrix and the rigid transform from LiDAR coordinates to that camera. In homogeneous coordinates the projection is `K [T_cam<-ego T_ego<-lidar] X_lidar`, followed by division by depth. Resize and crop also update the projection. For example, a point at camera coordinates (2, 0, 10) m with focal lengths 800 px and principal point (800, 450) lands at (960, 450) px. A half-size resize and crop origin (48, 33) puts it at (432, 192) in the processed image. These are illustrative calibration numbers. The deformable aggregation module samples features near projected 3D query points across the calibrated views and feature scales.

A follow-up experiment after the baseline succeeds is to shift the front-camera principal point by +20 pixels in its processed-image coordinates while holding the weights, input images, frame tokens and threshold fixed. Reset temporal state between runs. Compare box counts and same-class box center displacement with a fixed matching radius and show paired BEVs. This tests sensitivity to calibration on the chosen clip.

## Sources

- [SparseDriveV2 paper](https://arxiv.org/html/2603.29163v1)
- [Pinned Bench2Drive Stage 1 config](https://github.com/swc-17/SparseDriveV2/blob/e42ea59dd4946238dc65097495a9aa0708121fae/projects/configs/sparsedrive_stage1.py)
- [Official Bench2Drive quick start](https://github.com/swc-17/SparseDriveV2/blob/bench2drive/docs/quick_start.md)
- [Author checkpoint, validation metadata and anchors](https://huggingface.co/wenchaosun/SparseDriveV2/tree/main)
- [Bench2Drive validation split](https://github.com/Thinklab-SJTU/Bench2DriveZoo/blob/uniad/vad/data/splits/bench2drive_base_train_val_split.json)
- [Pinned scene archive](https://huggingface.co/datasets/rethinklab/Bench2Drive/blob/feff54d7b41d5afc81e75ddfd3239daab7c4c795/AccidentTwoWays_Town12_Route1115_Weather23.tar.gz)
- [MMCV CUDA 11.8 / PyTorch 2.0 wheel index](https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html)
