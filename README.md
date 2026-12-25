# Road object detection, tracking and INT8 deployment

[![CI](https://github.com/cuvv1151-max/Road-object-detection-tracking/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cuvv1151-max/Road-object-detection-tracking/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)](requirements.txt)

[中文](README.zh-CN.md) · [KITTI report](kitti_v2/report.md) (Chinese) · [Plan written before training](kitti_v2/plan.md) (Chinese) · [One camera against six](outputs/Bench2Drive.md) · [First round, corrected](outputs/kitti-evidence/README.md)

A YOLO26n detector trained on KITTI, ByteTrack on top of it, and the same network in 8-bit integers for three CPU runtimes. The limits for accuracy and speed were committed before any training. A second part compares this single front camera with a six-camera model on simulated routes. Training, tracking and timing ran on a laptop processor; only the six-camera model needed a GPU.

![Speed-up and loss of accuracy of INT8 against FP32 in OpenVINO, TFLite and ONNX Runtime, with 95% intervals and the limits set beforehand](kitti_v2/figures/int8.png)

*INT8 against FP32, 95% intervals.* OpenVINO and TFLite meet both limits. ONNX Runtime meets neither, so its INT8 model is not used.

## Results

| Question | Result | Rule set beforehand |
|---|---|---|
| Does INT8 keep the accuracy? | OpenVINO **−0.38** points of mAP50–95 (−0.69 to −0.09), TFLite **−0.50** (−0.71 to −0.21), ONNX Runtime −0.66 (−1.29 to −0.27) | Lower bound above −1: holds for OpenVINO and TFLite |
| Is INT8 faster? | OpenVINO **5.6 → 3.0 ms** per image, TFLite **12.0 → 6.4 ms**, ONNX Runtime 5.5 → 4.7 ms | Lower bound of the speed-up above 1.3 times: holds for OpenVINO and TFLite |
| Does tracking survive INT8? | HOTA **61.3 → 61.0** on seven videos not seen in training | Descriptive |
| Does a random split of KITTI inflate the score? | **Yes, by 3.8 points** of mAP50–95 (2.2 to 4.8), three seeds, same 1,888 images | Lower bound above 0: holds |
| Does a larger input help? | 320 → 640 pixels: mAP50–95 **21.5 → 26.7**, tracking HOTA **44.1 → 58.3** | Descriptive |
| What do six cameras add to one? | At a junction, the six-camera model finds one car **55 frames** before it enters the front image | Descriptive ([report](outputs/Bench2Drive.md)) |

> **Correction, December 2026.** This page used to report mAP50–95 of 34.6% and HOTA of 59.03. Those scores came from a random split that put neighbouring video frames on both sides, and from tracking videos that overlap the training images. They are kept in the [first round](outputs/kitti-evidence/README.md) with a warning and should not be quoted.

A separate project fine-tunes the segmentation version of this network for night driving: [vehicles found at night 50.4% → 57.1%](https://github.com/cuvv1151-max/ego-trajectory-prediction/blob/main/v6/report.md) on 81 unseen nuImages scenes. The gain missed its own limit of +5 points at the lower bound (+4.6), so that model was not adopted.

## The detector

Trained for 30 epochs on the standard KITTI split (3,712 images from 96 recordings) and scored on 3,769 images from 45 other recordings, with an input of 192 × 640 pixels.

| Class | AP50 | AP50–95 | KITTI's own AP: easy / moderate / hard |
|---|---:|---:|---:|
| Car | 86.8 | 60.5 | 96.04 / 85.43 / 79.85 |
| Pedestrian | 51.3 | 25.3 | 66.49 / 58.36 / 52.73 |
| Cyclist | 23.4 | 10.9 | 40.24 / 24.92 / 24.68 |
| Mean | **53.8** | **32.2** | |

## INT8 on a laptop processor

| Model | Size | Network | With resizing and clean-up | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|
| PyTorch | | 12.9 ms | 14.7 ms | 53.8 | 32.2 |
| OpenVINO FP32 | 9.9 MB | 5.6 ms | 7.0 ms | 53.8 | 32.2 |
| **OpenVINO INT8** | 3.2 MB | **3.0 ms** | 4.4 ms | 53.5 | 31.9 |
| TFLite FP32 | 9.8 MB | 12.0 ms | 13.8 ms | 53.8 | 32.2 |
| **TFLite INT8** | 2.9 MB | **6.4 ms** | 8.0 ms | 53.2 | 31.7 |
| ONNX Runtime FP32 | 9.7 MB | 5.5 ms | 7.0 ms | 53.8 | 32.2 |
| ONNX Runtime INT8 | 3.0 MB | 4.7 ms | 6.2 ms | 53.1 | 31.6 |

Core Ultra 7 255H, four threads, median of ten rounds in random order. INT8 is not faster by itself: the default ONNX recipe of Ultralytics took 14.5 ms, 2.6 times as long as FP32. The [report](kitti_v2/report.md#4-int8-量化) lists all variants, and the integrated GPU and NPU.

## Why the first scores were too high

![A random split adds 3.8 points of mAP50–95; a larger input still helps; INT8 keeps the tracking score](kitti_v2/figures/split.png)

KITTI images are frames of 141 recordings, ten per second. In the old random split, 83.5% of the validation images had a training image within 0.3 seconds. Left: the same recipe, the same number of training images and the same scored images, once with such neighbours and once without. Middle and right: the earlier conclusion that a larger input helps still holds on clean data.

## One camera against six

The front-camera pipeline and the official six-camera SparseDriveV2 checkpoint ran on 672 frames of three simulated Bench2Drive routes. The counts below cover cars whose boxes project into the front image. The two models are matched by different rules (2D overlap and 3D distance), so the counts show coverage and are no ranking.

| Route | Cars | Both found | Six cameras only | Front camera only | Neither |
|---|---:|---:|---:|---:|---:|
| AccidentTwoWays (night) | 1,386 | 92 | 754 | 1 | 539 |
| ParkingCutIn | 933 | 348 | 133 | 20 | 432 |
| Junction with traffic flow | 603 | 215 | 123 | 74 | 191 |

![Vehicle 7755 at the first six-camera match, when it enters the front image, and at the first front-camera match](outputs/bench2drive-junction-flow/junction-7755-timeline.jpg)

The front camera used the first-round checkpoint. No Bench2Drive frame was used in training, so the leak does not touch these counts.

## Run it

Python 3.13 on Windows; the export needs Linux. Get [KITTI Object Detection](https://www.cvlibs.net/datasets/kitti/eval_object.php) and [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) separately.

```powershell
python -m venv work/.venv
.\work\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.\work\.venv\Scripts\python.exe -m pip install -r requirements.txt "git+https://github.com/JonathonLuiten/TrackEval.git"
.\work\.venv\Scripts\python.exe detect.py path/to/your-image.jpg      # a quick look with the pretrained model
.\work\.venv\Scripts\python.exe -m unittest discover -s kitti_v2 -t .
```

The steps of the second round, from the data to the figures, are at the end of the [report](kitti_v2/report.md#7-文件和重做). This rebuilds the table above without any model or image:

```powershell
python outputs/compare_bench2drive_routes.py outputs/bench2drive-baseline/front-full outputs/bench2drive-parking-cutin outputs/bench2drive-junction-flow
```

## Limits

- One trained detector (one seed) went through INT8, and all times come from one computer. Phones and embedded boards were not tested.
- KITTI shows four days in one city in daylight. The split keeps recordings apart, not days or places.
- The seven tracking videos belong to the detection test set, so the two are not independent evidence.
- KITTI allows non-commercial use only. Images, weights and exported models are not in this repository.
- The scripts for DA3-Small depth in the [experimental folder](outputs/experimental) were only tried on synthetic depth and give no reported result.
