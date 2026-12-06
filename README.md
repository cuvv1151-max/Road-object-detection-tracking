# Road Object Detection and Tracking with YOLO26n and ByteTrack

This portfolio fine-tunes YOLO26n on KITTI, evaluates ByteTrack across four KITTI Tracking sequences, and compares the front-camera pipeline with the official six-camera SparseDriveV2 Stage 1 checkpoint on three Bench2Drive routes. KITTI and front-camera inference ran on Windows CPU. SparseDriveV2 inference ran on an RTX 3090. Scoring runs on CPU.

## Start here

| Goal | Entry point | Inputs |
| --- | --- | --- |
| Inspect the main results | [KITTI distance-bin counts](kitti_car_recall_by_depth.csv), [KITTI TrackEval results](outputs/kitti-evidence), [Bench2Drive report](outputs/Bench2Drive.md) | Included |
| Recreate the three-route comparison tables | Run the CSV-only command below | Python and included CSVs |
| Run a quick image demo | [detect.py](detect.py) and Windows setup below | One image, pretrained YOLO26n weights |
| Repeat KITTI training and evaluation | [prepare_kitti.py](prepare_kitti.py), [track_kitti.py](track_kitti.py), [evaluate_distance.py](evaluate_distance.py) and the commands below | KITTI Object Detection, KITTI Tracking |
| Recompute Bench2Drive scores or run new inference | [Bench2Drive report](outputs/Bench2Drive.md) and [Stage 1 GPU setup](outputs/sparsedrive-stage1/README.md) | Extracted route, checkpoint and upstream config as applicable |

From the repository root, rebuild the common-front counts and first-match tables without model weights:

```powershell
python outputs/compare_bench2drive_routes.py outputs/bench2drive-baseline/front-full outputs/bench2drive-parking-cutin outputs/bench2drive-junction-flow
```

The repository includes tabular results and selected figures. Download raw datasets and checkpoints separately. The [experimental folder](outputs/experimental) contains the synthetic camera projection check and DA3-Small scripts. The DA3 integration was tested with synthetic depth. Real DA3 model output is pending and is excluded from reported metrics.

## Setup on Windows

Use Python 3.13. Run these commands from the repository root.

```powershell
python -m venv work/.venv
.\work\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.\work\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\work\.venv\Scripts\python.exe -m pip install "git+https://github.com/JonathonLuiten/TrackEval.git"
.\work\.venv\Scripts\python.exe .\detect.py path/to/your-image.jpg
```

The image demo downloads YOLO26n weights on first use. For training, put the pretrained checkpoint at `work/yolo26n.pt`. Obtain [KITTI Object Detection](https://www.cvlibs.net/datasets/kitti/eval_object.php) and [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) separately.

## Multi-camera extension

See the [Bench2Drive evaluation report](outputs/Bench2Drive.md) for three routes, same-vehicle overlays, and the first-match timeline.

## Detection

Converted KITTI boxes for Car, Pedestrian, and Cyclist to YOLO format. A seeded split (42) yielded 6,000 training and 1,481 validation images. At 320 pixels, validation mAP50–95 increased from 16.0% after one epoch to 29.0% after ten epochs.

| Input size | mAP50 | mAP50–95 | Cyclist AP50 | CPU inference per image |
| --- | ---: | ---: | ---: | ---: |
| 320 | 52.0% | 29.0% | 29.8% | 3.6 ms |
| 640 | 60.8% | 34.6% | 40.5% | 8.0 ms |

Both input sizes used the same ten-epoch checkpoint and validation set. Cyclist remained the lowest-AP50 class. The 320 timing comes from the saved validation log. At 640, the first run recorded 6.8 ms/image in terminal output preserved in chat, and the local verification run recorded 8.0 ms/image as shown in the table. Both 640 runs used CPU, batch size 4, and zero workers, and matched on the reported overall and Cyclist accuracy metrics. The first run has no local log file. These timings are individual CPU measurements.

### Car recall by annotated depth

Evaluated all 1,481 validation images using the same ten-epoch checkpoint. Depth bins use the ground-truth KITTI camera-axis Z coordinate. Predictions were filtered at confidence ≥ 0.25 and matched greedily by confidence to distinct Car annotations at 2D IoU ≥ 0.50. This is a project-specific recall measurement at one operating point.

| Annotated depth | Cars | Recall at 320 | Recall at 640 |
| --- | ---: | ---: | ---: |
| 0–<20 m | 2,048 | 89.94% | 79.49% |
| 20–<40 m | 2,272 | 72.05% | 84.38% |
| 40+ m | 1,290 | 43.41% | 76.74% |

At 640, recall rose by 33.33 percentage points at 40+ m and fell by 10.45 points below 20 m. These results hold at the shared confidence threshold. A threshold sweep would test whether the near-range trade-off persists at comparable precision.

Raw counts are in [kitti_car_recall_by_depth.csv](kitti_car_recall_by_depth.csv). Run this from the repository root after preparing KITTI and training the checkpoint:

```powershell
.\work\.venv\Scripts\python.exe .\evaluate_distance.py --images work/datasets/kitti_yolo/images/val --labels work/datasets/training/label_2 --weights runs/road/kitti_cpu_10epochs/weights/best.pt --output kitti_car_recall_by_depth.csv
```

## Tracking

### Four-sequence resolution comparison

We evaluated Car tracking on KITTI training sequences 0000, 0003, 0012, and 0014 (482 frames). We retained the original sequence and added the three shortest remaining sequences with Car annotations. The checkpoint, ByteTrack settings, confidence threshold, and CPU were held fixed. TrackEval computed the combined scores across sequences.

| Sequence | HOTA 320 | HOTA 640 | IDF1 320 | IDF1 640 | ID switches 320 / 640 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0000 | 54.98 | 62.29 | 69.19 | 76.74 | 4 / 3 |
| 0003 | 55.49 | 63.79 | 69.72 | 78.15 | 3 / 3 |
| 0012 | 35.80 | 68.23 | 51.81 | 90.77 | 0 / 1 |
| 0014 | 46.09 | 48.00 | 61.25 | 65.95 | 5 / 9 |
| Combined | 50.24 | 59.03 | 64.66 | 75.51 | 12 / 16 |

At 640, combined detection accuracy (DetA) rose from 41.52 to 54.43, while association accuracy (AssA) rose from 61.26 to 64.53. False negatives fell from 481 to 323. ID switches increased from 12 to 16. On sequence 0014, AssA fell from 56.33 to 54.48 despite the HOTA improvement. These results describe a subset of the KITTI training sequences. Independence from the detection training split has not been verified.

To regenerate predictions, run `track_kitti.py --sequence SEQUENCE` for each sequence. For combined scoring, place all four exports under each tracker's `data` directory and list all four sequence lengths in the same TrackEval KITTI seqmap.

### Original single-sequence run

The same checkpoint and ByteTrack settings were used at both input sizes across all 154 frames. TrackEval applied KITTI's Car evaluation rules.

| Input size | HOTA | IDF1 | ID switches | CPU export speed, two runs |
| --- | ---: | ---: | ---: | ---: |
| 320 | 54.977 | 69.192 | 4 | 58.40 / 56.21 frames/s |
| 640 | 62.293 | 76.739 | 3 | 20.20 / 28.45 frames/s |

At 640, HOTA increased by 7.32 points, IDF1 increased by 7.55 points, and false negatives fell from 63 to 36. Export speed includes frame loading, detection, association, and text output. These results cover a single training sequence. Sequence independence from the detection training data has not been verified.

## Reproduce the tracking comparison

From the project root, place the KITTI Tracking left-camera frames in `work/datasets/kitti_tracking/training/image_02/0000` and labels at `work/datasets/kitti_tracking/training/label_02/0000.txt`. Place the ten-epoch checkpoint at `runs/road/kitti_cpu_10epochs/weights/best.pt`. With Ultralytics, ByteTrack dependencies, and TrackEval installed in the project environment, run:

```powershell
.\work\.venv\Scripts\python.exe .\track_kitti.py --evaluate
```

Use `--evaluate-only` to score existing exports. Each tracker directory under `runs/road/kitti_tracking/0000/trackers` contains a `car_summary.txt`.

## Reproduce detection training and validation

Place the KITTI Object Detection training files under `work/datasets/training/image_2` and `work/datasets/training/label_2`. Put the pretrained YOLO26n weights at `work/yolo26n.pt`. Run the following from the project root with Ultralytics 8.4.225 and CPU PyTorch installed.

```powershell
.\work\.venv\Scripts\python.exe .\prepare_kitti.py
$yolo = ".\work\.venv\Scripts\yolo.exe"
$data = "work/datasets/kitti_yolo/kitti.yaml"
$project = Join-Path $PWD "runs/road"
& $yolo detect train model=work/yolo26n.pt data=$data epochs=1 imgsz=320 batch=4 workers=0 seed=42 device=cpu project=$project name=kitti_cpu_1epoch
& $yolo detect train model=work/yolo26n.pt data=$data epochs=10 imgsz=320 batch=4 workers=0 seed=42 device=cpu project=$project name=kitti_cpu_10epochs
foreach ($size in 320,640) {
    & $yolo detect val model=runs/road/kitti_cpu_10epochs/weights/best.pt data=$data imgsz=$size batch=4 workers=0 device=cpu project=$project name="kitti_val_$size"
}
```

Training settings and epoch metrics are stored in `args.yaml` and `results.csv` in each training run directory. The validation logs are at `work/kitti_val_320_log.txt` and `work/kitti_val_640_verified.txt`. Detection latency measures inference per image. Tracking export throughput is measured separately.




Training settings and epoch metrics are stored in `args.yaml` and `results.csv` in each training run directory. The validation logs are at `work/kitti_val_320_log.txt` and `work/kitti_val_640_verified.txt`. Detection latency measures inference per image. Tracking export throughput is measured separately.

