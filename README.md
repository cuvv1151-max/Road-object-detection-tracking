# Road Object Detection and Tracking with YOLO26n and ByteTrack

Fine-tuned YOLO26n on KITTI Object Detection and evaluated ByteTrack on the Car class in KITTI Tracking training sequence 0000. Experiments ran on Windows with CPU PyTorch.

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

## Detection

Converted KITTI boxes for Car, Pedestrian, and Cyclist to YOLO format. A seeded split (42) yielded 6,000 training and 1,481 validation images. At 320 pixels, validation mAP50–95 increased from 16.0% after one epoch to 29.0% after ten epochs.

| Input size | mAP50 | mAP50–95 | Cyclist AP50 | CPU inference per image |
| --- | ---: | ---: | ---: | ---: |
| 320 | 52.0% | 29.0% | 29.8% | 3.6 ms |
| 640 | 60.8% | 34.6% | 40.5% | 8.0 ms |

Both input sizes used the same ten-epoch checkpoint and validation set. Cyclist remained the lowest-AP50 class. The 320 timing comes from the saved validation log. At 640, the first run recorded 6.8 ms/image in terminal output preserved in chat, and the local verification run recorded 8.0 ms/image as shown in the table. Both 640 runs used CPU, batch size 4, and zero workers, and matched on the reported overall and Cyclist accuracy metrics. The first run has no local log file. These timings are individual CPU measurements.

## Tracking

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

