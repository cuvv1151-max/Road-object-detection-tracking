## Bench2Drive multi-camera comparison

The KITTI-fine-tuned YOLO26n and ByteTrack pipeline runs on the front camera. The official SparseDriveV2 Bench2Drive Stage 1 checkpoint runs on six synchronized cameras and produces 3D detections and vectorized maps. The project evaluates 672 frames across three Bench2Drive simulation routes. AccidentTwoWays is the original nighttime baseline (326 frames). ParkingCutIn and a signalized junction with entering traffic are the two held-out routes for this project (209 and 137 frames).

At the junction, SparseDriveV2 matched vehicle 7755 **55 frames before its ground-truth 3D box first projected into the front image**. YOLO matched it on the next frame after geometric entry.

### Common-front results across routes

| Route | Front-projected car labels | Both matched | SparseDriveV2 only | YOLO only | Neither matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| AccidentTwoWays | 1,386 | 92 | 754 | 1 | 539 |
| ParkingCutIn | 933 | 348 | 133 | 20 | 432 |
| Junction traffic flow | 603 | 215 | 123 | 74 | 191 |

Rows count frame–vehicle pairs. YOLO uses 2D IoU ≥ 0.50 at score ≥ 0.10. SparseDriveV2 uses planar center distance ≤ 2 m at score ≥ 0.25. The counts compare coverage under each pipeline's matching rules. Front projection includes targets whose optical visibility is uncertain.

### Nighttime baseline results

The front-view YOLO and ByteTrack scores below use **1,448 projected vehicle labels** across the route, including labels with uncertain visibility. The common-front table uses only labels mapped to the upstream `car` class. SparseDriveV2's 3D score covers the route's full 3D car annotation set.

| Evaluation | Result |
| --- | --- |
| YOLO front-view detection | Precision 75.00%, recall 6.42% |
| ByteTrack front-view tracking | HOTA 4.56, IDF1 6.40, ID switches 2 |
| SparseDriveV2 3D car detection | 1,713 matches, 6 unmatched predictions, 1,047 unmatched labels, mean matched planar center error 0.193 m |

Front-view scores above use all projected vehicle labels, including labels with uncertain visibility. The depth-based screening sensitivity check raised YOLO recall to 7.82%. The raw TrackEval adapter labels its single category pedestrian while the inputs contain vehicles. The 3D score uses the upstream car class mapping, score ≥ 0.25, and planar center distance ≤ 2 m.

### Common front-camera region

We joined results by original frame and ground-truth car ID. Among 1,386 car labels whose boxes project into the front image, both systems matched 92, only SparseDriveV2 matched 754, only YOLO matched 1, and neither matched 539. SparseDriveV2 also matched 867 car labels outside that projection set.

YOLO uses score ≥ 0.10 and 2D IoU ≥ 0.50. SparseDriveV2 uses the 3D center criterion above. These counts describe coverage under each pipeline's criteria on this route. Front projection is a geometric criterion and includes uncertain visibility.

[Front-view summary](bench2drive-baseline/front-full/summary.json) · [Common-front comparison CSV](bench2drive-baseline/front-full/common-front-comparison.csv) · [3D scoring CSV](bench2drive-baseline/front-full/sparsedrive-car-eval.csv)

### Independent validation route

The same settings were used on all 209 frames of `ParkingCutIn_Town13_Route1343_Weather1`, selected before inspecting predictions. YOLO front-view precision and recall were 93.40% and 33.70%. ByteTrack achieved HOTA 25.89, IDF1 33.31, and four CLEAR ID switches. SparseDriveV2 matched 1,037 car labels with 42 unmatched predictions and 831 unmatched labels. Mean matched planar center error was 0.150 m.

Of 933 car labels in the common front projection set, both models matched 348, only SparseDriveV2 matched 133, only YOLO matched 20, and neither matched 432. SparseDriveV2 matched another 556 car labels outside the set. The shared-region match count gap narrowed from 846 versus 93 on the original route to 481 versus 368 on this route. These route results use each model's own matching rule.

[Front-view summary](bench2drive-parking-cutin/summary.json) · [Common-front comparison CSV](bench2drive-parking-cutin/common-front-comparison.csv) · [3D scoring CSV](bench2drive-parking-cutin/sparsedrive-car-eval.csv)

### Junction coverage experiment

On the 137-frame `SignalizedJunctionLeftTurnEnterFlow_Town13_Route657_Weather2` route, YOLO front-view precision and recall were 89.35% and 31.59%. ByteTrack achieved HOTA 27.39, IDF1 35.13, and nine CLEAR ID switches. SparseDriveV2 matched 1,327 of 2,508 3D car labels, with 144 unmatched predictions and a mean matched planar center error of 0.390 m.

Among 603 common-front car labels, both systems matched 215, only SparseDriveV2 matched 123, only YOLO matched 74, and neither matched 191. SparseDriveV2 matched another 989 labels outside the common-front projection set. For ground-truth vehicle 7755, SparseDriveV2 first matched at frame 26, the vehicle first projected into the front image at frame 81, and YOLO and ByteTrack first matched at frame 82. Geometric entry is defined by projected boxes and does not establish optical visibility.

[First-match timeline](bench2drive-junction-flow/vehicle-first-matches.csv) · [Common-front comparison](bench2drive-junction-flow/common-front-comparison.csv)

![Vehicle 7755 at the first six-camera match, geometric front entry, and first front-camera match](bench2drive-junction-flow/junction-7755-timeline.jpg)

### Recreate the comparison tables from repository CSVs

From the repository root, run the following with Python. The script uses the exported truth and match records already included in the repository.

```powershell
python outputs/compare_bench2drive_routes.py outputs/bench2drive-baseline/front-full outputs/bench2drive-parking-cutin outputs/bench2drive-junction-flow
```

### Recompute scores from saved model predictions

Obtain and extract the matching route from [Bench2Drive](https://huggingface.co/datasets/rethinklab/Bench2Drive). Use the official [SparseDriveV2 bench2drive branch](https://github.com/swc-17/SparseDriveV2/tree/bench2drive) for the Stage 1 config and regenerate or supply the corresponding inference export with `run.json`, `route_infos.pkl`, and per-frame prediction PKLs. The repository includes front-view detections and tracks. Install the dependencies from the root README before scoring.

From the workspace root, set the four inputs below to the extracted scene, the directory containing the exported front-view `detections.csv` and `tracks.csv`, the downloaded SparseDriveV2 run directory, and the upstream Stage 1 config. Set `--end` to 325, 208, or 136 for the three routes, respectively. These scoring commands run on CPU.

To regenerate the front-view prediction CSVs for an extracted route, run `outputs/export_bench2drive_front.py` with the route directory, the ten-epoch KITTI checkpoint and the output directory, in that order. The exporter uses 640-pixel YOLO input, a 0.10 confidence threshold and a fresh ByteTrack state for each route. For the six-camera prediction export, see the [Stage 1 GPU setup](sparsedrive-stage1/README.md).

The original route also has an independent [manual visibility review](bench2drive-baseline/manual-visibility-review.csv). The depth screening can be rerun with `audit_bench2drive_visibility.py` after scoring. TrackEval outputs are saved for [AccidentTwoWays](bench2drive-baseline/front-full/trackeval-summary.txt), [ParkingCutIn](bench2drive-parking-cutin/trackeval-summary.txt), and [Junction traffic flow](bench2drive-junction-flow/trackeval-summary.txt).

```powershell
$scene = "work/b2d/SignalizedJunctionLeftTurnEnterFlow_Town13_Route657_Weather2"
$eval = "outputs/bench2drive-junction-flow"
$pred = "PATH_TO_SPARSEDRIVE_RUN"
$config = "PATH_TO_UPSTREAM/projects/configs/sparsedrive_stage1.py"
$python = ".\work\.venv\Scripts\python.exe"
& $python outputs/evaluate_bench2drive_front.py $scene "$eval/detections.csv" "$eval/tracks.csv" $eval --end 136
& $python outputs/score_bench2drive_tracks.py $eval
& $python outputs/evaluate_bench2drive_cars.py $pred $config "$eval/sparsedrive-car-eval.csv"
& $python outputs/compare_bench2drive_routes.py $eval
```

### Same-car example

In selected frames 0306–0317, both systems matched ground-truth vehicle 19554 on all 12 frames. ByteTrack retained ID 27, and the mean overlap between its 2D box and SparseDriveV2's reprojected 3D box was 0.704 IoU. This interval was selected after the tracking run to illustrate alignment.

[Twelve-frame overlay](bench2drive-baseline/segment-0306-0317/same-car-contact-sheet.jpg) · [Frame-level coordinates](bench2drive-baseline/segment-0306-0317/box-coordinates.csv)
