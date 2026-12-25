# 道路目标检测、跟踪和 INT8 部署

[English](README.md) · [KITTI 报告](kitti_v2/report.md) · [训练前写定的方案](kitti_v2/plan.md) · [单相机与六相机对比](outputs/Bench2Drive.md)（英文） · [第一轮结果（已更正）](outputs/kitti-evidence/README.md)（英文）

在 KITTI 上训练 YOLO26n 检测器，用 ByteTrack 跟踪车辆，再把网络量化成 INT8，放到三种 CPU 运行时上部署。精度和速度的达标线在训练之前就写定并提交。另一部分在仿真路线上，把单个前视相机和一个六相机模型作对比。训练、跟踪和计时都在笔记本电脑的 CPU 上完成，只有六相机模型用了 GPU。

![INT8 相对 FP32 的加速倍数和精度变化，带 95% 区间和事先定的达标线](kitti_v2/figures/int8.png)

*INT8 与 FP32 对比，线段是 95% 区间。* OpenVINO 和 TFLite 两项都达标。ONNX Runtime 两项都没有达标，所以不用它的 INT8 模型。

## 主要结果

| 问题 | 结果 | 事先定的标准 |
|---|---|---|
| INT8 掉多少精度？ | mAP50–95：OpenVINO **−0.38** 个百分点（−0.69 到 −0.09），TFLite **−0.50**（−0.71 到 −0.21），ONNX Runtime −0.66（−1.29 到 −0.27） | 下界高于 −1：OpenVINO 和 TFLite 成立 |
| INT8 快多少？ | 每张图：OpenVINO **5.6 → 3.0 ms**，TFLite **12.0 → 6.4 ms**，ONNX Runtime 5.5 → 4.7 ms | 加速倍数的下界高于 1.3：OpenVINO 和 TFLite 成立 |
| 量化后跟踪还准吗？ | 7 段没参与训练的视频，HOTA **61.3 → 61.0** | 只作描述 |
| 按图片随机划分 KITTI，会让成绩虚高吗？ | **会，mAP50–95 虚高 3.8 个百分点**（2.2 到 4.8），3 个种子，同样的 1,888 张图片 | 下界高于 0：成立 |
| 输入更大是不是更好？ | 从 320 提高到 640 像素：mAP50–95 **21.5 → 26.7**，跟踪 HOTA **44.1 → 58.3** | 只作描述 |
| 六个相机比一个多看到什么？ | 在一个路口，有辆车还没进入前视画面，六相机模型就**提前 55 帧**找到了它 | 只作描述（[报告](outputs/Bench2Drive.md)） |

> **更正（2026 年 12 月）。** 本页以前写的 mAP50–95 34.6% 和 HOTA 59.03 偏高。当时按图片随机划分，相邻的视频帧分到了训练集和验证集两边，跟踪用的视频也和训练图片重叠。这些数字保留在[第一轮结果](outputs/kitti-evidence/README.md)里并注明了问题，请不要引用。

另一个项目为夜间驾驶微调了这个网络的分割版本：在 81 个没见过的 nuImages 夜间场景上，[车辆召回率从 50.4% 提高到 57.1%](https://github.com/cuvv1151-max/ego-trajectory-prediction/blob/main/v6/report.md)。提升的区间下界是 4.6 个百分点，没有达到事先要求的 5，所以没有采用。

## 检测器

在 KITTI 标准划分的训练集（96 段录像，3,712 张）上训练 30 轮，在另外 45 段录像的 3,769 张图片上打分，输入 192 × 640 像素。

| 类别 | AP50 | AP50–95 | KITTI 官方 AP：容易 / 中等 / 困难 |
|---|---:|---:|---:|
| 轿车 | 86.8 | 60.5 | 96.04 / 85.43 / 79.85 |
| 行人 | 51.3 | 25.3 | 66.49 / 58.36 / 52.73 |
| 骑车人 | 23.4 | 10.9 | 40.24 / 24.92 / 24.68 |
| 平均 | **53.8** | **32.2** | |

## 笔记本电脑 CPU 上的 INT8

| 模型 | 大小 | 只算推理 | 加上缩放和去重 | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|
| PyTorch | | 12.9 ms | 14.7 ms | 53.8 | 32.2 |
| OpenVINO FP32 | 9.9 MB | 5.6 ms | 7.0 ms | 53.8 | 32.2 |
| **OpenVINO INT8** | 3.2 MB | **3.0 ms** | 4.4 ms | 53.5 | 31.9 |
| TFLite FP32 | 9.8 MB | 12.0 ms | 13.8 ms | 53.8 | 32.2 |
| **TFLite INT8** | 2.9 MB | **6.4 ms** | 8.0 ms | 53.2 | 31.7 |
| ONNX Runtime FP32 | 9.7 MB | 5.5 ms | 7.0 ms | 53.8 | 32.2 |
| ONNX Runtime INT8 | 3.0 MB | 4.7 ms | 6.2 ms | 53.1 | 31.6 |

处理器是 Core Ultra 7 255H，4 个线程，10 轮取中位数，每轮的顺序随机。量化不一定变快：Ultralytics 默认的 ONNX 做法要 14.5 ms，是 FP32 的 2.6 倍。所有做法以及核显、NPU 的耗时见[报告](kitti_v2/report.md#4-int8-量化)。

## 原来的成绩为什么偏高

![随机划分使 mAP50–95 虚高 3.8 个百分点；输入更大仍然更好；INT8 的跟踪得分几乎不变](kitti_v2/figures/split.png)

KITTI 的图片来自 141 段录像，每秒 10 帧。旧的随机划分里，83.5% 的验证图片在前后 0.3 秒内有训练图片。左图：训练方法、训练图片数和打分图片都相同，只差有没有这样的相邻帧。中图和右图：“输入更大更好”的旧结论，在干净的数据上仍然成立。

## 单相机与六相机

前视相机流程和官方的六相机 SparseDriveV2 模型，在 3 条 Bench2Drive 仿真路线的 672 帧上运行。下表统计框能投影到前视画面里的轿车。两个模型的匹配规则不同（一个看 2D 重合度，一个看 3D 距离），所以只说明各自能覆盖多少，不能用来排名。

| 路线 | 轿车 | 都找到 | 只有六相机找到 | 只有前视相机找到 | 都没找到 |
|---|---:|---:|---:|---:|---:|
| AccidentTwoWays（夜间） | 1,386 | 92 | 754 | 1 | 539 |
| ParkingCutIn | 933 | 348 | 133 | 20 | 432 |
| 有车流的路口 | 603 | 215 | 123 | 74 | 191 |

![车辆 7755：六相机首次匹配、进入前视画面、前视相机首次匹配](outputs/bench2drive-junction-flow/junction-7755-timeline.jpg)

前视相机用的是第一轮的模型。训练里没有任何 Bench2Drive 图片，所以泄漏不影响这些数字。

## 运行

Windows 上用 Python 3.13，导出模型需要 Linux。KITTI 的[检测](https://www.cvlibs.net/datasets/kitti/eval_object.php)和[跟踪](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)数据需要自行下载。

```powershell
python -m venv work/.venv
.\work\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.\work\.venv\Scripts\python.exe -m pip install -r requirements.txt "git+https://github.com/JonathonLuiten/TrackEval.git"
.\work\.venv\Scripts\python.exe detect.py path/to/your-image.jpg      # 用预训练模型看一张图
.\work\.venv\Scripts\python.exe -m unittest discover -s kitti_v2 -t .
```

从数据到图表的全部步骤见[报告末尾](kitti_v2/report.md#7-文件和重做)。

## 局限

- 只有一个检测器（一个种子）做了 INT8 量化，计时只来自一台电脑，没有在手机或嵌入式设备上测。
- KITTI 只有一座城市四个白天的图片。划分保证不共用录像，但不保证不同天或不同地点。
- 跟踪用的 7 段视频属于检测测试集，两者不是互相独立的证据。
- KITTI 只许非商业使用，图片、权重和导出的模型都不放进仓库。
- [experimental 文件夹](outputs/experimental)里的 DA3-Small 深度脚本只用合成深度试过，没有可报告的结果。
