import random
import shutil
from pathlib import Path

from PIL import Image


project = Path(__file__).resolve().parent
source = project / "work" / "datasets" / "training"
destination = source.parent / "kitti_yolo"

classes = {"Car": 0, "Pedestrian": 1, "Cyclist": 2}
images = sorted((source / "image_2").glob("*.png"))

if len(images) != 7481:
    raise SystemExit(f"Expected 7481 images, found {len(images)}.")

random.Random(42).shuffle(images)
splits = {"train": images[:6000], "val": images[6000:]}

for split, split_images in splits.items():
    image_dir = destination / "images" / split
    label_dir = destination / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    box_count = 0
    for image_path in split_images:
        with Image.open(image_path) as image:
            width, height = image.size

        source_label = source / "label_2" / f"{image_path.stem}.txt"
        yolo_labels = []

        for line in source_label.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if not fields or fields[0] not in classes:
                continue

            x_min, y_min, x_max, y_max = map(float, fields[4:8])
            x_min, x_max = max(0, x_min), min(width, x_max)
            y_min, y_max = max(0, y_min), min(height, y_max)
            if x_max <= x_min or y_max <= y_min:
                continue

            x_center = (x_min + x_max) / (2 * width)
            y_center = (y_min + y_max) / (2 * height)
            box_width = (x_max - x_min) / width
            box_height = (y_max - y_min) / height
            class_id = classes[fields[0]]

            yolo_labels.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} "
                f"{box_width:.6f} {box_height:.6f}"
            )

        shutil.copy2(image_path, image_dir / image_path.name)
        output_label = label_dir / source_label.name
        output_label.write_text("\n".join(yolo_labels), encoding="utf-8")
        box_count += len(yolo_labels)

    print(f"{split}: {len(split_images)} images, {box_count} boxes")

names = "\n".join(f"  {index}: {name}" for name, index in classes.items())
config = (
    f'path: "{destination.as_posix()}"\n'
    "train: images/train\n"
    "val: images/val\n"
    f"names:\n{names}\n"
)
(destination / "kitti.yaml").write_text(config, encoding="utf-8")
print(f"Dataset ready: {destination / 'kitti.yaml'}")