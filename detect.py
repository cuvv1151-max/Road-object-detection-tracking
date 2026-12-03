import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Detect road objects in one image.")
    parser.add_argument("image", type=Path, help="Path to a local image")
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image file not found: {args.image}")

    from ultralytics import YOLO

    model = YOLO(args.model)
    result, = model.predict(
        source=str(args.image), conf=0.80, device=args.device, save=False
    )
    for box in result.boxes:
        class_id = int(box.cls.item())
        print(f"{result.names[class_id]} {box.conf.item():.2f}")

    output = Path("runs") / "detect" / "demo" / "annotated.jpg"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(filename=str(output))
    print(f"Saved {output.resolve()} ({len(result.boxes)} detections)")


if __name__ == "__main__":
    main()
