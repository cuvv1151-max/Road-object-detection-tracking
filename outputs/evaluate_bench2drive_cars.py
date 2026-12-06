"""Evaluate trusted local Stage 1 exports at a fixed operating point."""
import argparse
import ast
import csv
import json
import pickle
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "config", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    tree = ast.parse(args.config.read_text(encoding="utf-8"))
    names = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in ("NameMapping", "class_names"):
                names[key] = ast.literal_eval(node.value)
    car = names["class_names"].index("car")
    run = json.loads((args.predictions / "run.json").read_text())
    with (args.predictions / "route_infos.pkl").open("rb") as file:
        records = {row["token"]: row for row in pickle.load(file)}
    rows = []
    for entry in run["frames"]:
        token = entry["token"]
        record = records[token]
        with (args.predictions / Path(entry["png"]).with_suffix(".pkl")).open("rb") as file:
            pred = pickle.load(file)
        remaining = {int(i): box[:2] for i, name, box in
                     zip(record["gt_ids"], record["gt_names"], record["gt_boxes"])
                     if names["NameMapping"].get(str(name)) == "car"}
        scores = np.asarray(pred["scores_3d"])
        labels = np.asarray(pred["labels_3d"])
        boxes = np.asarray(pred["boxes_3d"])
        chosen = np.flatnonzero((labels == car) & (scores >= run["threshold"]))
        for i in sorted(chosen, key=lambda index: -scores[index]):
            distances = [(float(np.linalg.norm(boxes[i, :2] - center)), ident)
                         for ident, center in remaining.items()]
            distance, ident = min(distances, default=(float("inf"), None))
            if distance <= 2:
                del remaining[ident]
                rows.append((token, "TP", i, ident, scores[i], distance))
            else:
                rows.append((token, "FP", i, "", scores[i], ""))
        rows.extend((token, "FN", "", ident, "", "") for ident in sorted(remaining))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["token", "status", "prediction_index", "gt_id", "score",
                         "center_error_m"])
        writer.writerows(rows)
    tp, fp, fn = [sum(row[1] == status for row in rows) for status in ("TP", "FP", "FN")]
    print(f"Frames={len(run['frames'])} TP={tp} FP={fp} FN={fn}")
    print(f"Mean matched center error: {np.mean([row[-1] for row in rows if row[1] == 'TP']):.3f} m")


if __name__ == "__main__":
    main()
