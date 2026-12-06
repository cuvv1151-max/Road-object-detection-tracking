"""Score a front-view car sequence using TrackEval's MOT-format adapter."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import trackeval


def export(source, destination, id_column, start, end, min_score):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8-sig", newline="") as input_file, \
            destination.open("w", newline="") as output_file:
        writer = csv.writer(output_file)
        for row in csv.DictReader(input_file):
            frame = int(row["frame"])
            score = float(row.get("confidence", 1))
            if not start <= frame <= end or score < min_score:
                continue
            x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
            # Class 1 is a transport requirement of the adapter. Here all rows are vehicles.
            writer.writerow([frame - start + 1, int(row[id_column]), x1, y1,
                             x2 - x1, y2 - y1, score, 1, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    root = args.evaluation
    config = json.loads((root / "summary.json").read_text())
    start, end = config["start"], config["end"]
    for name, scalar in {"float": float, "int": int, "bool": bool}.items():
        if name not in vars(np):
            setattr(np, name, scalar)
    gt = root / "trackeval-ground-truth"
    trackers = root / "trackeval-predictions"
    sequence = "bench2drive-front"
    export(root / "front-truth.csv", gt / sequence / "gt" / "gt.txt",
           "gt_id", start, end, 0)
    export(root / "tracks.csv", trackers / "ByteTrack" / "data" / f"{sequence}.txt",
           "track_id", start, end, config["confidence"])
    dataset = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(gt), "TRACKERS_FOLDER": str(trackers),
        "SEQ_INFO": {sequence: end - start + 1}, "SKIP_SPLIT_FOL": True,
        "DO_PREPROC": False, "TRACKERS_TO_EVAL": ["ByteTrack"],
    })
    trackeval.Evaluator({"PLOT_CURVES": False}).evaluate(
        [dataset], [trackeval.metrics.HOTA(), trackeval.metrics.Identity(),
                    trackeval.metrics.CLEAR()])


if __name__ == "__main__":
    main()
