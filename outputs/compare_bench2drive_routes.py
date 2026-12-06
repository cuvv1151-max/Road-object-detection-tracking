"""Join saved front-view and 3D scores by original frame and ground-truth ID."""
import argparse
import csv
from collections import Counter
from pathlib import Path


def read(folder, filename):
    with (folder / filename).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write(folder, filename, header, rows):
    with (folder / filename).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def compare(folder):
    truth = {(int(row["frame"]), int(row["gt_id"]))
             for row in read(folder, "front-truth.csv")}
    first = {}
    for frame, actor in sorted(truth):
        first.setdefault((actor, "entry"), frame)

    yolo = set()
    front_matches = read(folder, "front-matches.csv")
    for row in sorted(front_matches, key=lambda row: int(row["frame"])):
        if row["status"] != "TP":
            continue
        frame, actor = int(row["frame"]), int(row["gt_id"])
        first.setdefault((actor, row["source"]), frame)
        if row["source"] == "detection":
            yolo.add((frame, actor))

    counts = Counter()
    rows = []
    scores = read(folder, "sparsedrive-car-eval.csv")
    for row in sorted(scores, key=lambda row: int(row["token"].rsplit("_", 1)[1])):
        if not row["gt_id"]:
            continue
        frame, actor = int(row["token"].rsplit("_", 1)[1]), int(row["gt_id"])
        key = frame, actor
        sparse = row["status"] == "TP"
        if sparse:
            first.setdefault((actor, "sparse"), frame)
        flags = (key in truth, key in yolo, sparse)
        counts[flags] += 1
        rows.append([*key, *flags])
    write(folder, "common-front-comparison.csv",
          ["frame", "gt_id", "projected_into_front", "yolo_matched", "sparsedrive_matched"], rows)

    timing = []
    for actor in sorted({row[1] for row in rows if row[2]}):
        entry, sparse, detection, tracking = (
            first.get((actor, key)) for key in ("entry", "sparse", "detection", "tracking")
        )
        timing.append([actor, entry, sparse, detection, tracking,
                       entry - sparse if sparse is not None else None])
    write(folder, "vehicle-first-matches.csv",
          ["gt_id", "geometric_front_entry", "sparsedrive_first_match",
           "yolo_first_match", "bytetrack_first_match", "lead_to_geometric_entry_frames"], timing)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    for folder in parser.parse_args().folders:
        c = compare(folder)
        print(f"{folder.name}: both={c[True, True, True]}, "
              f"SparseDriveV2 only={c[True, False, True]}, YOLO only={c[True, True, False]}, "
              f"neither={c[True, False, False]}, outside-front 3D matches={c[False, False, True]}")


if __name__ == "__main__":
    main()
