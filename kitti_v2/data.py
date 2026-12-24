"""KITTI split by recording: the split table, the YOLO dataset made from it, and how much the old split leaked.

    python -m kitti_v2.data leak                          # nearest training image of every validation image
    python -m kitti_v2.data check devkit_object.zip       # splits.csv against KITTI's own image-to-recording table
    python -m kitti_v2.data prepare KITTI [WORK]          # labels, lists and YAML files in WORK (work/kitti_v2)

KITTI is the folder that holds training/image_2 and training/label_2. Its files are only read: the images appear
in WORK as hard links, which take no space, or as copies where links are not possible.
"""
import csv
import json
import os
import shutil
import struct
import sys
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = Path(os.environ.get('KITTI_V2_TABLE', HERE/'splits.csv'))      # the tests bring a smaller one
WORK = Path('work/kitti_v2')
NAMES = ('Car', 'Pedestrian', 'Cyclist')          # as in prepare_kitti.py
# Annotated objects in the two halves of the standard split (3DOP; the same counts appear in SECOND and OpenPCDet).
OBJECTS = dict(train=(14357, 2207, 734), val=(14385, 2280, 893))
CHECK = 200                                       # training images shown to the trainer in place of a validation set


def table():
    """One row per image: image, drive, frame, old, standard, leaky."""
    with TABLE.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['frame'] = int(r['frame'])
    return rows


def ids(column, value):
    return [r['image'] for r in table() if r[column] == value]


def gaps(rows, column):
    """For every image marked 'val' or 'eval' in COLUMN: frames to the nearest training image of the same recording."""
    train = {}
    for r in rows:
        if r[column] == 'train':
            train.setdefault(r['drive'], []).append(r['frame'])
    return {r['image']: min((abs(r['frame'] - f) for f in train.get(r['drive'], ())), default=None)
            for r in rows if r[column] in ('val', 'eval')}


def leak():
    rows = table()
    print('KITTI records 10 frames a second. Share of validation images with a training image from the same recording:')
    print(f"{'split':<10}{'images':>8}{'any time':>10}{'<= 0.3 s':>10}{'<= 1 s':>9}{'<= 2 s':>9}")
    for column in ('old', 'standard', 'leaky'):
        g = list(gaps(rows, column).values())
        near = [sum(x is not None and x <= k for x in g)/len(g) for k in (10**9, 3, 10, 20)]
        print(f'{column:<10}{len(g):>8}' + ''.join(f'{100*x:>{w}.1f}%' for x, w in zip(near, (9, 9, 8, 8))))


def mapping(devkit):
    """{image: (drive, frame)} from the devkit: train_rand.txt holds 1-based line numbers of train_mapping.txt."""
    with zipfile.ZipFile(devkit) as z:
        name = {Path(n).name: n for n in z.namelist() if n.endswith('.txt')}
        order = z.read(name['train_rand.txt']).decode().replace(',', ' ').split()
        lines = [x.split() for x in z.read(name['train_mapping.txt']).decode().splitlines() if x.strip()]
    return {f'{i:06d}': (lines[int(n) - 1][1].removesuffix('_sync'), int(lines[int(n) - 1][2]))
            for i, n in enumerate(order)}


def check(devkit):
    ours = {r['image']: (r['drive'], r['frame']) for r in table()}
    theirs = mapping(devkit)
    wrong = [i for i in ours if ours[i] != theirs.get(i)]
    if wrong or len(theirs) != len(ours):
        raise SystemExit(f'{len(wrong)} of {len(ours)} images differ from the devkit, for example {wrong[:3]}')
    print(f'splits.csv agrees with the KITTI devkit for all {len(ours):,} images')


def png_size(path):
    with open(path, 'rb') as f:
        head = f.read(24)
    if head[:8] != b'\x89PNG\r\n\x1a\n':
        raise SystemExit(f'{path} is not a PNG file')
    return struct.unpack('>II', head[16:24])


def yolo(text, width, height):
    """The label lines of one image, and the number of annotated objects per class. Same rules as prepare_kitti.py."""
    out, seen = [], Counter()
    for line in text.splitlines():
        f = line.split()
        if not f or f[0] not in NAMES:
            continue
        seen[f[0]] += 1
        x1, y1, x2, y2 = map(float, f[4:8])
        x1, x2, y1, y2 = max(0, x1), min(width, x2), max(0, y1), min(height, y2)
        if x2 > x1 and y2 > y1:
            out.append(f'{NAMES.index(f[0])} {(x1 + x2)/(2*width):.6f} {(y1 + y2)/(2*height):.6f} '
                       f'{(x2 - x1)/width:.6f} {(y2 - y1)/height:.6f}')
    return out, seen


def place(source, target):
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:                               # another disk
        shutil.copyfile(source, target)


def prepare(kitti, work=WORK, objects=OBJECTS):
    kitti, work, rows = Path(kitti), Path(work).resolve(), table()
    images, labels = kitti/'training/image_2', kitti/'training/label_2'
    missing = [r['image'] for r in rows
               if not (images/f"{r['image']}.png").is_file() or not (labels/f"{r['image']}.txt").is_file()]
    if missing:
        raise SystemExit(f'{len(missing)} of {len(rows)} images or labels are missing under {kitti}, '
                         f'for example {missing[0]}')
    for folder in ('images', 'labels'):
        (work/folder).mkdir(parents=True, exist_ok=True)
    seen, boxes = dict(train=Counter(), val=Counter()), Counter()
    for r in rows:
        name, source = r['image'], images/f"{r['image']}.png"
        lines, found = yolo((labels/f'{name}.txt').read_text(encoding='utf-8'), *png_size(source))
        seen[r['standard']] += found
        boxes[r['standard']] += len(lines)
        place(source, work/'images'/f'{name}.png')
        (work/'labels'/f'{name}.txt').write_text(''.join(x + '\n' for x in lines), encoding='utf-8')
    counts = {k: tuple(v[n] for n in NAMES) for k, v in seen.items()}
    if objects and counts != objects:
        print(f'Note: {counts} annotated objects, but others report {objects} for this split')

    std, leaky = ([r['image'] for r in rows if r[c] == 'train'] for c in ('standard', 'leaky'))
    lists = dict(std=std, leaky=leaky, check=sorted(set(std) & set(leaky))[:CHECK])
    for name, members in lists.items():
        (work/f'{name}.txt').write_text(''.join(f'{(work/"images").as_posix()}/{i}.png\n' for i in members),
                                        encoding='utf-8')
    for name in ('std', 'leaky'):
        (work/f'{name}.yaml').write_text(
            f'path: "{work.as_posix()}"\ntrain: {name}.txt\nval: check.txt   # training images, only a sign of life\n'
            'names:\n' + ''.join(f'  {i}: {n}\n' for i, n in enumerate(NAMES)), encoding='utf-8')
    summary = dict(kitti=kitti.resolve().as_posix(), images=len(rows), objects=counts, as_published=counts == objects,
                   boxes=dict(boxes),
                   lists={k: len(v) for k, v in lists.items()})
    (work/'prepare.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f"{len(rows):,} images ready in {work}: {len(std):,} for training, {len(rows) - len(std):,} held out by recording")


if __name__ == '__main__':
    command, *rest = sys.argv[1:] or ['']
    if command not in ('leak', 'check', 'prepare') or (command != 'leak') != bool(rest):
        raise SystemExit(__doc__)
    dict(leak=leak, check=check, prepare=prepare)[command](*rest)
