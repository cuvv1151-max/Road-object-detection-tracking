"""Detections of one model on one group of images, computed once and kept in work/kitti_v2/found.

Groups: test (3,769 held-out images), eval (the half of them that measures the leak), calib and pick (training images
for the quantization), and one group per tracking video, such as 0001.
"""
import hashlib
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from kitti_v2 import data, infer

WORK = Path('work/kitti_v2')
VIDEOS = ('0001', '0004', '0007', '0008', '0015', '0019', '0020')    # no recording of the standard training set
FRAMES = (447, 314, 800, 390, 376, 1059, 837)
CALIB, PICK = map(int, os.environ.get('KITTI_V2_DRAW', '300 500').split())     # a rehearsal has fewer images
DRAW = 2026
# for mAP: every score from 0.001 up, one box may have several classes; for use: as predict() and track() do it
MAP = dict(low=.001, overlap=.7, limit=100, several=True)
USE = dict(low=.1, overlap=.5, limit=100)
# the steps of "yolo val": longer side of the image, for each size of its canvas; more boxes, not cut at the edge
SIDES = {(128, 352): 320, (224, 672): 640}
VAL = dict(low=.001, overlap=.7, limit=300, several=True, clip=False)


def kitti(work=WORK):
    """The folder with KITTI's own files, as given to "python -m kitti_v2.data prepare"."""
    known = json.loads((Path(work)/'prepare.json').read_text(encoding='utf-8')).get('kitti')
    for folder in (known, os.environ.get('KITTI'), Path(os.environ.get('OLD', '.'))/'work/datasets'):
        if folder and (Path(folder)/'training/label_2/000000.txt').is_file():
            return Path(folder)
    raise SystemExit('Give the KITTI folder first:  set KITTI=...  (it holds training/image_2)')


def members(group):
    """The image numbers of a group that comes from the object images."""
    if group in ('test', 'eval'):
        return data.ids(*dict(test=('standard', 'val'), eval=('leaky', 'eval'))[group])
    drawn = random.Random(DRAW).sample(data.ids('standard', 'train'), CALIB + PICK)
    return sorted(dict(calib=drawn[:CALIB], pick=drawn[CALIB:])[group])


def files(group, work=WORK):
    """{name: image file}."""
    if group in VIDEOS:
        folder = kitti(work)/'kitti_tracking/training/image_02'/group
        return {p.stem: p for p in sorted(folder.glob('*.png'))}
    return {i: Path(work)/f'images/{i}.png' for i in members(group)}


def target(arm, group, work=WORK):
    return Path(work)/'found'/group/f'{arm}.npz'


def run(arm, model, shape, group, threads=4, work=WORK):
    """Detect and save; a finished file for the same weights and size is left alone. Returns a line to print."""
    out, mark = target(arm, group, work), dict(model=digest(model), shape=list(shape))
    if out.is_file() and json.loads(str(np.load(out)['mark'])) == mark:
        return f'{arm} on {group}: done before'
    todo, began = files(group, work), time.time()
    net, kept = infer.runner(model, shape, threads), {'map': [], 'use': []}
    for path in todo.values():
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit(f'Cannot read {path}')
        side = SIDES.get(tuple(shape))
        canvas, place = infer.letterbox(image, shape, side)
        raw = net(infer.tensor(canvas))
        for kind, how in (('map', VAL if side else MAP), ('use', USE)):
            kept[kind].append(infer.decode(raw, place, **how))
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.stem + '.part.npz')
    np.savez_compressed(part, mark=json.dumps(mark), names=list(todo), **{
        f'{k}_{what}': v for k, rows in kept.items()
        for what, v in (('count', [len(r) for r in rows]), ('rows', np.concatenate(rows)))})
    part.replace(out)
    return f'{arm} on {group}: {len(todo):,} images in {(time.time() - began)/60:.1f} min'


def digest(model):
    """Fingerprint of a model: of its weights file too where that is separate."""
    model, h = Path(model), hashlib.sha256()
    for p in [model] + ([model.with_suffix('.bin')] if model.suffix == '.xml' else []):
        h.update(p.read_bytes())
    return h.hexdigest()


def load(arm, group, kind='map', work=WORK):
    """{name: rows} of what was saved."""
    z = np.load(target(arm, group, work))
    return dict(zip(z['names'].tolist(), np.split(z[f'{kind}_rows'], np.cumsum(z[f'{kind}_count'])[:-1])))


def everything(jobs, at_once=4, threads=4, work=WORK):
    """JOBS: (arm, model, shape, group). Several run side by side, each in a process of its own."""
    for group in sorted({j[3] for j in jobs}):         # before anything starts: is every image there?
        names, frames = files(group, work), dict(zip(VIDEOS, FRAMES)).get(group)
        if frames and list(names) != [f'{i:06d}' for i in range(frames)]:
            raise SystemExit(f'Video {group} has {len(names)} frames, not {frames} in a row')
        if lost := [p for p in names.values() if not p.is_file()]:
            raise SystemExit(f'{len(lost)} images of the group {group} are missing, for example {lost[0]}')
    os.environ.update(YOLO_OFFLINE='true', YOLO_CONFIG_DIR=str((Path(work)/'config').resolve()))
    began = time.time()
    with ProcessPoolExecutor(at_once, mp_context=get_context('spawn')) as pool:
        futures = [pool.submit(run, *job, threads, work) for job in jobs]
        for n, f in enumerate(as_completed(futures), 1):
            print(f'[{n}/{len(jobs)}, {(time.time() - began)/60:.0f} min] {f.result()}', flush=True)
