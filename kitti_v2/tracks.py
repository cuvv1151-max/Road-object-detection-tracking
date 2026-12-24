"""ByteTrack on saved detections, scored by TrackEval: the steps of track_kitti.py for the seven unseen videos."""
import shutil
from pathlib import Path

import numpy as np

from kitti_v2 import detect


def follow(found, size):
    """Tracks of cars through the frames of one video: rows of frame, track, x1, y1, x2, y2, score."""
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml
    tracker, out = BYTETracker(IterableSimpleNamespace(**YAML.load(check_yaml('bytetrack.yaml')))), []
    for frame, rows in enumerate(found.values()):
        for t in tracker.update(Boxes(rows[rows[:, 5] == 0].astype(np.float32), size)):
            out.append((frame, int(t[4]), *t[:4], t[5]))
    return out


def write(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(
        f"{frame} {track} Car -1 -1 -10 {' '.join(f'{v:.4f}' for v in box)} -1 -1 -1 -1000 -1000 -1000 -10 {score:.6f}\n"
        for frame, track, *box, score in rows), encoding='ascii')


def evaluate(arms, work=detect.WORK, videos=detect.VIDEOS, frames=detect.FRAMES):
    """{arm: {video or 'all': HOTA, DetA, AssA, IDF1, switches, missed, false}} with KITTI's rules for cars."""
    import trackeval
    for name, kind in dict(float=float, int=int, bool=bool).items():      # names that newer NumPy versions dropped
        if name not in vars(np):
            setattr(np, name, kind)
    root, labels = Path(work)/'tracking', detect.kitti(work)/'kitti_tracking/training/label_02'
    (root/'gt/label_02').mkdir(parents=True, exist_ok=True)
    for v in videos:
        shutil.copyfile(labels/f'{v}.txt', root/f'gt/label_02/{v}.txt')
        size = detect.data.png_size(detect.files(v, work)['000000'])[::-1]
        for arm in arms:
            write(follow(detect.load(arm, v, 'use', work), size), root/f'trackers/{arm}/data/{v}.txt')
    (root/'gt/evaluate_tracking.seqmap.training').write_text(
        ''.join(f'{v} empty 0 {n}\n' for v, n in zip(videos, frames)), encoding='ascii')
    quiet = dict(PRINT_CONFIG=False, PRINT_RESULTS=False, TIME_PROGRESS=False, PLOT_CURVES=False, OUTPUT_SUMMARY=False,
                 OUTPUT_DETAILED=False, OUTPUT_EMPTY_CLASSES=False)
    dataset = trackeval.datasets.Kitti2DBox(dict(
        GT_FOLDER=str(root/'gt'), TRACKERS_FOLDER=str(root/'trackers'), TRACKERS_TO_EVAL=list(arms),
        CLASSES_TO_EVAL=['car'], PRINT_CONFIG=False))
    result, _ = trackeval.Evaluator(quiet).evaluate([dataset], [
        trackeval.metrics.HOTA(dict(PRINT_CONFIG=False)), trackeval.metrics.CLEAR(dict(PRINT_CONFIG=False)),
        trackeval.metrics.Identity(dict(PRINT_CONFIG=False))])

    def line(r):
        h, c = r['car']['HOTA'], r['car']['CLEAR']
        return dict(HOTA=round(100*float(np.mean(h['HOTA'])), 2), DetA=round(100*float(np.mean(h['DetA'])), 2),
                    AssA=round(100*float(np.mean(h['AssA'])), 2), IDF1=round(100*float(r['car']['Identity']['IDF1']), 2),
                    switches=int(c['IDSW']), missed=int(c['CLR_FN']), false=int(c['CLR_FP']))
    result = result['Kitti2DBox']
    return {a: {('all' if v == 'COMBINED_SEQ' else v): line(r) for v, r in result[a].items()} for a in arms}
