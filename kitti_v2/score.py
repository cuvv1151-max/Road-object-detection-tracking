"""Scores from saved detections (kitti_v2/plan.md 5): mAP with intervals over whole recordings, KITTI's own AP, recall by
distance.

Detections of one image are rows of x1, y1, x2, y2, score, class in pixels of the original image, best score first.
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from kitti_v2.data import NAMES, png_size

LEVELS = np.linspace(.5, .95, 10)                 # overlap that a right box must reach
GRID = np.linspace(0, 1, 101)                     # recall values of the COCO definition
TIMES, SEED = 2000, 60


def overlaps(a, b, own=False):
    """Intersection over union of every box in A with every box in B, or over the area of A alone."""
    a, b = a[:, None, :4], b[None, :, :4]
    inside = (np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).clip(0).prod(-1)
    size = (a[..., 2:] - a[..., :2]).prod(-1)
    return inside/np.maximum(size if own else size + (b[..., 2:] - b[..., :2]).prod(-1) - inside, 1e-9)


# ---------- mAP ----------

def hits(rows, boxes, kinds):
    """Which detections are right at each of the ten levels: the best score chooses first, and takes the free object of
    its class that it overlaps most."""
    out = np.zeros((len(rows), len(LEVELS)), bool)
    if not len(rows) or not len(boxes):
        return out
    iou, free, level = overlaps(rows, boxes)*(rows[:, 5:6] == kinds), np.ones((len(LEVELS), len(boxes)), bool), \
        np.arange(len(LEVELS))
    for d in np.flatnonzero(iou.max(1) >= LEVELS[0]):
        usable = np.where(free, iou[d], 0)
        best = usable.argmax(1)
        ok = usable[level, best] >= LEVELS
        free[level[ok], best[ok]] = False
        out[d] = ok
    return out


def truth(work, names):
    """{image: (boxes in pixels, classes)} from the label files that the trainer reads."""
    out = {}
    for i in names:
        h_w = png_size(work/f'images/{i}.png')
        t = np.array([x.split() for x in (work/f'labels/{i}.txt').read_text(encoding='utf-8').splitlines()], float)
        t = t.reshape(-1, 5)
        half, centre, size = t[:, 3:]/2, t[:, 1:3], np.array(h_w, float)
        out[i] = np.hstack([centre - half, centre + half])*np.tile(size, 2), t[:, 0].astype(int)
    return out


class Arm:
    """The detections of one model on one set of images, ready to be scored for any weighting of the recordings."""

    def __init__(self, found, objects, drives):
        """FOUND {image: rows}, OBJECTS {image: (boxes, classes)}, DRIVES {image: recording number}."""
        names = list(objects)
        count = 1 + max(drives[i] for i in names)
        self.total = np.zeros((count, len(NAMES)))
        for i in names:
            np.add.at(self.total[drives[i]], objects[i][1], 1)
        rows = np.concatenate([found[i] for i in names])
        right = np.concatenate([hits(found[i], *objects[i]) for i in names])
        drive = np.repeat([drives[i] for i in names], [len(found[i]) for i in names])
        self.ranked = []
        for k in range(len(NAMES)):
            order = np.flatnonzero(rows[:, 5] == k)
            order = order[np.argsort(-rows[order, 4], kind='stable')]
            last = np.flatnonzero(right[order, 0])           # behind the last right box nothing changes the AP
            order = order[:last[-1] + 1 if last.size else 0]
            self.ranked.append((drive[order], right[order].astype(np.float32)))

    def ap(self, weight=None):
        """AP for every class and level, 3 x 10; WEIGHT says how often each recording counts."""
        weight = np.ones(len(self.total)) if weight is None else np.asarray(weight, float)
        out = np.full((len(NAMES), len(LEVELS)), np.nan)
        for k, (drive, right) in enumerate(self.ranked):
            total = weight @ self.total[:, k]
            if not total:
                continue
            out[k] = 0
            if not len(drive):
                continue
            w = weight[drive]
            true = np.cumsum(right*w[:, None], 0)
            precision = true/np.maximum(np.cumsum(w), 1)[:, None]
            precision = np.maximum.accumulate(precision[::-1], 0)[::-1]
            for j in range(len(LEVELS)):
                rank = np.searchsorted(true[:, j], GRID*total - 1e-6)
                out[k, j] = np.append(precision[:, j], 0)[rank].mean()
        return out


def _many(arm, weights):
    return np.array([arm.ap(w) for w in weights])


def draws(count, times=TIMES, seed=SEED):
    """How often each of COUNT recordings is drawn, for every repetition."""
    return np.random.default_rng(seed).multinomial(count, np.full(count, 1/count), times)


def resample(arms, times=TIMES, seed=SEED, jobs=8):
    """{name: repetitions x 3 x 10}. All arms see the same draws, so their differences are paired."""
    weights = draws(len(next(iter(arms.values())).total), times, seed)
    with ProcessPoolExecutor(jobs, mp_context=get_context('spawn')) as pool:
        todo = {n: [pool.submit(_many, a, part) for part in np.array_split(weights, jobs)] for n, a in arms.items()}
        return {n: np.concatenate([f.result() for f in parts]) for n, parts in todo.items()}


def interval(values):
    return [round(float(x), 3) for x in np.nanpercentile(values, [2.5, 97.5])]


def points(ap):
    """mAP50 and mAP50-95 in per cent, from the last two axes: classes and levels."""
    return 100*np.nanmean(ap[..., 0], -1), 100*np.nanmean(ap, (-1, -2))


# ---------- KITTI's own rules ----------

SMALL, HIDDEN, CUT = (40, 25, 25), (0, 1, 2), (.15, .3, .5)          # easy, moderate, hard
CLOSE = dict(Car='Van', Pedestrian='Person_sitting', Cyclist=None)   # neither right nor wrong
NEED = dict(Car=.7, Pedestrian=.5, Cyclist=.5)


def annotations(path):
    """All lines of a KITTI label file: (names, truncation, occlusion, boxes, distance)."""
    f = [x.split() for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
    return ([x[0] for x in f], np.array([float(x[1]) for x in f]), np.array([int(float(x[2])) for x in f]),
            np.array([x[4:8] for x in f], float).reshape(-1, 4), np.array([float(x[13]) for x in f]))


def _pair(gt, iou, det, score, low, first):
    """One image at one threshold. GT and DET: 0 counts, 1 is ignored. Returns right, wrong, the scores of the right."""
    taken, right = np.zeros(len(det), bool), []
    for g, state in enumerate(gt):
        able = ~taken & (iou[:, g] > first[0]) & (score >= low)
        if first[1]:                                    # to find the thresholds: the best score
            choice = np.flatnonzero(able)
            best = choice[score[choice].argmax()] if choice.size else None
        else:                                           # the largest overlap; an ignored box only if nothing else fits
            choice = np.flatnonzero(able & (det == 0))
            best = choice[iou[choice, g].argmax()] if choice.size else next(iter(np.flatnonzero(able & (det == 1))), None)
        if best is not None:
            taken[best] = True
            if state == 0 and det[best] == 0:
                right.append(score[best])
    return taken, right


def official(found, labels, name, level):
    """KITTI's 2D AP in per cent at 40 recall positions: LEVEL 0 easy, 1 moderate, 2 hard."""
    images, count, scores, need, kind = [], 0, [], NEED[name], NAMES.index(name)
    for i, (names, cut, hidden, boxes, _) in labels.items():
        names, rows = np.array(names, dtype=object), found[i]
        hard = (hidden > HIDDEN[level]) | (cut > CUT[level]) | (boxes[:, 3] - boxes[:, 1] < SMALL[level])
        same, close, care = names == name, names == CLOSE[name], names == 'DontCare'
        gt = np.where(same & ~hard, 0, 1)[same | close]
        det = np.where(rows[:, 3] - rows[:, 1] < SMALL[level], 1, np.where(rows[:, 5] == kind, 0, -1))
        rows, det = rows[det >= 0], det[det >= 0]
        if not len(gt) and not len(det):
            continue
        iou, away = overlaps(rows, boxes[same | close]), overlaps(rows, boxes[care], own=True)
        away = away.max(1) > need if care.any() else np.zeros(len(rows), bool)
        images.append((gt, iou, det, rows[:, 4], away))
        count += int((gt == 0).sum())
        scores += _pair(gt, iou, det, rows[:, 4], -np.inf, (need, True))[1]
    # one threshold for each of the 41 recall positions that is reached
    scores, lows, reached = sorted(scores, reverse=True), [], 0.
    for n, s in enumerate(scores):
        left, right = (n + 1)/count, (n + 2)/count if n < len(scores) - 1 else (n + 1)/count
        if right - reached < reached - left and n < len(scores) - 1:
            continue
        lows.append(s)
        reached += 1/40
    precision = np.zeros(41)
    for n, low in enumerate(lows[:41]):
        true = false = 0
        for gt, iou, det, score, away in images:
            taken, right = _pair(gt, iou, det, score, low, (need, False))
            true += len(right)
            false += int((~taken & (det == 0) & (score >= low) & ~away).sum())
        precision[n] = true/max(true + false, 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return 100*precision[1:].mean()


def by_distance(found, labels, edges=(20, 40), low=.25):
    """Annotated cars and those found, up to 20 m, 20 to 40 m and beyond: the rule of evaluate_distance.py."""
    out = np.zeros((len(edges) + 1, 2), int)
    for i, (names, _, _, boxes, far) in labels.items():
        car = (np.array(names, dtype=object) == 'Car') & (far > 0) & (boxes[:, 2:] > boxes[:, :2]).all(1)
        rows = found[i]
        rows = rows[(rows[:, 4] >= low) & (rows[:, 5] == 0)]
        free, iou = np.ones(car.sum(), bool), overlaps(rows, boxes[car])
        for d in range(len(rows)):
            usable = np.where(free, iou[d], -1) if free.size else np.array([-1.])
            if usable.max() >= .5:
                free[usable.argmax()] = False
        bins = np.digitize(far[car], edges)
        for b in range(len(out)):
            out[b] += [(bins == b).sum(), ((bins == b) & ~free).sum()]
    return out
