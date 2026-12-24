"""What follows the training and needs no export, about half an hour (kitti_v2/plan.md 5, 7 and 8).

    python -m kitti_v2.night

Detections of the trained models on the held-out images and videos; a check of the scoring against "yolo val"; what the
leak was worth; the findings of the old README on the clean split; and kitti_v2_pack.zip, from which the small models
are made. Finished detections are kept, so the command can be given again. Everything lands in work/kitti_v2.
"""
import importlib.util
import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from kitti_v2 import data, detect, infer, score, tracks, train

WORK = detect.WORK
SMALL, BIG = (128, 320), (224, 640)               # the canvas of predict() and track() at imgsz 320 and 640
VAL = {320: (128, 352), 640: (224, 672)}          # the canvas of "yolo val", which leaves a grey edge on both sides
CLOSE = .3                                        # points of mAP50-95 between this scoring and "yolo val"


def weights(name):
    return WORK/'runs'/name/'weights/last.pt'


def jobs():
    """Names with _val follow the steps of "yolo val", for the comparison with the old README; the others are cut at the
    edge of the image and used for everything else."""
    out = [('std640', weights('std640'), infer.DEPLOY, 'test'), ('std640_val640', weights('std640'), VAL[640], 'test'),
           ('std320_42_at320', weights('std320_42'), SMALL, 'test'), ('std320_42_at640', weights('std320_42'), BIG, 'test')]
    for s in train.SEEDS:
        out += [(f'std320_{s}_val{size}', weights(f'std320_{s}'), shape, 'test') for size, shape in VAL.items()]
        out += [(f'{d}320_{s}_at320', weights(f'{d}320_{s}'), SMALL, 'eval') for d in ('leaky', 'std')]
    for v in detect.VIDEOS:
        out += [('std320_42_at320', weights('std320_42'), SMALL, v), ('std320_42_at640', weights('std320_42'), BIG, v),
                ('std640', weights('std640'), infer.DEPLOY, v)]
    return out


def arms(names, group):
    """{name: score.Arm} on a group of images."""
    images = detect.members(group)
    drive = {r['image']: r['drive'] for r in data.table()}
    number = {d: n for n, d in enumerate(sorted({drive[i] for i in images}))}
    objects = score.truth(WORK, images)
    return {n: score.Arm(detect.load(n, group), objects, {i: number[drive[i]] for i in images}) for n in names}


def check_scoring():
    """The same model scored here and by Ultralytics. The plan stops everything if they disagree."""
    (WORK/'test.txt').write_text(''.join(f'{(WORK/"images").resolve().as_posix()}/{i}.png\n'
                                         for i in detect.members('test')), encoding='utf-8')
    (WORK/'test.yaml').write_text((WORK/'std.yaml').read_text(encoding='utf-8').replace('val: check.txt', 'val: test.txt'),
                                  encoding='utf-8')
    result = train.yolo()(str(weights('std640'))).val(
        data=str(WORK/'test.yaml'), imgsz=640, batch=4, device='cpu', workers=0, plots=False, verbose=False,
        project=str((WORK/'runs').resolve()), name='yolo_val', exist_ok=True)
    theirs = [100*float(result.box.map50), 100*float(result.box.map)]
    ours = [float(x) for x in score.points(arms(['std640_val640'], 'test')['std640_val640'].ap())]
    print(f'mAP50 and mAP50-95: {ours[0]:.2f}, {ours[1]:.2f} here; {theirs[0]:.2f}, {theirs[1]:.2f} by "yolo val"')
    if abs(ours[1] - theirs[1]) > CLOSE:
        raise SystemExit(f'They differ by more than {CLOSE} points. Nothing is scored until this is understood.')
    return dict(here=ours, yolo_val=theirs)


def line(arm, drawn):
    """One model: mAP and AP per class in per cent, with intervals."""
    ap, (low50, low) = arm.ap(), score.points(drawn)
    out = {k: dict(value=round(float(v), 2), interval=score.interval(d))
           for k, v, d in zip(('mAP50', 'mAP50-95'), score.points(ap), (low50, low))}
    for k, name in enumerate(data.NAMES):
        out[name] = {'AP50': round(100*float(ap[k, 0]), 2), 'AP50-95': round(100*float(ap[k].mean()), 2)}
    return out


def compare(a, b, scored, drawn):
    """Mean of the models A minus mean of the models B, in points, with the paired interval."""
    out = {}
    for n, key in enumerate(('mAP50', 'mAP50-95')):
        now = [np.mean([score.points(scored[x].ap())[n] for x in side]) for side in (a, b)]
        gap = np.mean([score.points(drawn[x])[n] for x in a], 0) - np.mean([score.points(drawn[x])[n] for x in b], 0)
        out[key] = dict(first=round(float(now[0]), 2), second=round(float(now[1]), 2),
                        difference=round(float(now[0] - now[1]), 2), interval=score.interval(gap),
                        by_seed=[round(float(score.points(scored[x].ap())[n] - score.points(scored[y].ap())[n]), 2)
                                 for x, y in zip(a, b)])
    return out


def _official(found, labels, name, level):
    return round(score.official(found, labels, name, level), 2)


def official(names, group='test'):
    """KITTI's 2D AP for every class: easy, moderate, hard."""
    labels = {i: score.annotations(detect.kitti()/f'training/label_2/{i}.txt') for i in detect.members(group)}
    with ProcessPoolExecutor(8, mp_context=get_context('spawn')) as pool:
        todo = {n: {c: [pool.submit(_official, detect.load(n, group), labels, c, k) for k in range(3)]
                    for c in data.NAMES} for n in names}
        return {n: {c: [f.result() for f in fs] for c, fs in v.items()} for n, v in todo.items()}


def pack():
    """The weights to export and the calibration images, ready resized, in one file of about 25 MB."""
    out = WORK/'kitti_v2_pack.zip'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(weights('std640'), 'std640.pt')
        for i, path in detect.files('calib').items():
            canvas = infer.letterbox(cv2.imread(str(path)), infer.DEPLOY)[0]
            z.writestr(f'calib/{i}.jpg', cv2.imencode('.jpg', canvas[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        for f in [WORK/'prepare.json', WORK/'night.json', *sorted((WORK/'runs').glob('*/done.json')),
                  *sorted((WORK/'runs').glob('*/results.csv'))]:
            z.write(f, f.relative_to(WORK).as_posix())
    return out


def main():
    began = time.time()
    missing = [n for n in train.RUNS if not (WORK/'runs'/n/'done.json').is_file()]
    if missing:
        raise SystemExit(f'Not trained yet: {missing}')
    detect.everything(jobs())
    result = {}

    def keep(**parts):
        result.update(parts)
        (WORK/'night.json').write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    keep(scoring=check_scoring())
    leaky, clean = ([f'{d}320_{s}_at320' for s in train.SEEDS] for d in ('leaky', 'std'))
    half = arms(leaky + clean, 'eval')
    keep(leak=compare(leaky, clean, half, score.resample(half)))
    small, big = ([f'std320_{s}_val{z}' for s in train.SEEDS] for z in (320, 640))
    whole = arms(small + big + ['std640_val640', 'std640'], 'test')
    drawn = score.resample(whole)
    keep(models={n: line(a, drawn[n]) for n, a in whole.items()}, size_640_against_320=compare(big, small, whole, drawn))
    labels = {i: score.annotations(detect.kitti()/f'training/label_2/{i}.txt') for i in detect.members('test')}
    followed = ('std320_42_at320', 'std320_42_at640', 'std640')
    keep(cars_by_distance={n: score.by_distance(detect.load(n, 'test', 'use'), labels).tolist() for n in followed},
         kitti_ap=official(['std640']))
    pack()
    if importlib.util.find_spec('trackeval'):
        keep(tracking=tracks.evaluate(followed))
    else:
        print('TrackEval is not installed, so the videos are not scored:\n'
              '    pip install git+https://github.com/JonathonLuiten/TrackEval.git')
    archive = pack()

    leak, size = result['leak']['mAP50-95'], result['size_640_against_320']['mAP50-95']
    best = result['models']['std640']
    print(f"""
L   leak, mAP50-95 on the same images: {leak['first']:.1f} with neighbours in training, {leak['second']:.1f} without,
    difference {leak['difference']:+.1f} points, interval {leak['interval'][0]:+.1f} to {leak['interval'][1]:+.1f}
640 against 320 pixels, clean split: {size['first']:.1f} and {size['second']:.1f}, difference {size['difference']:+.1f}
std640: mAP50 {best['mAP50']['value']:.1f}, mAP50-95 {best['mAP50-95']['value']:.1f}
tracking, HOTA on seven unseen videos: """ + ', '.join(
        f"{n} {v['all']['HOTA']:.1f}" for n, v in result.get('tracking', {}).items()) + f"""

All numbers: {WORK/'night.json'}
For the export: {archive} ({archive.stat().st_size/1e6:.0f} MB), {(time.time() - began)/60:.0f} minutes in all""")


if __name__ == '__main__':
    main()
