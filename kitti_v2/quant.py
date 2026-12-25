"""INT8 against FP32 on this computer: the decisions Q1 and Q2 of kitti_v2/plan.md, about half an hour.

    python -m kitti_v2.quant MODELS.zip          # all three steps below; finished ones are kept

    pick    the three INT8 versions for ONNX Runtime on 500 training images; the choice goes into freeze.json
    test    all models on the held-out images
    time    ten rounds, each model alone; then the decisions, and the videos for the fastest INT8 model that passed

MODELS.zip comes from "python -m kitti_v2.export". Everything lands in work/kitti_v2.
"""
import csv
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from kitti_v2 import detect, infer, night, score, timing, tracks, train

WORK = detect.WORK
MODELS, FREEZE = WORK/'models', WORK/'freeze.json'
VERSIONS = ('onnx_int8_a', 'onnx_int8_b', 'onnx_int8_c')
LOSS, GAIN = 1., 1.3                              # Q1: points of mAP50-95 at most lost; Q2: times faster at least
ROUNDS, FEW = 10, 3


def save(path, content):
    path.write_text(json.dumps(content, indent=1) + '\n', encoding='utf-8')


def unpack(archive):
    """{name: file}, checked against the fingerprints and against the weights trained here."""
    if not (MODELS/'models.json').is_file():
        MODELS.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                if Path(n).name == n:                 # flat names only
                    (MODELS/n).write_bytes(z.read(n))
    record = json.loads((MODELS/'models.json').read_text(encoding='utf-8'))
    if record['weights'] != detect.digest(night.weights('std640')):
        raise SystemExit('These models were not made from the weights trained on this computer')
    files = {n: MODELS/m['file'] for n, m in record['models'].items()}
    wrong = [n for n, f in files.items() if detect.digest(f) != record['models'][n]['sha256']]
    if wrong:
        raise SystemExit(f'Changed since the export: {wrong}')
    return files, {n: m['megabytes'] for n, m in record['models'].items()}


def pick(files):
    """The fastest version whose mAP50-95 is at most LOSS points below FP32; if none is, the one that loses least."""
    if FREEZE.is_file():
        return json.loads(FREEZE.read_text(encoding='utf-8'))['choice']
    names = ('onnx_fp32', *VERSIONS)
    detect.everything([(n, files[n], infer.DEPLOY, 'pick') for n in names])
    ap = {n: float(score.points(a.ap())[1]) for n, a in night.arms(names, 'pick').items()}
    rows = timing.rounds({n: files[n] for n in names}, FEW)
    ms = {n: float(np.median([r['net'] for r in rows if r['name'] == n])) for n in names}
    loss = {n: ap['onnx_fp32'] - ap[n] for n in VERSIONS}
    good = [n for n in VERSIONS if loss[n] <= LOSS]
    choice = min(good, key=ms.get) if good else min(VERSIONS, key=loss.get)
    save(FREEZE, dict(choice=choice, map=ap, milliseconds=ms, models={n: detect.digest(f) for n, f in files.items()}))
    print('On training images: ' + ', '.join(f'{n} {ap[n]:.2f} at {ms[n]:.1f} ms' for n in names) + f'. Chosen: {choice}')
    return choice


def faster(rows, slow, fast, key='net'):
    """How many times faster, from the medians over the rounds, with the interval from resampling whole rounds."""
    a, b = (np.array([r[key] for r in sorted(rows, key=lambda r: r['round']) if r['name'] == n]) for n in (slow, fast))
    drawn = np.random.default_rng(score.SEED).integers(0, len(a), (score.TIMES, len(a)))
    return dict(value=round(float(np.median(a)/np.median(b)), 3),
                interval=score.interval(np.median(a[drawn], 1)/np.median(b[drawn], 1)))


def other_devices(files):
    """OpenVINO on the graphics unit and the NPU, where this computer has them. Description only, so no error stops it."""
    out = {}
    try:
        infer.runner(files['openvino_fp32'])                                  # puts the runtimes on the path
        import openvino
        found = openvino.Core().available_devices
    except Exception as error:
        return dict(error=str(error)[:300])
    for device in ('GPU', 'NPU'):
        if any(d.split('.')[0] == device for d in found):
            names = ('openvino_fp32', 'openvino_int8')
            try:
                rows = timing.rounds({n: files[n] for n in names}, FEW, device=device)
                out[device] = {n: float(np.median([r['net'] for r in rows if r['name'] == n])) for n in names}
            except SystemExit as error:
                out[device] = str(error)[:300]
    return out


def ready():
    """Nothing is timed on battery, with the screen off or asleep: this computer ran at half its speed for hours of the
    night in which the models were trained (plan.md 10)."""
    train.stay_awake(screen=True)
    if timing.on_battery():
        raise SystemExit('Connect the power adapter and give the same command again. Finished steps are kept.')


def main(archive):
    table = WORK/'timing.csv'
    if not table.is_file():
        ready()
    files, sizes = unpack(archive)
    pairs = dict(onnx=('onnx_fp32', pick(files)), openvino=('openvino_fp32', 'openvino_int8'),
                 tflite=('tflite_fp32', 'tflite_int8'))
    detect.everything([(n, f, infer.DEPLOY, 'test') for n, f in files.items()], at_once=3)
    if not table.is_file():
        ready()
        rows = timing.rounds(files | dict(pytorch=night.weights('std640')), ROUNDS)
        with table.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    with table.open(encoding='utf-8', newline='') as f:
        rows = [dict(r, round=int(r['round']), net=float(r['net']), whole=float(r['whole'])) for r in csv.DictReader(f)]

    arms = night.arms([*files, 'std640'], 'test')
    drawn = score.resample(arms)
    decisions = {}
    for runtime, (before, after) in pairs.items():
        q1 = night.compare([after], [before], arms, drawn)
        q2 = faster(rows, before, after)
        decisions[runtime] = dict(int8=after, loss=q1, speed=q2, Q1=q1['mAP50-95']['interval'][0] > -LOSS,
                                  Q2=q2['interval'][0] > GAIN)
    ms = {n: {k: round(float(np.median([r[k] for r in rows if r['name'] == n])), 2) for k in ('net', 'whole')}
          for n in {r['name'] for r in rows}}
    passed = [r for r, d in decisions.items() if d['Q1']]
    result = dict(decisions=decisions, milliseconds=ms, megabytes=sizes, other_devices=other_devices(files),
                  models={n: night.line(a, drawn[n]) for n, a in arms.items()})
    save(WORK/'quant.json', result)
    if passed:
        best = min(passed, key=lambda r: ms[decisions[r]['int8']]['net'])
        chosen = pairs[best]
        detect.everything([(n, files[n], infer.DEPLOY, v) for n in chosen for v in detect.VIDEOS], at_once=3)
        result |= dict(best=best, tracking=tracks.evaluate(chosen), kitti_ap=night.official(chosen))
        save(WORK/'quant.json', result)

    print(f"\n{'model':<16}{'MB':>6}{'net ms':>8}{'all ms':>8}{'mAP50':>8}{'mAP50-95':>10}")
    for n in sorted(arms):
        m, t = result['models'][n], ms.get(dict(std640='pytorch').get(n, n))
        print(f"{n:<16}{sizes.get(n, 0):>6.1f}{t['net']:>8.1f}{t['whole']:>8.1f}{m['mAP50']['value']:>8.1f}{m['mAP50-95']['value']:>10.1f}")
    for r, d in decisions.items():
        a, b = d['loss']['mAP50-95'], d['speed']
        print(f"{r:<9} Q1 {'holds' if d['Q1'] else 'fails'}: {a['difference']:+.2f} points, {a['interval'][0]:+.2f} to {a['interval'][1]:+.2f};"
              f"  Q2 {'holds' if d['Q2'] else 'fails'}: {b['value']:.2f} times faster, {b['interval'][0]:.2f} to {b['interval'][1]:.2f}")
    if passed:
        print('Tracking, HOTA: ' + ', '.join(f"{n} {v['all']['HOTA']:.2f}" for n, v in result['tracking'].items()))
    if result['other_devices']:
        print(f"OpenVINO elsewhere, net ms: {result['other_devices']}")
    print(f"All numbers: {WORK/'quant.json'}, {table}, {FREEZE}")


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
