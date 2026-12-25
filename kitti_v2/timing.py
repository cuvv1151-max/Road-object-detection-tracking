"""Milliseconds per image, one model at a time in a process of its own (kitti_v2/plan.md 6).

    python -m kitti_v2.timing MODEL [DEVICE]       # one visit: 20 images to warm up, then 100; prints a line of JSON
"""
import ctypes
import json
import os
import random
import subprocess
import sys
import time

import cv2
import numpy as np

from kitti_v2 import detect, infer

IMAGES, WARM, THREADS = 100, 20, 4


class Power(ctypes.Structure):
    """SYSTEM_POWER_STATUS of Windows."""
    _fields_ = [(n, ctypes.c_ubyte) for n in ('line', 'flag', 'percent', 'saver')] + \
               [(n, ctypes.c_ulong) for n in ('left', 'full')]


def on_battery():
    """True when Windows says that the power adapter is not connected: the processor is slower then."""
    if os.name != 'nt':
        return False
    now = Power()
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(now))) and now.line == 0


def visit(model, device='CPU'):
    pictures = [cv2.imread(str(p)) for p in list(detect.files('pick').values())[:IMAGES]]
    net, only, whole = infer.runner(model, threads=THREADS, device=device), [], []
    for n in range(-WARM, len(pictures)):
        a = time.perf_counter()
        canvas, place = infer.letterbox(pictures[n], infer.DEPLOY)
        x = infer.tensor(canvas)
        b = time.perf_counter()
        raw = net(x)
        c = time.perf_counter()
        infer.decode(raw, place)
        d = time.perf_counter()
        if n >= 0:
            only.append(1000*(c - b))
            whole.append(1000*(d - a))
    return dict(net=round(float(np.median(only)), 3), whole=round(float(np.median(whole)), 3))


def rounds(models, times, seed=detect.DRAW, device='CPU'):
    """MODELS {name: file}. Every round visits all of them once, in a new random order. Rows of round, name, net, whole."""
    rng, rows = random.Random(seed), []
    for r in range(times):
        for name in rng.sample(list(models), len(models)):
            done = subprocess.run([sys.executable, '-m', 'kitti_v2.timing', str(models[name]), device],
                                  capture_output=True, text=True, encoding='utf-8')
            if done.returncode:
                raise SystemExit(f'{name} on {device}: ' + done.stderr.strip()[-600:])
            rows.append(dict(round=r, name=name, **json.loads(done.stdout.strip().splitlines()[-1])))
        print(f'timing round {r + 1}/{times}: ' + ', '.join(f"{x['name']} {x['net']:.1f}" for x in rows if x['round'] == r),
              flush=True)
    return rows


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    print(json.dumps(visit(*sys.argv[1:])))
