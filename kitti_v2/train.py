"""The seven training runs of kitti_v2/plan.md on this computer's CPU, about nine hours in all.

    python -m kitti_v2.train WEIGHTS [RUN ...]     # WEIGHTS: the COCO weights yolo26n.pt; all runs, or those named

A finished run is skipped and a stopped one goes on from its last epoch, so the same command can be given again.
The held-out images are never read here. The last epoch is kept: choosing the best one would use them.
"""
import ctypes
import hashlib
import json
import os
import platform
import sys
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

WORK = Path('work/kitti_v2')
WEIGHTS_SHA = '9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'
SOURCE = 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt'
OLD = dict(imgsz=320, epochs=10, batch=4)              # the recipe behind the numbers of the old README
SEEDS = (42, 43, 44)
RUNS = dict(std640=dict(data='std', imgsz=640, epochs=30, batch=16, seed=42))
for _seed in SEEDS:
    RUNS |= {f'{d}320_{_seed}': dict(data=d, seed=_seed, **OLD) for d in ('std', 'leaky')}
COST = {320: 1., 640: 4.4}                            # time of one epoch, only for the expected finish


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(url, limit=180):
    """The bytes behind URL, or an OSError when it takes longer than LIMIT seconds."""
    began, parts = time.time(), []
    with urllib.request.urlopen(url, timeout=30) as source:
        while part := source.read(1 << 16):
            parts.append(part)
            if time.time() - began > limit:
                raise OSError(f'only {sum(map(len, parts))/1e6:.1f} MB in {limit} seconds')
    return b''.join(parts)


def coco(path, work=None):
    """The COCO weights that every run starts from: PATH if its fingerprint is right, else a download. Without a
    connection PATH is used as it is; done.json records which weights a run started from."""
    path, kept = Path(path), Path(work or WORK)/'yolo26n.pt'
    for p in (path, kept):
        if p.is_file() and sha(p) == WEIGHTS_SHA:
            return p
    print('Downloading yolo26n.pt (5.5 MB), three minutes at most', flush=True)
    try:
        content = fetch(SOURCE)
        if hashlib.sha256(content).hexdigest() == WEIGHTS_SHA:
            kept.write_bytes(content)
            return kept
        problem = 'another file came back'
    except OSError as error:
        problem = str(error)
    if not path.is_file():
        raise SystemExit(f'No COCO weights: {path} does not exist, and the download failed ({problem})')
    print(f'The download failed ({problem}). Starting from {path}, fingerprint {sha(path)[:8]}')
    return path


def stay_awake(screen=False):
    """Windows does not go to sleep while this process runs, nor turn off the SCREEN if asked. No setting is changed."""
    if os.name == 'nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | (0x00000002 if screen else 0))


def yolo():
    os.environ.update(YOLO_OFFLINE='true', YOLO_CONFIG_DIR=str((WORK/'config').resolve()))
    (WORK/'config').mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS
    if SETTINGS.get('sync'):
        SETTINGS.update(sync=False)                    # no usage statistics
    return YOLO


def epochs_done(last):
    """Epochs in a checkpoint: 0 without a usable one, -1 when training ended and the optimizer was taken out."""
    import torch
    if not last.is_file():
        return 0
    try:
        epoch = torch.load(last, map_location='cpu', weights_only=False)['epoch']
    except Exception as error:                         # cut short while it was written
        print(f'{last} cannot be read ({type(error).__name__}); this run starts again')
        return 0
    return -1 if epoch < 0 else epoch + 1


def finish_time(name, epoch, seconds, names):
    """When all runs will be done, if every epoch goes on as fast as the last one."""
    left = COST[RUNS[name]['imgsz']]*(RUNS[name]['epochs'] - epoch)
    left += sum(COST[RUNS[n]['imgsz']]*RUNS[n]['epochs'] for n in names[names.index(name) + 1:]
                if not (WORK/'runs'/n/'done.json').is_file())
    return datetime.now() + timedelta(seconds=seconds/COST[RUNS[name]['imgsz']]*left)


def train(name, weights, names, **extra):
    YOLO = yolo()
    import torch
    import ultralytics
    run, folder = RUNS[name] | extra, WORK/'runs'/name
    done, last = folder/'done.json', folder/'weights/last.pt'
    if done.is_file():
        print(f'{name}: already trained')
        return
    began, state = time.time(), epochs_done(last)
    start = sha(weights) if Path(weights).is_file() else str(weights)

    def report(trainer):
        if trainer.epoch < trainer.epochs:             # the call after the last epoch only repeats it
            when = finish_time(name, trainer.epoch + 1, trainer.epoch_time, names)
            print(f'\n[{name}] epoch {trainer.epoch + 1}/{trainer.epochs}: {trainer.epoch_time/60:.1f} min. '
                  f'All runs should be done around {when:%m-%d %H:%M}.\n', flush=True)

    if state >= 0:
        model = YOLO(str(last if state else weights))
        model.add_callback('on_fit_epoch_end', report)
        if state:
            model.train(resume=True)
        else:
            settings = {k: v for k, v in run.items() if k != 'data'}
            model.train(data=str(WORK/f"{run['data']}.yaml"), device='cpu', workers=0, val=False, plots=False,
                        project=str((WORK/'runs').resolve()), name=name, exist_ok=True, **settings)
    if epochs_done(last) != -1:
        raise SystemExit(f'{name} did not finish; give the same command again')
    record = dict(run=name, settings=run, weights=sha(last), start=start, resumed=bool(state),
                  hours=round((time.time() - began)/3600, 3), finished=datetime.now().isoformat(timespec='seconds'),
                  python=platform.python_version(), torch=torch.__version__, ultralytics=ultralytics.__version__,
                  cpu=platform.processor())
    done.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(f'{name}: done, {last}')


def main(weights, *names):
    names = list(names or RUNS)
    if unknown := set(names) - set(RUNS):
        raise SystemExit(f'Unknown runs: {sorted(unknown)}. There are {list(RUNS)}')
    if not (WORK/'prepare.json').is_file():
        raise SystemExit('Run "python -m kitti_v2.data prepare KITTI" first')
    stay_awake()
    weights = coco(weights)
    for name in names:
        train(name, weights, names)
    print(f'\nAll {len(names)} runs are done.')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
