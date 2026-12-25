"""The two figures of the report, from kitti_v2/results:  python -m kitti_v2.plot"""
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
BLUE, GREY, INK = '#1F6FB2', '#7A7A7A', '#333333'
SEEDS = (42, 43, 44)


def read(name):
    return json.loads((HERE/f'results/{name}.json').read_text(encoding='utf-8'))


def save(fig, name):
    (HERE/'figures').mkdir(exist_ok=True)
    fig.savefig(HERE/f'figures/{name}.png', dpi=200)
    plt.close(fig)


def int8(quant):
    """Speed-up and loss of accuracy with their 95% intervals, against the limits of plan.md 7."""
    fig, (fast, loss) = plt.subplots(1, 2, figsize=(9, 2.9), layout='constrained', sharey=True)
    names, ticks = dict(openvino='OpenVINO', tflite='TFLite (LiteRT)', onnx='ONNX Runtime'), []
    for y, (runtime, name) in enumerate(names.items()):
        d = quant['decisions'][runtime]
        change = d['loss']['mAP50-95']
        for ax, value, ends, holds, gap in ((fast, d['speed']['value'], d['speed']['interval'], d['Q2'], .03),
                                            (loss, change['difference'], change['interval'], d['Q1'], .035)):
            colour = BLUE if holds else GREY
            ax.plot(ends, [y, y], color=colour, lw=2, solid_capstyle='butt', zorder=3)
            ax.plot(value, y, 'o', ms=8, mfc=colour if holds else 'white', mec=colour, mew=1.8, zorder=4)
            if not holds:
                ax.text(ends[1] + gap, y, 'fails', va='center', fontsize=9, color='#6B6B6B')
        before, after = (quant['milliseconds'][n]['net'] for n in (f'{runtime}_fp32', d['int8']))
        ticks.append(f'{name}\n{before:.1f} → {after:.1f} ms')
    for ax, limit, words in ((fast, 1.3, 'needed: more than 1.3'), (loss, -1, 'limit: −1')):
        ax.plot([limit, limit], [2.5, -.5], color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(limit, -.58, words, ha='center', va='bottom', fontsize=9, color=INK)
    fast.set(xlim=(.9, 2.2), xticks=[1, 1.25, 1.5, 1.75, 2], ylim=(2.5, -.95), yticks=range(3),
             xlabel='Times faster than FP32, 95% interval', title='OpenVINO and TFLite run 1.8 to 1.9 times faster')
    fast.set_yticklabels(ticks)
    loss.set(xlim=(-1.5, .25), xticks=[-1.5, -1, -.5, 0], xlabel='Change in mAP50–95 (points), 95% interval',
             title='Both lose about half a point of accuracy')
    loss.tick_params(axis='y', length=0)
    save(fig, 'int8')


def pairs(ax, left, right, labels, change, title):
    """Runs with the same seed joined by a line, means as bars, the mean difference with its 95% interval."""
    for a, b in zip(left, right):
        ax.plot([0, 1], [a, b], '-o', color=GREY, lw=1, ms=4.5, alpha=.75, zorder=2)
    for x, values in enumerate((left, right)):
        ax.plot([x - .2, x + .2], [np.mean(values)]*2, color=INK, lw=3, solid_capstyle='butt', zorder=3)
    ax.set(xlim=(-.55, 1.55), xticks=[0, 1], ylim=(20, 29.5), yticks=[20, 22, 24, 26, 28], title=title)
    ax.set_xticklabels(labels)
    ax.text(-.45, 29.3, f"{change['difference']:+.1f} points\n({change['interval'][0]:.1f} to {change['interval'][1]:.1f})",
            va='top', fontsize=10)


def split(night, quant):
    """The leak, the input size without the leak, and tracking on seven videos not seen in training."""
    fig, (leak, size, track) = plt.subplots(1, 3, figsize=(9, 3.6), layout='constrained', width_ratios=[1, 1, 1.75])
    with (HERE/'results/leak_by_seed.csv').open(encoding='utf-8') as f:
        runs = {(r['run'], int(r['seed'])): float(r['mAP50-95']) for r in csv.DictReader(f)}
    pairs(leak, *([runs[n, s] for s in SEEDS] for n in ('std320', 'leaky320')), ['Split by\nrecording', 'Random\nsplit'],
          night['leak']['mAP50-95'], 'A random split\ninflates the score')
    pairs(size, *([night['models'][f'std320_{s}_val{w}']['mAP50-95']['value'] for s in SEEDS] for w in (320, 640)),
          ['320\npixels', '640\npixels'], night['size_640_against_320']['mAP50-95'], 'A larger input\nstill helps')
    leak.set_ylabel('mAP50–95 (%)')
    arms = [('std320_42_at320', 'Old recipe\n320 pixels'), ('std320_42_at640', 'Old recipe\n640 pixels'),
            ('openvino_fp32', 'New model\nFP32'), ('openvino_int8', 'New model\nINT8')]
    for x, (name, _) in enumerate(arms):
        found = dict((night['tracking'] | quant['tracking'])[name])
        whole = found.pop('all')['HOTA']
        track.plot(x + np.linspace(-.15, .15, len(found)), [v['HOTA'] for v in found.values()], 'o', ms=4.5, color=GREY,
                   alpha=.75, zorder=2)
        track.plot([x - .27, x + .27], [whole]*2, color=BLUE if x > 1 else INK, lw=3, solid_capstyle='butt', zorder=3)
        track.text(x + .31, whole, f'{whole:.1f}', va='center', fontsize=10)
    track.set(xlim=(-.5, 3.8), xticks=range(4), ylim=(25, 72), yticks=[30, 40, 50, 60, 70], ylabel='HOTA (%)',
              title='INT8 keeps the tracking score\non seven videos not seen in training')
    track.set_xticklabels([t for _, t in arms])
    save(fig, 'split')


def main():
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 11, 'xtick.labelsize': 9,
                         'ytick.labelsize': 9, 'axes.titlelocation': 'left', 'axes.spines.top': False,
                         'axes.spines.right': False})
    night, quant = read('night'), read('quant')
    int8(quant)
    split(night, quant)


if __name__ == '__main__':
    main()
