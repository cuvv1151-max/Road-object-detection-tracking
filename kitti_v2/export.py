"""From the trained weights to nine small models (kitti_v2/plan.md 6). Linux only: LiteRT cannot be exported on Windows.

    pip install -r kitti_v2/requirements-export.txt
    python -m kitti_v2.export kitti_v2_pack.zip OUT       # models, models.json, and OUT.zip to take back

The pack holds std640.pt and 300 training images already resized to 192 x 640; "python -m kitti_v2.night" makes it.
"""
import json
import os
import shutil
import sys
import zipfile
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

from kitti_v2 import detect, infer

NAMES = infer.NAMES


def decode_nodes(graph, head):
    """The end of the network: the last convolutions of the detection head and everything that follows them."""
    users = defaultdict(list)
    for n in graph.node:
        for i in n.input:
            users[i].append(n)
    found, todo = set(), [n for n in graph.node if head.match(n.name)]
    while todo:
        n = todo.pop()
        if n.name not in found:
            found.add(n.name)
            todo += [u for o in n.output for u in users[o]]
    return found


def quantize_onnx(source, target, images, whole, unsigned):
    """INT8 with ONNX Runtime: WHOLE all layers up to the end of the head, otherwise only the convolutions;
    UNSIGNED activations from 0 to 255, otherwise -128 to 127. Weights are signed, one scale per channel."""
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
    from ultralytics.utils.export.engine import head_output_pattern
    graph = onnx.load(source).graph
    head = head_output_pattern(graph)
    last = decode_nodes(graph, head)
    skip = sorted(last) if whole else \
        [n.name for n in graph.node if n.op_type not in ('Conv', 'Gemm', 'MatMul') or head.match(n.name)]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.left = iter(images)

        def get_next(self):
            x = next(self.left, None)
            return None if x is None else {graph.input[0].name: x}
    quantize_static(str(source), str(target), Reader(), nodes_to_exclude=skip, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8 if unsigned else QuantType.QInt8)


def export(pack, out):
    os.environ.setdefault('YOLO_OFFLINE', 'true')
    from ultralytics import YOLO
    out = Path(out).resolve()
    if out.exists():
        raise SystemExit(f'{out} exists already')
    work = out/'work'
    (work/'images').mkdir(parents=True)
    with zipfile.ZipFile(pack) as z:
        (work/'std640.pt').write_bytes(z.read('std640.pt'))
        for n in sorted(z.namelist()):
            if n.startswith('calib/') and n.endswith('.jpg'):
                (work/'images'/Path(n).name).write_bytes(z.read(n))
    pictures = sorted((work/'images').iterdir())
    images = [infer.tensor(cv2.imread(str(p))[..., ::-1]) for p in pictures]
    if {x.shape for x in images} != {(1, 3, *infer.DEPLOY)}:
        raise SystemExit('The calibration images do not have the size of the model')
    calib = work/'calib.yaml'
    calib.write_text(f'path: "{work.as_posix()}"\ntrain: images\nval: images\nnames:\n'
                     + ''.join(f'  {i}: {n}\n' for i, n in enumerate(NAMES)), encoding='utf-8')

    def ultralytics(name, **how):
        shutil.copyfile(work/'std640.pt', work/f'{name}.pt')
        made = Path(YOLO(str(work/f'{name}.pt')).export(imgsz=infer.DEPLOY, batch=1, device='cpu', **how))
        return made if made.is_absolute() else Path.cwd()/made
    int8 = dict(quantize=8, data=str(calib))
    shutil.move(ultralytics('onnx_fp32', format='onnx'), out/'onnx_fp32.onnx')
    for name, whole, unsigned in (('onnx_int8_a', False, False), ('onnx_int8_b', False, True), ('onnx_int8_c', True, True)):
        quantize_onnx(out/'onnx_fp32.onnx', out/f'{name}.onnx', images, whole, unsigned)
    for name, how in (('openvino_fp32', {}), ('openvino_int8', int8)):
        folder = ultralytics(name, format='openvino', **how)
        for f in folder.iterdir():
            if f.suffix in ('.xml', '.bin'):
                shutil.move(f, out/f'{name}{f.suffix}')
    for name, how in (('tflite_fp32', {}), ('tflite_int8', int8), ('tflite_w8', dict(quantize='w8a32'))):
        shutil.move(ultralytics(name, format='litert', **how), out/f'{name}.tflite')

    models = {}
    for f in sorted(p for p in out.iterdir() if p.suffix in ('.onnx', '.xml', '.tflite')):
        parts = [f] + ([f.with_suffix('.bin')] if f.suffix == '.xml' else [])
        models[f.stem] = dict(file=f.name, sha256=detect.digest(f), megabytes=round(sum(p.stat().st_size for p in parts)/1e6, 2))
    tools = {p: version(p) for p in ('ultralytics', 'torch', 'onnx', 'onnxruntime', 'openvino', 'nncf', 'litert-torch',
                                     'ai-edge-litert', 'ai-edge-quantizer')}
    record = dict(weights=detect.digest(work/'std640.pt'), calibration_images=len(images), models=models, tools=tools)
    (out/'models.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')

    # every file must give what the weights give, apart from the rounding of the INT8 ones
    runs = {n: infer.runner(out/m['file'], threads=2) for n, m in models.items()} | {'weights': infer.runner(work/'std640.pt', threads=2)}
    for n, run in runs.items():
        gaps = [np.abs(run(x) - runs['weights'](x))[4:].max() for x in images[:8]]
        print(f'{n:<16}largest difference of a score on 8 images: {max(gaps):.4f}')
        if n.endswith('fp32') and max(gaps) > .01:
            raise SystemExit(f'{n} does not agree with the weights')
    shutil.rmtree(work)
    archive = shutil.make_archive(str(out), 'zip', out)
    print(f'{len(models)} models in {archive}, {Path(archive).stat().st_size/1e6:.0f} MB')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    export(*sys.argv[1:])
