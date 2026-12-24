"""Detection without PyTorch: resize, run, decode, suppress. Every model goes through these same steps.

    python -m kitti_v2.infer MODEL IMAGE [OUT.jpg]      # draw what the model finds in one image

MODEL is an .onnx or .tflite file, an OpenVINO .xml file, or a .pt file; only the last needs PyTorch. The exported
models have one input, 1 x 3 x height x width in RGB from 0 to 1, and one output, 1 x (4 + classes) x anchors.
"""
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

NAMES = ('Car', 'Pedestrian', 'Cyclist')
DEPLOY = (192, 640)                               # height, width: KITTI images are 3.3 times as wide as high
RUNTIMES = Path('work/kitti_v2/runtimes')         # ONNX Runtime, OpenVINO and LiteRT, kept apart from the main packages


def letterbox(image, shape, side=None):
    """BGR image to an RGB canvas of SHAPE, centred on grey; with the scales and offsets that undo it.

    SIDE makes the longer side that long and leaves the rest of the canvas grey, as "yolo val" does.
    """
    h, w = image.shape[:2]
    if side:
        nh, nw = (min(math.ceil(x*(side/max(h, w))), side) for x in (h, w))
    else:
        nh, nw = (round(x*min(shape[0]/h, shape[1]/w)) for x in (h, w))
    if (nh, nw) != (h, w):
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = round((shape[0] - nh)/2 - .1), round((shape[1] - nw)/2 - .1)
    canvas = np.full((*shape, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = image
    return canvas[..., ::-1], (nw/w, nh/h, left, top, w, h)


def tensor(canvas):
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], np.float32)/255


def runner(path, shape=DEPLOY, threads=4, device='CPU'):
    """The model in PATH as a function from the input tensor to (4 + classes) x anchors: centre x, centre y, width and
    height in pixels of the canvas, then one score per class. DEVICE is for OpenVINO: CPU, GPU or NPU."""
    path = Path(path)
    if RUNTIMES.is_dir() and str(RUNTIMES.resolve()) not in sys.path:
        sys.path.insert(0, str(RUNTIMES.resolve()))
    if path.suffix == '.onnx':
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        name = session.get_inputs()[0].name
        return lambda x: session.run(None, {name: x})[0][0]
    if path.suffix == '.xml':
        import openvino
        how = {'PERFORMANCE_HINT': 'LATENCY'}
        if device == 'CPU':                       # f32: a CPU that knows bf16 would quietly use it
            how |= {'INFERENCE_NUM_THREADS': threads, 'INFERENCE_PRECISION_HINT': 'f32'}
        model = openvino.Core().compile_model(str(path), device, how)
        request = model.create_infer_request()
        return lambda x: request.infer({0: x})[0][0].copy()
    if path.suffix == '.tflite':
        from ai_edge_litert.interpreter import Interpreter
        lite = Interpreter(str(path), num_threads=threads)
        lite.allocate_tensors()
        source, target = lite.get_input_details()[0]['index'], lite.get_output_details()[0]['index']

        def run(x):
            lite.set_tensor(source, x)
            lite.invoke()
            y = lite.get_tensor(target)[0]
            y[:4] *= np.array([shape[1], shape[0]]*2, np.float32)[:, None]      # LiteRT files hold boxes from 0 to 1
            return y
        return run
    if path.suffix == '.pt':
        import torch
        from ultralytics import YOLO
        model = YOLO(str(path)).model.float().eval()
        model.end2end = False                     # the head that is followed by suppression, as in the exported files
        model.fuse(verbose=False)
        torch.set_num_threads(threads)

        def run(x):
            with torch.inference_mode():
                y = model(torch.from_numpy(x))
            return (y[0] if isinstance(y, (list, tuple)) else y)[0].numpy()
        return run
    raise SystemExit(f'Unknown kind of model: {path}')


def suppress(boxes, scores, classes, overlap, limit):
    """Rows to keep, best score first: a box goes when it overlaps a better one of its class by more than OVERLAP."""
    order = np.argsort(-scores, kind='stable')
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1)*(y2 - y1)
    keep = []
    while order.size and len(keep) < limit:
        i, rest = order[0], order[1:]
        keep.append(i)
        w = np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])
        h = np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])
        inside = w.clip(0)*h.clip(0)
        order = rest[(inside <= overlap*(area[i] + area[rest] - inside)) | (classes[rest] != classes[i])]
    return np.array(keep, int)


def decode(raw, place, low=.25, overlap=.5, limit=100, several=False, clip=True):
    """Rows of x1, y1, x2, y2, score, class in pixels of the original image, best score first.

    SEVERAL lets one anchor report more than one class, as mAP is usually computed; otherwise only its best class.
    CLIP cuts boxes at the edge of the image, where the annotated ones end too.
    """
    scores = raw[4:]
    if several:
        classes, anchors = np.nonzero(scores > low)
    else:
        anchors = np.flatnonzero(scores.max(0) > low)
        classes = scores[:, anchors].argmax(0)
    found = scores[classes, anchors]
    x, y, w, h = raw[:4, anchors]
    boxes = np.stack([x - w/2, y - h/2, x + w/2, y + h/2], 1)
    keep = suppress(boxes, found, classes, overlap, limit)
    across, down, left, top, width, height = place
    boxes = (boxes[keep] - [left, top, left, top])/[across, down, across, down]
    if clip:
        boxes = boxes.clip(0, [width, height, width, height])
    return np.column_stack([boxes, found[keep], classes[keep]]).astype(np.float32)


def main(model, image, out='detections.jpg'):
    picture = cv2.imread(image)
    if picture is None:
        raise SystemExit(f'Cannot read {image}')
    run = runner(model)
    canvas, place = letterbox(picture, DEPLOY)
    run(tensor(canvas))                           # the first call sets things up
    began = time.perf_counter()
    canvas, place = letterbox(picture, DEPLOY)
    rows = decode(run(tensor(canvas)), place)
    took = (time.perf_counter() - began)*1000
    for x1, y1, x2, y2, score, kind in rows:
        print(f'{NAMES[int(kind)]:<11}{score:.2f}  {x1:.0f} {y1:.0f} {x2:.0f} {y2:.0f}')
        corner = int(x1), int(y1)
        cv2.rectangle(picture, corner, (int(x2), int(y2)), (0, 170, 0), 2)
        cv2.putText(picture, f'{NAMES[int(kind)]} {score:.2f}', (corner[0], max(12, corner[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 170, 0), 1, cv2.LINE_AA)
    cv2.imwrite(out, picture)
    print(f'{len(rows)} objects in {took:.1f} ms, drawn in {out}')


if __name__ == '__main__':
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
