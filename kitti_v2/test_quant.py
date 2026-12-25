"""Groups of images, saved detections, tracking, and the choice and decisions about the INT8 models."""
import csv
import importlib.util
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from kitti_v2 import data, detect, infer, night, quant, timing, tracks, train
from kitti_v2.test_data import small

ULTRALYTICS = importlib.util.find_spec('ultralytics')
TRACKEVAL = importlib.util.find_spec('trackeval')
MATPLOTLIB = importlib.util.find_spec('matplotlib')


class Groups(unittest.TestCase):
    def test_images_for_the_quantization_come_from_the_training_set(self):
        calib, chosen, trained = (set(x) for x in (detect.members('calib'), detect.members('pick'),
                                                   data.ids('standard', 'train')))
        self.assertEqual((len(calib), len(chosen)), (300, 500))
        self.assertFalse(calib & chosen)
        self.assertLess(calib | chosen, trained)
        self.assertEqual((len(detect.members('test')), len(detect.members('eval'))), (3769, 1888))
        self.assertLess(set(detect.members('eval')), set(detect.members('test')))

    def test_the_videos_have_no_recording_of_the_training_set(self):
        self.assertEqual(sum(detect.FRAMES), 4223)
        self.assertEqual(len(detect.VIDEOS), 7)

    def test_the_night_covers_every_model(self):
        jobs = night.jobs()
        self.assertEqual(len(jobs), len({(j[0], j[3]) for j in jobs}))
        self.assertEqual({j[1].parts[-3] for j in jobs}, set(train.RUNS))
        self.assertEqual({j[3] for j in jobs if j[0].startswith('leaky')}, {'eval'})        # never on all held-out images


class Saved(unittest.TestCase):
    @unittest.skipUnless(ULTRALYTICS, 'needs ultralytics')
    def test_two_models_side_by_side(self):
        import torch
        from ultralytics.nn.tasks import DetectionModel
        with tempfile.TemporaryDirectory() as d:
            kitti, work, table = Path(d)/'kitti', Path(d)/'work', Path(d)/'table.csv'
            rows = small(kitti)
            with table.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            # the processes started by everything() read the split table by this name
            with mock.patch.dict(os.environ, KITTI_V2_TABLE=str(table)), mock.patch.object(data, 'TABLE', table):
                data.prepare(kitti, work, objects=None)
                self.assertEqual(detect.kitti(work), kitti.resolve())
                jobs = []
                for n in range(2):
                    torch.manual_seed(n)
                    file = work/f'{n}.pt'
                    model = DetectionModel('yolo26n.yaml', nc=3, verbose=False)
                    model.names = dict(enumerate(data.NAMES))
                    torch.save(dict(model=model, epoch=-1, train_args={}), file)
                    jobs.append((f'net{n}', file, (64, 128), 'test'))
                detect.everything(jobs, at_once=2, threads=1, work=work)
                found = detect.load('net1', 'test', work=work)
                self.assertEqual(list(found), [r['image'] for r in rows if r['standard'] == 'val'])
                self.assertTrue(all(r.shape[1] == 6 and (np.diff(r[:, 4]) <= 0).all() for r in found.values()))
                self.assertIn('done before', detect.run(*jobs[1], work=work))
                self.assertIn('images in', detect.run('net1', jobs[0][1], (64, 128), 'test', 1, work))   # other weights


def moving(frames, x=100., speed=4.):
    return {f'{t:06d}': np.array([[x + speed*t, 100, x + speed*t + 80, 160, .9, 0]], np.float32) for t in range(frames)}


class Tracking(unittest.TestCase):
    @unittest.skipUnless(ULTRALYTICS, 'needs ultralytics')
    def test_one_car_keeps_one_number(self):
        out = tracks.follow(moving(12), (375, 1242))
        self.assertEqual({r[1] for r in out}, {1})
        self.assertGreaterEqual(len(out), 11)
        self.assertAlmostEqual(out[-1][2], 144, delta=2)

    @unittest.skipUnless(ULTRALYTICS and TRACKEVAL, 'needs ultralytics and trackeval')
    def test_scores_of_perfect_and_of_missing_tracks(self):
        with tempfile.TemporaryDirectory() as d:
            kitti, work = Path(d)/'kitti', Path(d)/'work'
            small(kitti)
            folder = kitti/'kitti_tracking/training'
            (folder/'label_02').mkdir(parents=True)
            (folder/'image_02/0001').mkdir(parents=True)
            found = moving(12)
            for t in range(12):
                (folder/f'image_02/0001/{t:06d}.png').write_bytes((kitti/'training/image_2/000000.png').read_bytes())
            (folder/'label_02/0001.txt').write_text(''.join(
                f"{t} 5 Car 0 0 -10 {' '.join(str(float(v)) for v in r[0][:4])} 1.5 1.6 3.9 1.0 1.6 20.0 -1.5\n"
                for t, r in enumerate(found.values())), encoding='ascii')
            work.mkdir()
            (work/'prepare.json').write_text(json.dumps(dict(kitti=str(kitti))), encoding='utf-8')
            half = {n: r if t < 6 else r[:0] for t, (n, r) in enumerate(found.items())}
            with mock.patch.object(detect, 'load', lambda arm, *_: dict(good=found, half=half)[arm]):
                out = tracks.evaluate(('good', 'half'), work, ('0001',), (12,))
            self.assertGreater(out['good']['all']['HOTA'], 90)
            self.assertEqual(out['good']['all']['switches'], 0)
            self.assertLess(out['half']['all']['HOTA'], out['good']['all']['HOTA'] - 20)


class Decisions(unittest.TestCase):
    def test_how_many_times_faster(self):
        rows = [dict(round=r, name=n, net=ms + r/100) for r in range(10) for n, ms in (('slow', 20.), ('fast', 10.))]
        out = quant.faster(rows, 'slow', 'fast')
        self.assertAlmostEqual(out['value'], 20.045/10.045, places=3)
        self.assertTrue(1.98 < out['interval'][0] <= out['value'] <= out['interval'][1] < 2.02)

    def choose(self, ap, ms):
        class Fake:
            def __init__(self, value):
                self.value = value

            def ap(self):
                return np.full((3, 10), self.value/100)
        names = ('onnx_fp32', *quant.VERSIONS)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/'model'
            file.write_bytes(b'x')
            with (mock.patch.object(quant, 'FREEZE', Path(d)/'freeze.json'), mock.patch.object(detect, 'everything'),
                  mock.patch.object(night, 'arms', lambda n, g: {k: Fake(v) for k, v in zip(names, ap)}),
                  mock.patch.object(timing, 'rounds', lambda m, t: [dict(round=0, name=k, net=v) for k, v in zip(names, ms)])):
                files = dict.fromkeys(names, file)
                choice = quant.pick(files)
                with mock.patch.object(night, 'arms', side_effect=AssertionError):
                    self.assertEqual(quant.pick(files), choice)            # chosen once
                return choice

    def test_the_fastest_version_that_loses_little(self):
        self.assertEqual(self.choose((40, 39.9, 39.5, 39.2), (10, 25, 9, 7)), 'onnx_int8_c')
        self.assertEqual(self.choose((40, 39.9, 39.5, 38.9), (10, 25, 9, 7)), 'onnx_int8_b')
        self.assertEqual(self.choose((40, 38.0, 38.5, 37.0), (10, 25, 9, 7)), 'onnx_int8_b')

    def test_only_untouched_models_made_from_these_weights(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/'w.pt').write_bytes(b'weights')
            (d/'m.onnx').write_bytes(b'model')
            record = dict(weights=detect.digest(d/'w.pt'),
                          models=dict(m=dict(file='m.onnx', sha256=detect.digest(d/'m.onnx'), megabytes=1.)))
            with zipfile.ZipFile(d/'models.zip', 'w') as z:
                z.write(d/'m.onnx', 'm.onnx')
                z.writestr('models.json', json.dumps(record))
            with (mock.patch.object(quant, 'MODELS', d/'models'), mock.patch.object(night, 'weights', lambda n: d/'w.pt')):
                files, sizes = quant.unpack(d/'models.zip')
                self.assertEqual((files['m'].read_bytes(), sizes), (b'model', dict(m=1.)))
                files['m'].write_bytes(b'other')
                with self.assertRaisesRegex(SystemExit, 'Changed'):
                    quant.unpack(d/'models.zip')
                (d/'w.pt').write_bytes(b'others')
                with self.assertRaisesRegex(SystemExit, 'not made from'):
                    quant.unpack(d/'models.zip')

    @unittest.skipUnless(importlib.util.find_spec('onnx'), 'needs onnx')
    def test_the_end_of_the_head_stays_in_floats(self):
        import re
        from types import SimpleNamespace as N
        from kitti_v2 import export
        graph = N(node=[N(name='body', input=['x'], output=['a']), N(name='last', input=['a'], output=['b']),
                        N(name='sigmoid', input=['b'], output=['c']), N(name='join', input=['c', 'a'], output=['d'])])
        self.assertEqual(export.decode_nodes(graph, re.compile('last')), {'last', 'sigmoid', 'join'})


class Exported(unittest.TestCase):
    @unittest.skipUnless(ULTRALYTICS and importlib.util.find_spec('onnx') and importlib.util.find_spec('onnxslim')
                         and importlib.util.find_spec('onnxruntime'), 'needs ultralytics and the ONNX packages')
    def test_an_onnx_file_and_its_int8_version(self):
        import torch
        from ultralytics import YOLO
        from ultralytics.nn.tasks import DetectionModel
        from kitti_v2 import export
        with tempfile.TemporaryDirectory() as d:
            file, shape = Path(d)/'net.pt', (64, 128)
            torch.manual_seed(0)
            model = DetectionModel('yolo26n.yaml', nc=3, verbose=False)
            model.names = dict(enumerate(data.NAMES))
            torch.save(dict(model=model, epoch=-1, train_args={}), file)
            made = Path(YOLO(str(file)).export(format='onnx', imgsz=shape, device='cpu'))
            images = [np.random.default_rng(n).random((1, 3, *shape), np.float32) for n in range(4)]
            weights, onnx = infer.runner(file, shape), infer.runner(made, shape)
            np.testing.assert_allclose(onnx(images[0]), weights(images[0]), atol=1e-2)
            small = made.with_name('int8.onnx')
            export.quantize_onnx(made, small, images, whole=True, unsigned=True)
            self.assertLess(small.stat().st_size, .5*made.stat().st_size)
            self.assertLess(np.abs(infer.runner(small, shape)(images[0])[4:] - weights(images[0])[4:]).max(), .1)


class Speed(unittest.TestCase):
    def test_nothing_is_timed_on_battery(self):
        self.assertIsInstance(timing.on_battery(), bool)
        with tempfile.TemporaryDirectory() as d:
            with (mock.patch.object(quant, 'WORK', Path(d)), mock.patch.object(timing, 'on_battery', return_value=True),
                  mock.patch.object(quant, 'unpack', side_effect=LookupError)):
                with self.assertRaisesRegex(SystemExit, 'power adapter'):
                    quant.main('models.zip')
                (Path(d)/'timing.csv').write_text('round,name,net,whole\n', encoding='utf-8')
                with self.assertRaises(LookupError):           # already timed: the rest may run on battery
                    quant.main('models.zip')


class Report(unittest.TestCase):
    @unittest.skipUnless(MATPLOTLIB, 'matplotlib is not installed')
    def test_both_figures_can_be_drawn_from_the_published_results(self):
        from kitti_v2 import plot
        with tempfile.TemporaryDirectory() as d:
            shutil.copytree(plot.HERE/'results', Path(d)/'results')
            with mock.patch.object(plot, 'HERE', Path(d)):
                plot.main()
            for name in ('int8', 'split'):
                self.assertGreater((Path(d)/f'figures/{name}.png').stat().st_size, 20_000)


class Devices(unittest.TestCase):
    def test_a_missing_runtime_stops_nothing(self):
        with mock.patch.object(infer, 'runner', side_effect=ImportError('no openvino')):
            self.assertEqual(quant.other_devices(dict(openvino_fp32='x')), dict(error='no openvino'))


if __name__ == '__main__':
    unittest.main()
