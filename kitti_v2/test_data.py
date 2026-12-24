"""The split, the labels and the training runs, on a small made-up KITTI folder.   python -m unittest discover -s kitti_v2 -t ."""
import hashlib
import importlib.util
import json
import random
import struct
import tempfile
import unittest
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from unittest import mock

from kitti_v2 import data, train

LABEL = '{} 0.00 0 -1.5 {} {} {} {} 1.5 1.6 3.9 1.0 1.6 20.0 -1.5\n'


def png(width, height, value):
    """A one-colour PNG file."""
    def part(kind, body):
        return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body))
    rows = (b'\0' + bytes([value, value//2, 255 - value])*width)*height
    return (b'\x89PNG\r\n\x1a\n' + part(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
            + part(b'IDAT', zlib.compress(rows)) + part(b'IEND', b''))


def small(folder, n=12):
    """N images of three recordings, and their split table: the last recording is held out."""
    (folder/'training/image_2').mkdir(parents=True)
    (folder/'training/label_2').mkdir()
    rows = []
    for i in range(n):
        name, drive = f'{i:06d}', f'drive_{i*3//n}'
        (folder/f'training/image_2/{name}.png').write_bytes(png(96, 32, 40 + 12*i))
        (folder/f'training/label_2/{name}.txt').write_text(
            LABEL.format('Car', 10 + i, 5, 40 + i, 25) + LABEL.format('DontCare', 1, 1, 9, 9), encoding='utf-8')
        held = drive == 'drive_2'
        rows.append(dict(image=name, drive=drive, frame=i, old='train', standard='val' if held else 'train',
                         leaky='eval' if held and i % 2 else 'train' if i % 3 else ''))
    return rows


class Split(unittest.TestCase):
    def setUp(self):
        self.rows = data.table()

    def test_the_standard_split_shares_no_recording(self):
        self.assertEqual([r['image'] for r in self.rows], [f'{i:06d}' for i in range(7481)])
        drives = {k: {r['drive'] for r in self.rows if r['standard'] == k} for k in ('train', 'val')}
        self.assertEqual((len(drives['train']), len(drives['val'])), (96, 45))
        self.assertFalse(drives['train'] & drives['val'])
        self.assertEqual(Counter(r['standard'] for r in self.rows), dict(train=3712, val=3769))

    def test_the_old_split_is_the_one_of_prepare_kitti(self):
        names = [f'{i:06d}' for i in range(7481)]
        random.Random(42).shuffle(names)
        self.assertEqual(set(data.ids('old', 'train')), set(names[:6000]))

    def test_the_old_split_leaked(self):
        near = data.gaps(self.rows, 'old')
        self.assertEqual(len(near), 1481)
        self.assertEqual(sum(x is not None for x in near.values()), 1473)
        self.assertEqual(sum(x is not None and x <= 10 for x in near.values()), 1435)
        self.assertEqual(set(data.gaps(self.rows, 'standard').values()), {None})

    def test_the_leaky_arm_differs_only_in_which_images_it_holds(self):
        leaky, held = set(data.ids('leaky', 'train')), set(data.ids('leaky', 'eval'))
        self.assertEqual(len(leaky), len(data.ids('standard', 'train')))
        self.assertFalse(leaky & held)
        self.assertLess(held, set(data.ids('standard', 'val')))

    def test_devkit_line_numbers_start_at_one(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/'devkit.zip'
            with zipfile.ZipFile(file, 'w') as z:
                z.writestr('mapping/train_rand.txt', '3,1,2')
                z.writestr('mapping/train_mapping.txt', ''.join(
                    f'2011_09_26 2011_09_26_drive_000{i}_sync 000000001{i}\n' for i in (1, 2, 3)))
            self.assertEqual(data.mapping(file), {'000000': ('2011_09_26_drive_0003', 13),
                                                  '000001': ('2011_09_26_drive_0001', 11),
                                                  '000002': ('2011_09_26_drive_0002', 12)})


class Prepare(unittest.TestCase):
    def test_labels_follow_the_rules_of_prepare_kitti(self):
        text = (LABEL.format('Car', -10, 10, 50, 30) + LABEL.format('Van', 1, 1, 9, 9)
                + LABEL.format('Cyclist', 90, 5, 130, 45) + LABEL.format('Pedestrian', 200, 5, 210, 9))
        lines, seen = data.yolo(text, 100, 40)
        self.assertEqual(lines, ['0 0.250000 0.500000 0.500000 0.500000', '2 0.950000 0.562500 0.100000 0.875000'])
        self.assertEqual(seen, dict(Car=1, Cyclist=1, Pedestrian=1))       # the last one lies outside the image

    def test_the_folder_that_the_trainer_reads(self):
        with tempfile.TemporaryDirectory() as d:
            kitti, work = Path(d)/'kitti', Path(d)/'work'
            rows = small(kitti)
            before = {p: p.read_bytes() for p in sorted(kitti.rglob('*.*'))}
            with mock.patch.object(data, 'table', lambda: rows):
                data.prepare(kitti, work, objects=dict(train=(8, 0, 0), val=(4, 0, 0)))
                data.prepare(kitti, work, objects=None)                    # a second time changes nothing
                self.assertFalse(json.loads((work/'prepare.json').read_text(encoding='utf-8'))['as_published'])
            self.assertEqual(before, {p: p.read_bytes() for p in sorted(kitti.rglob('*.*'))})
            listed = [Path(x) for x in (work/'std.txt').read_text(encoding='utf-8').split()]
            self.assertEqual([p.stem for p in listed], [r['image'] for r in rows if r['standard'] == 'train'])
            self.assertTrue(all(p.is_file() and p.parent.name == 'images' for p in listed))
            check = {Path(x).stem for x in (work/'check.txt').read_text(encoding='utf-8').split()}
            self.assertTrue(check and check <= {p.stem for p in listed})
            self.assertEqual((work/'labels/000003.txt').read_text(encoding='utf-8').split()[0], '0')


class Train(unittest.TestCase):
    def test_the_weights_that_training_starts_from(self):
        with tempfile.TemporaryDirectory() as d:
            own, right = Path(d)/'own.pt', b'the released file'
            with mock.patch.object(train, 'WEIGHTS_SHA', hashlib.sha256(right).hexdigest()):
                with mock.patch.object(train, 'fetch', side_effect=OSError('no connection')):
                    with self.assertRaisesRegex(SystemExit, 'No COCO weights'):
                        train.coco(own, d)
                    own.write_bytes(b'another version')
                    self.assertEqual(train.coco(own, d), own)              # better than no training
                with mock.patch.object(train, 'fetch', return_value=right):
                    self.assertEqual(train.coco(own, d).read_bytes(), right)
                with mock.patch.object(train, 'fetch', side_effect=AssertionError):
                    self.assertEqual(train.coco(own, d), Path(d)/'yolo26n.pt')
                    own.write_bytes(right)
                    self.assertEqual(train.coco(own, d), own)

    def test_both_arms_have_the_old_recipe(self):
        self.assertEqual(len(train.RUNS), 7)
        for seed in train.SEEDS:
            a, b = train.RUNS[f'std320_{seed}'], train.RUNS[f'leaky320_{seed}']
            self.assertEqual({**a, 'data': 'leaky'}, b)
            self.assertEqual((a['imgsz'], a['epochs'], a['batch']), (320, 10, 4))

    @unittest.skipUnless(importlib.util.find_spec('ultralytics'), 'needs ultralytics')
    def test_a_stopped_run_goes_on_and_a_finished_one_is_skipped(self):
        class Stop(Exception):
            pass
        with tempfile.TemporaryDirectory() as d:
            kitti, work = Path(d)/'kitti', Path(d)/'work'
            rows, tiny = small(kitti), dict(data='std', imgsz=64, epochs=3, batch=4, seed=42)
            with (mock.patch.object(data, 'table', lambda: rows), mock.patch.object(train, 'WORK', work),
                  mock.patch.object(train, 'RUNS', dict(tiny=tiny)), mock.patch.object(train, 'COST', {64: 1.})):
                data.prepare(kitti, work, objects=None)
                last, calls = work/'runs/tiny/weights/last.pt', []

                def stop(name, epoch, seconds, names):
                    calls.append(epoch)
                    if epoch == 2 and len(calls) == 2:
                        raise Stop
                    return train.datetime.now()
                with mock.patch.object(train, 'finish_time', stop):
                    with self.assertRaises(Stop):
                        train.train('tiny', 'yolo26n.yaml', ['tiny'])
                    self.assertEqual(train.epochs_done(last), 2)
                    train.train('tiny', 'yolo26n.yaml', ['tiny'])
                    self.assertEqual(calls, [1, 2, 3])
                    train.train('tiny', 'yolo26n.yaml', ['tiny'])
                    self.assertEqual(calls, [1, 2, 3])
                self.assertEqual(train.epochs_done(last), -1)
                record = json.loads((work/'runs/tiny/done.json').read_text(encoding='utf-8'))
                self.assertEqual((record['weights'], record['resumed']), (train.sha(last), True))
                last.write_bytes(b'cut short')
                self.assertEqual(train.epochs_done(last), 0)


if __name__ == '__main__':
    unittest.main()
