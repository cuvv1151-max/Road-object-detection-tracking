"""The scores, against small cases worked out by hand and against slower, plainer code."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kitti_v2 import infer, score
from kitti_v2.test_data import png


def rows(*items):
    """x, y, score, class of boxes that are 100 wide and 50 high."""
    return np.array([(x, y, x + 100, y + 50, s, k) for x, y, s, k in items], float).reshape(-1, 6)


def boxes(*corners):
    return np.array([(x, y, x + 100, y + 50) for x, y in corners], float).reshape(-1, 4)


class MeanAP(unittest.TestCase):
    def test_overlap(self):
        a = np.array([[0, 0, 10, 10.]])
        self.assertAlmostEqual(score.overlaps(a, np.array([[5, 0, 15, 10.]]))[0, 0], 1/3)
        self.assertAlmostEqual(score.overlaps(a, np.array([[5, 0, 25, 10.]]), own=True)[0, 0], .5)
        self.assertEqual(score.overlaps(a, np.array([[20, 0, 30, 10.]]))[0, 0], 0)

    def test_the_best_score_chooses_first_and_an_object_is_found_once(self):
        r = rows((0, 0, .9, 0), (10, 0, .8, 0), (0, 0, .7, 1))
        right = score.hits(r, boxes((0, 0)), np.array([0]))
        self.assertTrue(right[0].all())
        self.assertFalse(right[1:].any())                    # a second box, and a box of another class

    def test_a_taken_object_leaves_the_next_best_one(self):
        r = rows((0, 0, .9, 0), (20, 0, .8, 0))
        right = score.hits(r, boxes((0, 0), (60, 0)), np.array([0, 0]))
        self.assertFalse(right[1].any())                     # 60 of 140 pixels: below one half
        right = score.hits(r, boxes((0, 0), (46, 0)), np.array([0, 0]))
        self.assertEqual(right[1].sum(), 2)                  # 74 of 126 is 0.59: right at 0.50 and 0.55

    def test_average_precision_by_hand(self):
        # two cars; right, wrong, right in order of score: precision 1 up to recall 1/2, then 2/3
        found = {'a': rows((0, 0, .9, 0), (300, 0, .8, 0), (0, 200, .7, 0))}
        arm = score.Arm(found, {'a': (boxes((0, 0), (0, 200)), np.array([0, 0]))}, {'a': 0})
        ap = arm.ap()
        self.assertAlmostEqual(ap[0, 0], (51*1 + 50*2/3)/101)
        self.assertTrue(np.isnan(ap[1:]).all())              # no pedestrian and no cyclist to find
        self.assertAlmostEqual(score.points(ap)[0], 100*ap[0, 0])

    def random(self, seed, images=30):
        r, found, objects = np.random.default_rng(seed), {}, {}
        for i in range(images):
            n = r.integers(0, 6)
            b, k = boxes(*(r.integers(0, 400, 2) for _ in range(n))), r.integers(0, 3, n)
            seen = [(x + r.normal(0, 9), y + r.normal(0, 4), r.random(), k[j] if r.random() < .9 else r.integers(0, 3))
                    for j, (x, y) in enumerate(b[:, :2]) if r.random() < .8]
            seen += [(*r.integers(0, 400, 2), .6*r.random(), r.integers(0, 3)) for _ in range(r.integers(0, 4))]
            f = rows(*seen)
            found[i], objects[i] = f[np.argsort(-f[:, 4])], (b, k)
        return found, objects

    def test_a_recording_drawn_twice_counts_as_two(self):
        found, objects = self.random(1)
        drives = {i: i % 5 for i in objects}
        weight = np.array([2, 0, 1, 1, 0])
        names = [(i, c) for i in objects for c in range(weight[drives[i]])]
        copies = score.Arm({n: found[n[0]] for n in names}, {n: objects[n[0]] for n in names},
                           {n: j for j, n in enumerate(names)})
        np.testing.assert_allclose(score.Arm(found, objects, drives).ap(weight), copies.ap(), atol=1e-12)

    def test_against_ultralytics(self):
        try:
            from ultralytics.utils.metrics import ap_per_class
        except ImportError:
            self.skipTest('needs ultralytics')
        found, objects = self.random(2, 200)
        right = np.concatenate([score.hits(found[i], *objects[i]) for i in objects])
        r = np.concatenate([found[i] for i in objects])
        theirs = ap_per_class(right, r[:, 4], r[:, 5], np.concatenate([objects[i][1] for i in objects]))[5]
        np.testing.assert_allclose(score.Arm(found, objects, {i: 0 for i in objects}).ap(), theirs, atol=1e-9)

    def test_paired_resampling(self):
        found, objects = self.random(3)
        drives = {i: i % 6 for i in objects}
        worse = {i: f[f[:, 4] > .3] for i, f in found.items()}
        arms = {'a': score.Arm(found, objects, drives), 'b': score.Arm(worse, objects, drives)}
        out = score.resample(arms, times=20, jobs=2)
        w = score.draws(6, 20)
        self.assertTrue((w.sum(1) == 6).all())
        np.testing.assert_array_equal(out['b'][7], arms['b'].ap(w[7]))
        gap = score.points(out['a'])[1] - score.points(out['b'])[1]
        self.assertTrue((gap >= -1e-9).all())                # fewer detections never raise the AP


def label(name, x, y, cut=0., hidden=0, height=50, far=20.):
    return f'{name} {cut:.2f} {hidden} 0 {x} {y} {x + 100} {y + height} 1.5 1.6 3.9 1.0 1.6 {far} -1.5\n'


class Kitti(unittest.TestCase):
    def read(self, *texts):
        with tempfile.TemporaryDirectory() as d:
            out = {}
            for n, text in enumerate(texts):
                (Path(d)/f'{n}.txt').write_text(text, encoding='utf-8')
                out[n] = score.annotations(Path(d)/f'{n}.txt')
            return out

    def test_every_object_found_and_nothing_else(self):
        labels = self.read(*(label('Car', 10, 10) for _ in range(50)))
        found = {i: rows((10, 10, .9 - i/100, 0)) for i in labels}
        self.assertAlmostEqual(score.official(found, labels, 'Car', 0), 100)

    def test_vans_unclear_regions_and_small_boxes_do_not_count(self):
        text = label('Car', 10, 10) + label('Van', 300, 10) + label('DontCare', 600, 10) + label('Car', 900, 10, hidden=2)
        labels = self.read(*[text]*50)
        extra = np.array([[1200, 10, 1230, 30, .99, 0]])     # 20 pixels high
        found = {i: np.vstack([extra, rows((300, 10, .98, 0), (600, 10, .97, 0), (900, 10, .96, 0), (10, 10, .5, 0))])
                 for i in labels}
        self.assertAlmostEqual(score.official(found, labels, 'Car', 1), 100)
        self.assertAlmostEqual(score.official(found, labels, 'Car', 2), 100)      # the hidden car counts now, and is found
        found = {i: np.vstack([rows((300, 200, .99, 0)), f]) for i, f in found.items()}   # one real mistake per image
        self.assertAlmostEqual(score.official(found, labels, 'Car', 1), 50)

    def test_half_of_the_objects(self):
        labels = self.read(*(label('Pedestrian', 10, 10) for _ in range(80)))
        found = {i: rows((10, 10, .9, 1)) if i < 40 else rows() for i in labels}
        self.assertAlmostEqual(score.official(found, labels, 'Pedestrian', 1), 50, delta=2.6)   # one position is 2.5

    def test_recall_by_distance_as_in_evaluate_distance(self):
        text = label('Car', 10, 10, far=5) + label('Car', 300, 10, far=30) + label('Car', 600, 10, far=60) \
            + label('Van', 900, 10, far=5)
        labels = self.read(text)
        found = {0: rows((10, 10, .9, 0), (300, 10, .2, 0), (900, 10, .9, 0))}
        self.assertEqual(score.by_distance(found, labels).tolist(), [[1, 1], [1, 0], [1, 0]])


class Steps(unittest.TestCase):
    def test_the_canvas_can_be_undone(self):
        for size in ((375, 1242), (370, 1224), (512, 512), (60, 90)):
            image = np.zeros((*size, 3), np.uint8)
            for shape, side in ((infer.DEPLOY, None), ((224, 672) if size[1] > 3*size[0] else (672, 672), 640)):
                canvas, place = infer.letterbox(image, shape, side)
                across, down, left, top, w, h = place
                self.assertEqual(canvas.shape, (*shape, 3))
                self.assertEqual((canvas[:, 0, 0] == 114).all(), left > 0)
                box = [.2*w*across + left, .3*h*down + top, .6*w*across + left, .8*h*down + top]
                raw = np.zeros((7, 5), np.float32)
                raw[:4, 2] = [(box[0] + box[2])/2, (box[1] + box[3])/2, box[2] - box[0], box[3] - box[1]]
                raw[5, 2] = .8
                np.testing.assert_allclose(infer.decode(raw, place), [[.2*w, .3*h, .6*w, .8*h, .8, 1]], rtol=1e-4)

    def test_boxes_end_at_the_edge_of_the_image(self):
        raw = np.array([[10], [50], [60], [40], [.9], [0], [0]], np.float32)
        place = 1., 1., 0, 0, 200, 100
        self.assertEqual(infer.decode(raw, place)[0, :4].tolist(), [0, 30, 40, 70])
        self.assertEqual(infer.decode(raw, place, clip=False)[0, :4].tolist(), [-20, 30, 40, 70])

    def test_suppression_against_plain_code(self):
        r = np.random.default_rng(5)
        for _ in range(20):
            xy = r.integers(0, 120, (60, 2))
            b, s, k = np.hstack([xy, xy + r.integers(20, 80, (60, 2))]).astype(float), r.random(60), r.integers(0, 3, 60)
            keep = []
            for i in np.argsort(-s):
                if all(k[i] != k[j] or score.overlaps(b[[i]], b[[j]])[0, 0] <= .5 for j in keep):
                    keep.append(i)
            self.assertEqual(infer.suppress(b, s, k, .5, 300).tolist(), keep)
            self.assertEqual(infer.suppress(b, s, k, .5, 4).tolist(), keep[:4])

    def test_one_or_several_classes_per_box(self):
        raw = np.array([[50, 50], [50, 50], [20, 20], [20, 20], [.6, .5], [.4, .1], [0, 0]], np.float32)
        place = 1., 1., 0, 0, 200, 200
        self.assertEqual(infer.decode(raw, place)[:, 5].tolist(), [0])
        self.assertEqual(infer.decode(raw, place, several=True)[:, 5].tolist(), [0, 1])

    def test_label_files_and_pixels(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            for folder in ('images', 'labels'):
                (work/folder).mkdir()
            (work/'images/000001.png').write_bytes(png(200, 100, 9))
            (work/'labels/000001.txt').write_text('2 0.500000 0.500000 0.100000 0.200000\n', encoding='utf-8')
            (work/'images/000002.png').write_bytes(png(200, 100, 9))
            (work/'labels/000002.txt').write_text('', encoding='utf-8')
            t = score.truth(work, ['000001', '000002'])
            np.testing.assert_allclose(t['000001'][0], [[90, 40, 110, 60]])
            self.assertEqual(t['000001'][1].tolist(), [2])
            self.assertEqual(t['000002'][0].shape, (0, 4))


if __name__ == '__main__':
    unittest.main()
