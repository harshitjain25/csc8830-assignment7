"""Tests for the tracking-free floor views and the marked-edge height.

Run with: ./venv/bin/python -m unittest -v test_room_views
"""

import unittest

import cv2
import numpy as np

from room_measurement import annotate_floor_view, height_from_marks, measure_floor_views

K = np.array([[1400., 0, 540], [0, 1400., 960], [0, 0, 1]])
ROOM = np.array([[0., 0, 0], [400, 0, 0], [400, 300, 0], [0, 300, 0]])   # corners 1-4, cm
REFERENCE = np.array([[0., 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0]]) + [150, 100, 0]


def camera(position, target):
    z = np.subtract(target, position, dtype=float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.])
    x /= np.linalg.norm(x)
    R = np.vstack((x, np.cross(z, x), z))
    return R, -R @ np.asarray(position, dtype=float)


def project(points, pose):
    R, t = pose
    p = (K @ (R @ np.asarray(points, dtype=float).T + t[:, None])).T
    return p[:, :2] / p[:, 2:]


class FloorViewTests(unittest.TestCase):
    def setUp(self):
        # Two handheld views from opposite corners; neither sees all four corners.
        self.first = camera([20, 20, 160], [260, 200, 0])
        self.second = camera([380, 280, 160], [140, 100, 0])
        self.views = {
            10: dict(reference=project(REFERENCE, self.first).tolist(),
                     corners={2: project(ROOM[1:2], self.first)[0], 3: project(ROOM[2:3], self.first)[0],
                              4: project(ROOM[3:4], self.first)[0]}),
            90: dict(reference=project(REFERENCE, self.second).tolist(),
                     corners={1: project(ROOM[0:1], self.second)[0], 2: project(ROOM[1:2], self.second)[0],
                              4: project(ROOM[3:4], self.second)[0]}),
        }

    def test_two_views_recover_room(self):
        record = measure_floor_views(self.views, 100, 100)
        self.assertAlmostEqual(record["length_cm"], 400, places=2)
        self.assertAlmostEqual(record["width_cm"], 300, places=2)
        self.assertTrue(record["rectangular"])
        self.assertEqual(sorted(record["cross_view_spread_cm"]), ["2", "4"])
        self.assertLess(max(record["cross_view_spread_cm"].values()), 1e-4)
        image = annotate_floor_view(np.zeros((1920, 1080, 3), np.uint8), record, 10)
        self.assertGreater(int(image.sum()), 0)

    def test_click_noise_stays_within_two_percent(self):
        rng = np.random.default_rng(8830)
        errors = []
        for _ in range(200):
            noisy = {f: dict(reference=(np.asarray(v["reference"]) + rng.normal(0, 1, (4, 2))).tolist(),
                             corners={k: p + rng.normal(0, 2, 2) for k, p in v["corners"].items()})
                     for f, v in self.views.items()}
            record = measure_floor_views(noisy, 100, 100)
            errors.append(max(abs(record["length_cm"] - 400) / 400, abs(record["width_cm"] - 300) / 300))
        self.assertLess(np.median(errors), 0.02)

    def test_inconsistent_reference_order_is_rejected(self):
        views = {f: dict(v) for f, v in self.views.items()}
        views[90] = dict(views[90], reference=np.roll(views[90]["reference"], 2, axis=0).tolist())
        with self.assertRaisesRegex(ValueError, "same physical order"):
            measure_floor_views(views, 100, 100)

    def test_missing_corner_is_reported(self):
        views = {10: self.views[10]}
        with self.assertRaisesRegex(ValueError, "still needed: 1"):
            measure_floor_views(views, 100, 100)


class MarkedEdgeTests(unittest.TestCase):
    def test_height_from_three_known_points(self):
        edge = np.array([[400., 300, h] for h in (0, 100, 200, 243)])
        pose = camera([150, 60, 150], [380, 290, 130])
        result = height_from_marks(project(edge, pose), (100, 200))
        self.assertAlmostEqual(result["height_cm"], 243, places=6)

    def test_rejects_bent_or_misordered_clicks(self):
        with self.assertRaisesRegex(ValueError, "straight"):
            height_from_marks([[100, 900], [160, 600], [100, 300], [100, 100]], (100, 200))
        with self.assertRaisesRegex(ValueError, "order"):
            height_from_marks([[100, 900], [100, 300], [100, 600], [100, 100]], (100, 200))


if __name__ == "__main__":
    unittest.main()
