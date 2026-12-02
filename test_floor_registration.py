"""Part 3 tests for long chains, keyframe recovery, and cache reuse.

Run:    ./venv/bin/python -m unittest -v test_floor_registration
        ./venv/bin/python -m unittest discover -v   (all tests)
"""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import floor_registration as registration
from floor_overlap import visible_polygon
from room_measurement import map_points, open_video

REGION = np.array([[25., 30.], [290., 30.], [290., 195.], [25., 195.]])


def motion(index):
    shift = 6 * np.sin(index / 23)
    tilt = 0.025 * np.sin(index / 18)
    scale = 1 + 0.03 * np.sin(index / 37)
    return np.array([[scale, tilt, shift], [-tilt, scale, shift / 2],
                     [0.00005 * np.sin(index / 15), 0.00003 * np.cos(index / 20), 1.]])


def make_clip(path, break_at=None):
    rng = np.random.default_rng(7018)
    gray = cv2.GaussianBlur(rng.integers(0, 256, (220, 320), dtype=np.uint8), (3, 3), 0.65)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 220))
    if not writer.isOpened():
        raise RuntimeError("Could not encode the registration test video.")
    try:
        for i in range(155):
            frame = cv2.warpPerspective(base, motion(i), (320, 220))
            writer.write(frame if break_at is None or i < break_at else np.zeros_like(frame))
    finally:
        writer.release()


class FloorRegistrationTests(unittest.TestCase):
    def test_long_bidirectional_chain_and_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motions.mp4"
            make_clip(path)
            with open_video(path.read_bytes(), ".mp4") as (capture, count):
                self.assertEqual(count, 155)
                anchor = 70
                region = map_points(REGION, motion(anchor))
                tracker = registration.FloorRegistration(anchor, region)
                with patch.object(registration, "track_step", wraps=registration.track_step) as step:
                    for i in (141, 154, 0):
                        status = tracker.resolve(capture, i)
                        self.assertEqual(status.label, registration.REGISTERED, status.detail)
                        actual = map_points(region, status.transform)
                        np.testing.assert_allclose(actual, map_points(REGION, motion(i)), atol=2.2)
                    self.assertEqual(step.call_count, 154)
                    self.assertEqual(tracker.resolve(capture, 141).label, registration.REGISTERED)
                    self.assertEqual(step.call_count, 154)

    def test_keyframe_replaces_mask_and_invalidates_only_downstream(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motion.mp4"
            make_clip(path)
            with open_video(path.read_bytes(), ".mp4") as (capture, _):
                tracker = registration.FloorRegistration(0, REGION)
                self.assertEqual(tracker.resolve(capture, 65).label, registration.REGISTERED)
                cached = tracker.frames[44].transform.copy()
                replacement = map_points(REGION + [5, -2], motion(45))
                tracker.add_keyframe(capture, 45, replacement)
                self.assertNotIn(46, tracker.frames)
                np.testing.assert_array_equal(tracker.frames[44].transform, cached)
                np.testing.assert_array_equal(tracker.frames[45].region, replacement)
                self.assertEqual(tracker.resolve(capture, 141).label, registration.REGISTERED)

    def test_texture_failure_reports_exact_link_without_fabricating_a_transform(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "failure.mp4"
            make_clip(path, break_at=78)
            with open_video(path.read_bytes(), ".mp4") as (capture, _):
                tracker = registration.FloorRegistration(0, REGION)
                status = tracker.resolve(capture, 141)
                self.assertEqual(status.label, registration.FAILED)
                self.assertIn("77 → 78", status.detail)
                self.assertIsNone(status.transform)
                self.assertIs(tracker.resolve(capture, 142), status)
                with self.assertRaisesRegex(ValueError, "could not be tied"):
                    tracker.add_keyframe(capture, 85, REGION)

    def test_direct_overlap_recovers_across_untrackable_intermediate_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reappearing.mp4"
            rng = np.random.default_rng(17)
            base = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
            for x in range(36, 285, 30):
                for y in range(45, 212, 30):
                    cv2.circle(base, (x, y), 7, (200, 200, 200), -1)
            offset = np.array([[1., 0., 7.], [0., 1., 5.], [0., 0., 1.]])
            moved = cv2.warpPerspective(base, offset, (320, 240))
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
            for frame in (base, np.zeros_like(base), np.zeros_like(base), moved):
                writer.write(frame)
            writer.release()
            with open_video(path.read_bytes(), ".mp4") as (capture, _):
                tracker = registration.FloorRegistration(0, REGION)
                self.assertEqual(tracker.resolve(capture, 3).label, registration.FAILED)
                status = tracker.add_keyframe(capture, 3, REGION + [7, 5])
                self.assertEqual(status.quality["method"], "direct keyframe")
                self.assertGreaterEqual(status.quality["independent_inliers"], 5)
                np.testing.assert_allclose(map_points(REGION, status.transform),
                                           REGION + [7, 5], atol=1)
                self.assertNotIn(1, tracker.frames)
                self.assertNotIn(2, tracker.frames)

    def test_out_of_view_horizon_is_clipped_only_for_a_mask(self):
        polygon = np.array([[0., 10.], [150., 10.], [150., 130.], [0., 130.]])
        H = np.array([[1., 0., 0.], [.2, 1., 0.], [.01, 0., -.2]])
        with self.assertRaisesRegex(ValueError, "projective horizon"):
            map_points(polygon, H)
        visible = visible_polygon(polygon, H, (240, 320), front_point=(120., 70.))
        self.assertIsNotNone(visible)
        self.assertTrue((visible >= -1e-7).all() and (visible <= [319.000001, 239.000001]).all())

    def test_borderline_links_report_uncertainty(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "borderline.mp4"
            make_clip(path)
            with open_video(path.read_bytes(), ".mp4") as (capture, _):
                tracker = registration.FloorRegistration(0, REGION)
                quality = dict(inliers=10, matches=14, rms_px=1.2, inlier_ratio=.71, coverage=.2)
                with patch.object(registration, "track_step",
                                  side_effect=lambda *args, **kwargs: (np.eye(3), quality.copy())):
                    status = tracker.resolve(capture, 141)
                self.assertEqual(status.label, registration.UNCERTAIN)
                self.assertIn("2 → 3", status.detail)
                self.assertIsNone(status.transform)


if __name__ == "__main__":
    unittest.main()
