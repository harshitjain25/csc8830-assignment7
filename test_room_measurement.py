"""Tests with known synthetic geometry and locally encoded MP4/MOV fixtures.

Run:    ./venv/bin/python -m unittest -v test_room_measurement
        ./venv/bin/python -m unittest discover -v   (all tests)
"""

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from room_measurement import (
    click_pixel, floor_dimensions, map_points, measure_plane, measure_registered_floor,
    open_video, paper_calibration, parse_points,
    plane_homography, read_frame, track_plane, track_step, tracking_view, volume_cm3, wall_height,
)


FLOOR_PROJECT = np.array([[1.07, 0.23, 67], [0.09, 1.00, 65], [0.0006, 0.0008, 1.]])
WALL_PROJECT = np.array([[1.23, -0.25, 210], [-0.18, -1.05, 355], [0.0003, -0.0006, 1.]])
PHYSICAL_REFERENCE = np.array([[0., 0.], [100., 0.], [100., 90.], [0., 90.]])
FLOOR_BOUNDARY = np.array([[0., 0.], [420., 0.], [420., 275.], [0., 275.]])
WALL_BOUNDARY = np.array([[120., 0.], [120., 245.]])


def project(points, H):
    """Produce input independently of the measured mapping."""
    x, y = points.T
    denominator = H[2, 0]*x + H[2, 1]*y + H[2, 2]
    return np.column_stack(((H[0, 0]*x + H[0, 1]*y + H[0, 2])/denominator,
                            (H[1, 0]*x + H[1, 1]*y + H[1, 2])/denominator))


def moved_frame(index):
    return np.array([[1., index*.002, index*3.], [-index*.001, 1., index*2.],
                     [index*.000002, -index*.000002, 1.]])


def make_video(path):
    rng = np.random.default_rng(8830)
    gray = cv2.GaussianBlur(rng.integers(0, 256, (420, 640), dtype=np.uint8), (5, 5), 0.8)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (640, 420))
    if not writer.isOpened():
        raise RuntimeError(f"Could not encode the {path.suffix} synthetic fixture.")
    try:
        for index in range(6):
            writer.write(cv2.warpPerspective(base, moved_frame(index), (640, 420)))
    finally:
        writer.release()


class RoomMeasurementTests(unittest.TestCase):
    def test_known_floor_and_independent_wall(self):
        floor_pixels = project(PHYSICAL_REFERENCE, FLOOR_PROJECT)
        wall_pixels = project(PHYSICAL_REFERENCE, WALL_PROJECT)
        floor, inliers, rms = plane_homography(floor_pixels, PHYSICAL_REFERENCE)
        wall, _, _ = plane_homography(wall_pixels, PHYSICAL_REFERENCE)
        self.assertTrue(inliers.all())
        self.assertLess(rms, 1e-4)
        floor_result = floor_dimensions(map_points(project(FLOOR_BOUNDARY, FLOOR_PROJECT), floor))
        height = wall_height(map_points(project(WALL_BOUNDARY, WALL_PROJECT), wall))
        np.testing.assert_allclose([floor_result["length_cm"], floor_result["width_cm"],
                                    floor_result["area_cm2"], height],
                                   [420, 275, 115500, 245], atol=0.15)
        self.assertAlmostEqual(volume_cm3(floor_result, {"height_cm": height}) / 1e6, 28.2975, places=4)
        wrongly_mapped = map_points(project(WALL_BOUNDARY, WALL_PROJECT), floor)
        self.assertGreater(abs(np.linalg.norm(wrongly_mapped[0] - wrongly_mapped[1]) - 245), 10)

    def test_reference_ransac(self):
        physical = np.array([(x, y) for x in (0., 80., 170.) for y in (0., 75., 140.)])
        pixels = project(physical, FLOOR_PROJECT)
        pixels[4] += (35., 50.)
        matrix, mask, _ = plane_homography(pixels, physical)
        self.assertEqual(mask.sum(), 8)
        self.assertFalse(mask[4])
        check = np.array([[0, 210], [350, 260]])
        np.testing.assert_allclose(map_points(project(check, FLOOR_PROJECT), matrix), check, atol=0.001)

    def test_mp4_and_mov_frame_tracking_and_annotation(self):
        with tempfile.TemporaryDirectory() as folder:
            for suffix in (".mp4", ".mov"):
                with self.subTest(suffix=suffix):
                    clip = Path(folder) / f"synthetic{suffix}"
                    make_video(clip)
                    with open_video(clip.read_bytes(), suffix) as (capture, count):
                        self.assertEqual(count, 6)
                        self.assertEqual(read_frame(capture, 5).shape, (420, 640, 3))
                        region = project(np.array([[0, 0], [440, 0], [440, 285], [0, 285]]), FLOOR_PROJECT)
                        observed, quality = track_plane(capture, 0, 5, region)
                        self.assertEqual(len(quality), 5)
                        np.testing.assert_allclose(map_points(region, observed),
                                                   project(region, moved_frame(5)), atol=1.0)
                        floor, annotated = measure_plane(capture, "floor", 0, 5,
                            project(PHYSICAL_REFERENCE, FLOOR_PROJECT), PHYSICAL_REFERENCE,
                            project(FLOOR_BOUNDARY, FLOOR_PROJECT), region)
                        self.assertAlmostEqual(floor["length_cm"], 420, places=3)
                        self.assertFalse(np.array_equal(annotated, read_frame(capture, 5)))
                        wall, _ = measure_plane(capture, "wall", 2, 4,
                            project(PHYSICAL_REFERENCE, moved_frame(2) @ WALL_PROJECT),
                            PHYSICAL_REFERENCE, project(WALL_BOUNDARY, moved_frame(2) @ WALL_PROJECT))
                        self.assertAlmostEqual(wall["height_cm"], 245, places=3)
                        with self.assertRaisesRegex(ValueError, "outside"):
                            read_frame(capture, count)
                        with self.assertRaisesRegex(ValueError, "later frame"):
                            track_plane(capture, 5, 2, region)

    def test_click_validation_and_paper_coordinates(self):
        event = dict(token="floor-9", id="test", x=1919, y=1079)
        self.assertEqual(click_pixel(event, "floor-9", (1080, 1920, 3)), [1919, 1079])
        self.assertIsNone(click_pixel(event, "paper-9", (1080, 1920, 3)))
        self.assertIsNone(click_pixel(dict(event, x=1920), "floor-9", (1080, 1920, 3)))
        clicks = project(PHYSICAL_REFERENCE, FLOOR_PROJECT)
        _, positions, _ = paper_calibration(clicks, 21.59, 27.94)
        np.testing.assert_allclose(positions, [[0, 0], [21.59, 0], [21.59, 27.94], [0, 27.94]])
        with self.assertRaises(ValueError):
            paper_calibration(clicks[[0, 2, 1, 3]], 21.59, 27.94)

    def test_mixed_frame_selections_and_failed_registration(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mixed.mp4"
            make_video(path)
            with open_video(path.read_bytes(), ".mp4") as (capture, _):
                anchor = 2
                initial = moved_frame(anchor) @ FLOOR_PROJECT
                clicks = project(PHYSICAL_REFERENCE, initial)
                region = project(FLOOR_BOUNDARY, initial)
                picks = [(i, project(point[None], moved_frame(i) @ FLOOR_PROJECT)[0])
                         for i, point in zip((0, 1, 4, 5), FLOOR_BOUNDARY)]
                result, _, transforms = measure_registered_floor(
                    capture, anchor, clicks, 100, 90, picks, region)
                self.assertEqual(set(transforms), {0, 1, 2, 4, 5})
                self.assertEqual(result["selected_boundary_frames"], [0, 1, 4, 5])
                self.assertAlmostEqual(result["length_cm"], 420, delta=0.7)
                self.assertAlmostEqual(result["width_cm"], 275, delta=0.7)
                tiny_region = clicks[0] + np.array([[0, 0], [2, 0], [2, 2], [0, 2]])
                with self.assertRaisesRegex(ValueError, "Could not register frame"):
                    measure_registered_floor(capture, anchor, clicks, 100, 90, picks, tiny_region)

    def test_tracking_working_coordinates_refine_in_native_pixels(self):
        rng = np.random.default_rng(471)
        native = rng.integers(0, 256, (1500, 900), dtype=np.uint8)
        native = cv2.GaussianBlur(native, (5, 5), 0.8)
        H = np.array([[1.001, .004, 19.], [-.003, 1.002, 14.], [.000002, -.000001, 1.]])
        moved = cv2.warpPerspective(native, H, (900, 1500))
        mask = np.array([[80, 110], [820, 110], [820, 1370], [80, 1370]])
        reduced, S = tracking_view(native, 450)
        self.assertEqual(reduced.shape, (750, 450))
        np.testing.assert_allclose(map_points(mask, S), mask * .5 - .25)
        diagnostics = {}
        observed, quality = track_step(native, moved, mask, diagnostics=diagnostics,
                                       max_short_edge=450)
        self.assertEqual(quality["working_width"], 450)
        self.assertGreaterEqual(quality["inlier_ratio"], 0.65)
        self.assertLess(quality["rms_px"], 1.75)
        np.testing.assert_allclose(map_points(mask, observed), project(mask, H), atol=1)
        self.assertTrue(np.max(diagnostics["detected"][:, 1]) > 900)

    def test_single_frame_measurement_needs_no_tracking_texture(self):
        class BlankFrame:
            def get(self, key):
                return 1

            def set(self, key, value):
                return True

            def read(self):
                return True, np.zeros((420, 640, 3), np.uint8)

        pixels = project(PHYSICAL_REFERENCE, FLOOR_PROJECT)
        boundary = project(FLOOR_BOUNDARY, FLOOR_PROJECT)
        result, _, _ = measure_registered_floor(BlankFrame(), 0, pixels, 100, 90,
                                                [(0, point) for point in boundary])
        self.assertAlmostEqual(result["length_cm"], 420, places=3)
        self.assertAlmostEqual(result["width_cm"], 275, places=3)
        self.assertEqual(result["tracking"], [])

    def test_invalid_inputs_and_volume_gating(self):
        for suffix in (".mp4", ".avi"):
            with self.assertRaises(ValueError):
                with open_video(b"invalid clip", suffix):
                    self.fail("Unreadable video was accepted")
        with self.assertRaises(ValueError):
            parse_points("a, 2")
        with self.assertRaises(ValueError):
            plane_homography(np.zeros((4, 2)), PHYSICAL_REFERENCE)
        with self.assertRaisesRegex(ValueError, "horizon"):
            map_points([[1, 0], [-1, 0]], np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0.]]))
        with self.assertRaises(ValueError):
            wall_height([[0, 0], [100, 200]])
        gray = np.zeros((320, 480), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "Too few"):
            track_step(gray, gray, np.array([[10, 10], [350, 10], [350, 200], [10, 200]]))
        self.assertIsNone(volume_cm3(None, {"height_cm": 245}))
        floor = floor_dimensions([[0, 0], [400, 0], [270, 275], [50, 275]])
        self.assertFalse(floor["rectangular"])
        self.assertIsNone(volume_cm3(floor, {"height_cm": 245}))


if __name__ == "__main__":
    unittest.main()
