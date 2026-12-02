"""Independent analytic projection tests for the Part 1 measurement pipeline.

Run:    ./venv/bin/python -m unittest -v test_part1_geometry
        ./venv/bin/python -m unittest discover -v   (all tests)
"""

import unittest

import cv2
import numpy as np

from calibrate_per_pair import rectified_points
from diagnose_stereo import relative_pose
from measure_stereo_shapes import measure_shape, physical_error


def yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class StereoGeometryTests(unittest.TestCase):
    def setUp(self):
        K1 = np.array([[850., 0, 640], [0, 860, 480], [0, 0, 1]])
        K2 = np.array([[920., 0, 632], [0, 900, 486], [0, 0, 1]])
        D1 = np.array([0.05, -0.02, 0., 0., 0.])
        D2 = np.array([-0.04, 0.015, 0., 0., 0.])
        R = yaw(0.065)
        T = -R @ np.array([[180.], [4.], [8.]])
        size = (1280, 960)
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
            K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY)
        self.p = dict(K1=K1, K2=K2, D1=D1, D2=D2, R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2,
                      left_original_size=size, right_original_size=size, left_scale=1,
                      right_scale=1, left_offset=(0, 0), right_offset=(0, 0))

    def project(self, points):
        right = points @ self.p["R"].T + self.p["T"].ravel()
        result = []
        for i, camera_points in enumerate((points, right), 1):
            xy = camera_points[:, :2] / camera_points[:, 2:]
            radius2 = np.sum(xy**2, axis=1, keepdims=True)
            k1, k2 = self.p[f"D{i}"][:2]
            xy *= 1 + k1 * radius2 + k2 * radius2**2
            K = self.p[f"K{i}"]
            result.append(xy * [K[0, 0], K[1, 1]] + K[:2, 2])
        return result

    def test_extrinsics(self):
        left_R, left_t = yaw(-0.12), np.array([[18.], [9.], [900.]])
        R, T = self.p["R"], self.p["T"]
        recovered = relative_pose((left_R, left_t, 0), (R @ left_R, R @ left_t + T, 0))
        np.testing.assert_allclose(recovered[0], R, atol=1e-10)
        np.testing.assert_allclose(recovered[1], T, atol=1e-10)

    def test_tilted_rectangle_depth_and_edges(self):
        corners = np.array([[0, 0, 0], [220, 0, 0], [220, 90, 0], [0, 90, 0]])
        xyz = corners @ yaw(0.45).T + [-100, -40, 1050]
        left, right = self.project(xyz)
        np.testing.assert_allclose(rectified_points(left, self.p, 1)[:, 1],
                                   rectified_points(right, self.p, 2)[:, 1], atol=1e-6)
        result = measure_shape("Rectangle", left, right, self.p)
        expected = xyz @ self.p["R1"].T
        np.testing.assert_allclose(result["endpoints_xyz_mm"], expected, atol=1e-6)
        self.assertAlmostEqual(result["mean_depth_mm"], expected[:, 2].mean(), places=6)
        np.testing.assert_allclose(result["edges_mm"], [220, 90, 220, 90], atol=1e-6)
        for key, length in (("width_mm", 220), ("height_mm", 90)):
            self.assertAlmostEqual(result[key], length, places=6)
        edge = measure_shape("Single edge", left[:2], right[:2], self.p)
        self.assertAlmostEqual(edge["edges_mm"][0], 220, places=6)
        for closed, total in ((False, 530), (True, 620)):
            polygon = measure_shape("Polygon", left, right, self.p, close_polygon=closed)
            self.assertAlmostEqual(polygon["visible_perimeter_mm"], total, places=6)

    def test_tilted_circle_and_unseen_angles(self):
        theta = np.arange(12) * (2 * np.pi / 12)
        center = np.array([50., -30., 940.])
        points = np.column_stack((55*np.cos(theta), 55*np.sin(theta), np.zeros(12)))
        points = points @ yaw(0.5).T + center
        left, right = self.project(points[::2])
        result = measure_shape("Circle", left, right, self.p)
        self.assertAlmostEqual(result["diameter_mm"], 110, places=6)
        np.testing.assert_allclose(result["circle_center_xyz_mm"], self.p["R1"] @ center, atol=1e-6)
        unseen = points[1::2] @ self.p["R1"].T
        residuals = np.linalg.norm(unseen - result["circle_center_xyz_mm"], axis=1) - result["diameter_mm"]/2
        np.testing.assert_allclose(residuals, 0, atol=1e-6)

    def test_reference_and_invalid_depth(self):
        result = physical_error(97., 100.)
        self.assertEqual(result["absolute_error_mm"], 3.)
        self.assertEqual(result["percent_error"], 3.)
        with self.assertRaises(ValueError):
            physical_error(97., 0.)
        left, right = self.project(np.array([[0., 0, -1000], [-40, 20, -1000]]))
        with self.assertRaisesRegex(ValueError, "Invalid disparity|positive depth|both cameras"):
            measure_shape("Single edge", left, right, self.p)


if __name__ == "__main__":
    unittest.main()
