"""Part 1 shape measurements from matched pixels in a calibrated photo pair.

Computes edge length, rectangle width and height, circle diameter and polygon
edge lengths from triangulated points. It is imported by per_pair_demo.py and
is not run on its own. To use it, start the web app and open Part 1:

Run:    ./venv/bin/python -m streamlit run app.py
Tests:  ./venv/bin/python -m unittest -v test_part1_geometry
"""

import numpy as np

from calibrate_per_pair import measure_points


SHAPES = ("Rectangle", "Circle", "Polygon", "Single edge")


def fit_circle(xyz):
    centered = xyz - xyz.mean(axis=0)
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    if singular[0] <= 1e-6 or singular[1] < 0.05 * singular[0]:
        raise ValueError("Circle samples are nearly collinear. Select a wider spread of rim points.")
    uv = centered @ axes[:2].T
    system = np.column_stack((2 * uv, np.ones(len(uv))))
    center_u, center_v, constant = np.linalg.lstsq(system, np.sum(uv ** 2, axis=1), rcond=None)[0]
    radius_squared = constant + center_u ** 2 + center_v ** 2
    if radius_squared <= 0:
        raise ValueError("No physical circle could be fitted to these points.")
    radius = float(np.sqrt(radius_squared))
    delta = uv - [center_u, center_v]
    plane = centered @ axes[2]
    radial = np.linalg.norm(delta, axis=1) - radius
    fit_rms = float(np.sqrt(np.mean(plane ** 2 + radial ** 2)))
    angles = np.sort(np.arctan2(delta[:, 1], delta[:, 0]))
    arc = float(360 - np.degrees(np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi]))))
    warnings = []
    if arc < 120:
        warnings.append("The points span less than 120° of the fitted circle. Diameter is withheld.")
    if fit_rms > 0.05 * radius:
        warnings.append("The 3D fit RMS exceeds 5% of radius. Diameter is withheld.")
    center_xyz = xyz.mean(axis=0) + np.array([center_u, center_v]) @ axes[:2]
    return dict(circle_center_xyz_mm=center_xyz.tolist(), diameter_mm=None if warnings else 2 * radius, circle_fit_rms_mm=fit_rms,
                circle_arc_deg=arc, warnings=warnings)


def physical_error(estimated_mm, measured_mm):
    if not np.isfinite([estimated_mm, measured_mm]).all() or measured_mm <= 0 or estimated_mm < 0:
        raise ValueError("The physical reference must be positive and finite.")
    error = float(abs(measured_mm - estimated_mm))
    return dict(actual_mm=float(measured_mm), absolute_error_mm=error,
                percent_error=100 * error / measured_mm)


def measure_shape(shape, left, right, p, close_polygon=False):
    """Apply shape geometry only after checking the underlying correspondences."""
    count = len(left)
    required = {"Single edge": 2, "Rectangle": 4}
    if shape not in SHAPES:
        raise ValueError(f"Unknown shape: {shape}")
    if shape in required and count != required[shape]:
        raise ValueError(f"{shape} requires {required[shape]} points per image.")
    if shape in ("Circle", "Polygon") and count < (4 if shape == "Circle" else 3):
        raise ValueError("Select at least four circle samples or three polygon vertices.")
    for side in (left, right):
        if len(np.unique(np.asarray(side), axis=0)) != count:
            raise ValueError("Selected points must be distinct in each image.")
    result = measure_points(left, right, p)
    xyz = np.asarray(result["endpoints_xyz_mm"])
    result["warnings"] = []
    if shape == "Circle":
        result.update(fit_circle(xyz))
        return result

    closed = shape == "Rectangle" or (shape == "Polygon" and close_polygon)
    ends = np.vstack((xyz, xyz[0])) if closed else xyz
    vectors = np.diff(ends, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    if np.min(lengths) < 1e-6:
        raise ValueError("Two selected vertices triangulate to the same 3D point.")
    result["edges_mm"] = lengths.tolist()
    if shape == "Polygon":
        result["visible_perimeter_mm"] = float(lengths.sum())
        result["closed"] = closed
    if shape == "Rectangle":
        result["width_mm"] = float(np.mean(lengths[[0, 2]]))
        result["height_mm"] = float(np.mean(lengths[[1, 3]]))
        unit = vectors / lengths[:, None]
        angles = np.degrees(np.arccos(np.clip(-np.sum(unit * np.roll(unit, 1, axis=0), axis=1),
                                               -1, 1)))
        if np.max(np.abs(angles - 90)) > 10:
            result["warnings"].append("3D corners deviate from right angles by over 10°. "
                                      "Check the order and correspondence.")
    return result
