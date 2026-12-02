"""Audit saved circle results without replacing calibration or measurements.

Run:    ./venv/bin/python audit_circle_scale.py
Needs:  the circle results from measure_real_circle.py (run that first).
Writes: results/part1_real_circle/scale_audit/.
"""

import csv
import json

import cv2
import numpy as np
from PIL import Image, ImageOps

import calibrate_stereo as c
from analyze_stereo_subset import corner_evidence, intrinsics
from calibrate_per_pair import OUTPUT, SIDES, errors, rectified_points, solve_pair
from diagnose_stereo import rms, rotation_deg
from measure_real_circle import RESULTS, SCREEN_ROIS, capture_pairs, red_markers
from measure_stereo_shapes import measure_shape

AUDIT = RESULTS / "scale_audit"
OPPOSITE = ((1, 5), (2, 6), (3, 7), (4, 8))


def archive(path):
    with np.load(path) as data:
        return dict(data)


def normalized_triangulation(left, right, p):
    """Cross-check with normalized camera coordinates, bypassing rectification."""
    rays = [cv2.undistortPoints(points.reshape(-1, 1, 2), p[f"K{i}"], p[f"D{i}"])
            .reshape(-1, 2).T for i, points in enumerate((left, right), 1)]
    first = np.column_stack((np.eye(3), np.zeros(3)))
    second = np.column_stack((p["R"], p["T"]))
    homogeneous = cv2.triangulatePoints(first, second, *rays).T
    return (homogeneous[:, :3] / homogeneous[:, 3, None]) @ p["R1"].T


def outline_profile(image, points):
    """Estimate the local visible ink offset from the ellipse through the dot centers."""
    center, diameters, phi = cv2.fitEllipse(points.astype(np.float32))
    phi = np.radians(phi)
    basis = np.array([[np.cos(phi), np.sin(phi)], [-np.sin(phi), np.cos(phi)]])
    radii = np.asarray(diameters) / 2
    uv = ((points - center) @ basis.T) / radii
    dot_angles = np.arctan2(uv[:, 1], uv[:, 0])
    theta = np.linspace(-np.pi, np.pi, 120, endpoint=False)
    separation = np.abs(np.angle(np.exp(1j * (theta[:, None] - dot_angles))))
    theta = theta[(separation > np.radians(13)).all(axis=1)]
    offsets = np.linspace(-0.08, 0.08, 129)
    radial = np.column_stack((np.cos(theta), np.sin(theta))) * radii
    xy = center + (radial[:, None, :] * (1 + offsets[None, :, None])) @ basis
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    profiles = cv2.remap(grayscale.astype(np.float32), xy[..., 0].astype(np.float32),
                         xy[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    # Restrict the line search to the local ink band and keep scans with bright
    # samples on both sides. Faint or cluttered sections are discarded.
    band = np.flatnonzero(np.abs(offsets) <= 0.04)
    minima = profiles[:, band].argmin(axis=1) + band[0]
    center_offsets, outer_offsets = [], []
    for profile, idx in zip(profiles, minima):
        background = min(np.median(profile[:12]), np.median(profile[-12:]))
        if background - profile[idx] < 35 or idx in (band[0], band[-1]):
            continue
        boundary = np.flatnonzero(profile[idx:] >= (background + profile[idx]) / 2)
        if boundary.size:
            center_offsets.append(offsets[idx])
            outer_offsets.append(offsets[idx + boundary[0]])
    return dict(valid_scans=len(outer_offsets),
                median_line_offset_percent=float(100 * np.median(center_offsets)),
                median_outer_offset_percent=float(100 * np.median(outer_offsets)))


def main():
    published = json.loads((RESULTS / "circle_measurements.json").read_text(encoding="utf-8"))
    source = archive(c.ROOT / published["intrinsics_source"])
    old_pairs = sorted(OUTPUT.glob("pair_*_experimental.npz"))
    board = c.checkerboard_points(c.SQUARE_SIZE_MM)
    indices = np.arange(len(board))
    size = tuple(int(n) for n in source["image_size"])
    old_models = [archive(path) for path in old_pairs]
    keys = ("K1", "D1", "K2", "D2")
    for model in old_models:
        for key in keys:
            np.testing.assert_array_equal(source[key], model[key])
    training = [tuple(model[f"{side}_checkerboard_canvas_xy"].reshape(-1, 1, 2)
                      for side in SIDES) for model in old_models]
    models = {
        "fixed_k3": intrinsics(board, training, size, cv2.CALIB_FIX_K3),
        "fixed_k3_no_tangential": intrinsics(board, training, size,
                                            cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST),
    }
    mono = [(0, source[f"K{i}"], source[f"D{i}"]) for i in (1, 2)]
    paths_by_id = capture_pairs()
    rows = []
    detailed = []
    for published_row in published["pairs"]:
        if published_row["status"] != "accepted":
            continue
        i = published_row["pair"]
        p = archive(RESULTS / f"pair_{i:02d}_pose.npz")
        for key in keys:
            np.testing.assert_array_equal(p[key], source[key])
        all_board, all_markers, profile, tags = [], [], [], []
        contrasts = []
        for side, path, roi in zip(SIDES, paths_by_id[i], SCREEN_ROIS[i]):
            with Image.open(path) as photo:
                tags.append(photo.getexif().get(274))
                image = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(photo).convert("RGB")),
                                     cv2.COLOR_RGB2BGR)
            assert image.shape[1::-1] == tuple(source[f"{side}_original_size"])
            native = red_markers(image, roi)
            scale, offset = float(source[f"{side}_scale"]), source[f"{side}_offset"]
            points = native * scale + offset
            np.testing.assert_allclose(points, p[f"{side}_marker_canvas_xy"], atol=1e-12)
            all_markers.append(points)
            profile.append(outline_profile(image, native))
            canvas = c.fit_image(path, scale, tuple(offset), size)
            corners = c.detect_corners(canvas)
            contrasts.append(corner_evidence(canvas, corners))
            all_board.append(corners)
        assert contrasts[0][1] == contrasts[1][1]
        if contrasts[0][0] * contrasts[1][0] < 0:
            all_board[1] = all_board[1][::-1].copy()
        _, verified_pose = solve_pair(board, all_board, mono, indices, size)
        for key in ("R", "T", "R1", "R2", "P1", "P2"):
            np.testing.assert_allclose(p[key], verified_pose[key], atol=1e-8)

        measurements = measure_shape("Circle", *all_markers, p)
        xyz = np.array(measurements["endpoints_xyz_mm"])
        fit = published_row["diameter_mm"]
        np.testing.assert_allclose(fit, measurements["diameter_mm"], atol=1e-8)
        np.testing.assert_allclose(xyz, published_row["endpoints_xyz_mm"], atol=1e-8)
        center = np.array(measurements["circle_center_xyz_mm"])
        _, _, axes = np.linalg.svd(xyz - xyz.mean(axis=0), full_matrices=False)
        delta = xyz - center
        plane = delta @ axes[2]
        radial = np.linalg.norm(delta @ axes[:2].T, axis=1) - fit / 2
        check = normalized_triangulation(*all_markers, p)
        chords = {f"chord_{a}_{b}_mm": float(np.linalg.norm(xyz[a-1] - xyz[b-1]))
                  for a, b in OPPOSITE}
        neighbors = [np.degrees(np.arccos(np.clip(np.dot(delta[a-1], delta[b-1])
                     / (np.linalg.norm(delta[a-1])*np.linalg.norm(delta[b-1])), -1, 1)))
                     for a, b in OPPOSITE]
        rect = [rectified_points(points, p, j) for j, points in enumerate(all_markers, 1)]
        board_rect = [rectified_points(points, p, j) for j, points in enumerate(all_board, 1)]
        chord_check = np.linalg.norm(check[6] - check[2])
        row = dict(pair=i, fitted_mm=fit, **chords, angle_3_7_deg=neighbors[2],
                   plane_rms_mm=rms(plane), radial_rms_mm=rms(radial),
                   plane_to_radial_fit_rms_mm=rms(np.sqrt(plane**2 + radial**2)),
                   mean_depth_mm=measurements["mean_depth_mm"], radius_mm=fit/2,
                   center_z_mm=float(center[2]), marker_abs_vertical_max_px=float(np.max(
                       np.abs(rect[0][:, 1] - rect[1][:, 1]))),
                   camera_frame_crosscheck_max_mm=float(np.max(np.linalg.norm(check-xyz, axis=1))),
                   camera_frame_crosscheck_chord_mm=float(chord_check),
                   baseline_mm=float(np.linalg.norm(p["T"])), rotation_deg=rotation_deg(p["R"]),
                   left_board_mean_x_px=float(board_rect[0][:,0].mean()),
                   left_laptop_mean_x_px=float(rect[0][:,0].mean()),
                   right_board_mean_x_px=float(board_rect[1][:,0].mean()),
                   right_laptop_mean_x_px=float(rect[1][:,0].mean()),
                   left_outline_outer_offset_percent=profile[0]["median_outer_offset_percent"],
                   right_outline_outer_offset_percent=profile[1]["median_outer_offset_percent"])
        variants = {}
        for name, candidate in models.items():
            fits, alternative = solve_pair(board, all_board, candidate, indices, size)
            board_err, board_rect_err = errors(board, all_board, fits, alternative, indices)
            alternative.update({key: source[key] for key in source
                                if key.endswith(("_scale", "_offset", "_original_size"))})
            variant = dict(board_rms_px=board_err, board_rectification_rms_px=board_rect_err,
                           baseline_mm=float(np.linalg.norm(alternative["T"])))
            try:
                estimate = measure_shape("Circle", *all_markers, alternative)
                variant.update(diameter_mm=estimate["diameter_mm"],
                               marker_reprojection_rms_px=estimate["reprojection_rms_px"])
            except ValueError as exc:
                variant["issue"] = str(exc)
            variants[name] = variant
            row[f"{name}_diameter_mm"] = variant.get("diameter_mm")
        detailed.append(dict(pair=i, orientation_exif=tags, relative_rotation=p["R"].tolist(),
                             translation_mm=p["T"].ravel().tolist(), center_xyz_mm=center.tolist(),
                             outline_scan=profile, variants=variants))
        rows.append(row)
    AUDIT.mkdir(exist_ok=True)
    with (AUDIT / "pair_diagnostics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (AUDIT / "audit_details.json").write_text(
        json.dumps(dict(pairs=detailed, original_views=len(training)), indent=2,
                   allow_nan=False) + "\n", encoding="utf-8")
    for row in rows:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()
               if k in ("pair", "fitted_mm", "chord_3_7_mm", "plane_rms_mm", "radial_rms_mm",
                        "camera_frame_crosscheck_max_mm", "left_outline_outer_offset_percent",
                        "right_outline_outer_offset_percent", "fixed_k3_diameter_mm",
                        "fixed_k3_no_tangential_diameter_mm")})


if __name__ == "__main__":
    main()
