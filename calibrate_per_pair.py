"""Experimental photo-specific stereo. All lengths use the assumed board scale.

Part 1. Estimates a separate stereo pose for every photo pair from the
checkerboard visible in that pair, then saves the rectification used by the app.

Run:    ./venv/bin/python calibrate_per_pair.py
        ./venv/bin/python calibrate_per_pair.py --measurement points.json
        (--measurement is an optional JSON of hand-picked matching points)
Needs:  the photo pairs in calibration/left and calibration/right.
Writes: results/corrected_checkerboard/ (pair_XX_experimental.npz, metrics CSV, report).
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import calibrate_stereo as c
from analyze_stereo_subset import corner_evidence, intrinsics
from diagnose_stereo import board_pose, relative_pose, rms, rotation_deg

OUTPUT = c.CORRECTED_RESULTS
HISTORICAL_MEASUREMENT = c.RESULTS / "per_pair_calibration" / "monitor_correspondences.json"
SIDES = ("left", "right")


def rectified_points(points, p, camera):
    return cv2.undistortPoints(
        np.asarray(points, dtype=np.float64).reshape(-1, 1, 2),
        p[f"K{camera}"], p[f"D{camera}"], R=p[f"R{camera}"], P=p[f"P{camera}"],
    ).reshape(-1, 2)


def triangulate(left, right, p):
    """Triangulate undistorted, rectified pixel correspondences."""
    a, b = rectified_points(left, p, 1), rectified_points(right, p, 2)
    homogeneous = cv2.triangulatePoints(p["P1"], p["P2"], a.T, b.T).T
    if np.any(np.abs(homogeneous[:, 3]) < 1e-12):
        raise ValueError("At least one correspondence triangulates at infinity.")
    xyz = homogeneous[:, :3] / homogeneous[:, 3, None]
    left_xyz = xyz @ p["R1"]
    right_xyz = left_xyz @ p["R"].T + p["T"].reshape(1, 3)
    if not np.isfinite(xyz).all() or np.any(left_xyz[:, 2] <= 0) or np.any(right_xyz[:, 2] <= 0):
        raise ValueError("Triangulated points must lie in front of both cameras.")
    return xyz, a[:, 1] - b[:, 1]


def measure_points(left, right, p, epipolar_limit=2.0):
    """Triangulate and check corresponding points in canvas pixel coordinates."""
    left, right = (np.asarray(points, dtype=float) for points in (left, right))
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != 2 or len(left) < 2:
        raise ValueError("Enter at least two matching (x, y) points in each image.")
    for side, points in zip(SIDES, (left, right)):
        native = (points - p[f"{side}_offset"]) / p[f"{side}_scale"]
        if not np.isfinite(native).all() or not ((native >= 0) &
                                                (native < p[f"{side}_original_size"])).all():
            raise ValueError(f"{side.title()} points must be inside the original image content.")
    a, b = rectified_points(left, p, 1), rectified_points(right, p, 2)
    disparity = (a[:, 0] - p["P1"][0, 2]) - (b[:, 0] - p["P2"][0, 2])
    forward_disparity = disparity * np.sign(p["P1"][0, 3] - p["P2"][0, 3])
    if not np.isfinite(disparity).all() or np.any(forward_disparity < 1.0):
        raise ValueError("Invalid disparity: points imply negative depth or have less than "
                         "1 px of forward disparity. Verify the correspondence.")
    xyz, residual = triangulate(left, right, p)
    if np.max(np.abs(residual)) > epipolar_limit:
        raise ValueError(f"Point vertical mismatch exceeds {epipolar_limit:g} px "
                         f"({np.round(residual, 2).tolist()} px). Verify the matches.")
    left_xyz = xyz @ p["R1"]
    camera_poses = [(np.zeros(3), np.zeros(3)), (cv2.Rodrigues(p["R"])[0], p["T"])]
    pixel_errors = []
    for camera, (points, (rotation, translation)) in enumerate(zip((left, right), camera_poses), 1):
        projected, _ = cv2.projectPoints(left_xyz, rotation, translation,
                                         p[f"K{camera}"], p[f"D{camera}"])
        pixel_errors.append(np.linalg.norm(projected.reshape(-1, 2) - points, axis=1))
    if not np.isfinite(pixel_errors).all() or np.max(pixel_errors) > 2.0:
        raise ValueError("Point reprojection error exceeds 2 px. Verify the matches.")

    depth = xyz[:, 2]
    return dict(depth_z_mm=depth.tolist(), mean_depth_mm=float(depth.mean()),
                disparity_px=disparity.tolist(),
                vertical_mismatch_px=residual.tolist(), endpoints_xyz_mm=xyz.tolist(),
                reprojection_rms_px=rms(pixel_errors),
                left_reprojection_px=pixel_errors[0].tolist(),
                right_reprojection_px=pixel_errors[1].tolist())


def measure_edge(left, right, p, epipolar_limit=2.0):
    """Measure two manually matched endpoints in canvas pixel coordinates."""
    if np.shape(left) != (2, 2) or np.shape(right) != (2, 2):
        raise ValueError("A single edge needs exactly two endpoints per image.")
    result = measure_points(left, right, p, epipolar_limit)
    xyz = np.asarray(result["endpoints_xyz_mm"])
    result["edge_length_mm"] = float(np.linalg.norm(xyz[1] - xyz[0]))
    return result


def solve_pair(board, points, mono, indices, size):
    fits = [board_pose(board[indices], pixels[indices], K, D)
            for pixels, (_, K, D) in zip(points, mono)]
    R, T = relative_pose(*fits)
    (_, K1, D1), (_, K2, D2) = mono
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1,
    )
    if abs(P2[0, 3]) <= abs(P2[1, 3]):
        raise ValueError("This demo requires horizontally rectified stereo.")
    matrices = dict(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T,
                    R1=R1, R2=R2, P1=P1, P2=P2, Q=Q)
    return fits, matrices


def errors(board, points, fits, matrices, indices):
    squared = []
    for camera, (observations, (R, T, _)) in enumerate(zip(points, fits), 1):
        projected, _ = cv2.projectPoints(
            board[indices], cv2.Rodrigues(R)[0], T,
            matrices[f"K{camera}"], matrices[f"D{camera}"],
        )
        delta = projected.reshape(-1, 2) - observations[indices].reshape(-1, 2)
        squared.extend(np.sum(delta * delta, axis=1))
    rect = [rectified_points(pixels[indices], matrices, j)
            for j, pixels in enumerate(points, 1)]
    return float(np.sqrt(np.mean(squared))), rms(rect[0][:, 1] - rect[1][:, 1])


def load_observations(pairs, size, scales, offsets):
    observations, reversals = {}, []
    for number, paths in pairs.items():
        images = [c.fit_image(path, scales[side], offsets[side], size)
                  for side, path in zip(SIDES, paths)]
        corners = [c.detect_corners(image) for image in images]
        if any(points is None for points in corners):
            raise ValueError(f"Pair {number:02d} needs corners in both images.")
        (contrast_l, hand_l), (contrast_r, hand_r) = [
            corner_evidence(image, points) for image, points in zip(images, corners)]
        if hand_l != hand_r or min(abs(contrast_l), abs(contrast_r)) < 20:
            raise ValueError(f"Ambiguous orientation in pair {number:02d}.")
        if contrast_l * contrast_r < 0:
            corners[1] = corners[1][::-1].copy()
            reversals.append(number)
        observations[number] = tuple(corners)
    return observations, reversals


def calibrate():
    pairs = c.discover_pairs(print)
    if len(pairs) < 4:
        raise ValueError("Need at least four pairs for leave-one-pair-out intrinsics.")
    sizes = c.inspect_images(pairs)
    height = min(h for _, h in sizes.values())
    scales = {side: height / h for side, (_, h) in sizes.items()}
    width = int(np.ceil(max(w * scales[side] for side, (w, _) in sizes.items())))
    size = (width, height)
    offsets = {side: ((width - w * scales[side]) / 2, 0)
               for side, (w, _) in sizes.items()}
    observations, reversals = load_observations(pairs, size, scales, offsets)

    grid = np.mgrid[:c.PATTERN[0], :c.PATTERN[1]].T.reshape(-1, 2)
    board = c.checkerboard_points(c.SQUARE_SIZE_MM)
    all_corners = np.arange(len(board))
    # Exclude a spatially interleaved third of corners, including board edges.
    test = all_corners[(grid[:, 0] + grid[:, 1]) % 3 == 0]
    train = np.setdiff1d(all_corners, test)
    mono = intrinsics(board, list(observations.values()), size)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, points in observations.items():
        fits, p = solve_pair(board, points, mono, all_corners, size)
        reproj, rect = errors(board, points, fits, p, all_corners)
        xyz, _ = triangulate(*points, p)
        # The test images are excluded from the intrinsics fit too.
        holdout_mono = intrinsics(board, [pair for i, pair in observations.items() if i != number], size)
        split_fits, split_p = solve_pair(board, points, holdout_mono, train, size)
        train_reproj, train_rect = errors(board, points, split_fits, split_p, train)
        test_reproj, test_rect = errors(board, points, split_fits, split_p, test)
        row = dict(pair=f"{number:02d}", baseline_mm=float(np.linalg.norm(p["T"])),
                   rotation_deg=rotation_deg(p["R"]), rectification_rms_px=rect,
                   reprojection_rms_px=reproj, mean_depth_mm=float(xyz[:, 2].mean()),
                   train_corners=len(train), held_out_corners=len(test),
                   train_reprojection_rms_px=train_reproj, train_rectification_rms_px=train_rect,
                   held_out_reprojection_rms_px=test_reproj, held_out_rectification_rms_px=test_rect)
        rows.append(row)
        print(f"Pair {number:02d}: baseline {row['baseline_mm']:.2f} mm, rectification "
              f"{rect:.3f} px, held-out {test_rect:.3f} px.")
        preview = c.rectify_example(pairs[number], size, scales, offsets, p, False)
        c.save_image(OUTPUT / f"pair_{number:02d}_rectified.png", preview)
        metadata = {f"{side}_{key}": values[side] for side in SIDES
                    for key, values in (("scale", scales), ("offset", offsets),
                                        ("original_size", sizes))}
        np.savez(OUTPUT / f"pair_{number:02d}_experimental.npz", **p, **metadata,
                 image_size=size, square_size_mm=c.SQUARE_SIZE_MM,
                 measured_baseline_mm=c.REFERENCE_BASELINE_MM,
                 checkerboard_object_points_mm=board, checkerboard_xyz_rectified_mm=xyz,
                 left_checkerboard_canvas_xy=points[0].reshape(-1, 2),
                 right_checkerboard_canvas_xy=points[1].reshape(-1, 2),
                 training_corner_indices=train, held_out_corner_indices=test)

    with (OUTPUT / "per_pair_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows, mono, reversals, size, offsets


def write_report(rows, mono, reversals, size, offsets, demo=None):
    def span(key):
        values = [row[key] for row in rows]
        return f"{min(values):.3f}–{max(values):.3f}"

    baseline = float(np.median([row["baseline_mm"] for row in rows]))
    global_file = OUTPUT / "global" / "global_metrics.json"
    if global_file.is_file():
        metrics = json.loads(global_file.read_text(encoding="utf-8"))
        global_result = (f"Corrected global fit: {metrics['stereo_rms_px']:.4f} px stereo RMS, "
                         f"{metrics['baseline_mm']:.2f} mm baseline, "
                         f"{metrics['rectification_rms_px']:.4f} px rectification RMS. "
                         f"Passed screening: {metrics['screening_pass']}.")
    else:
        global_result = "See global/calibration_summary.txt after running the global comparison."
    text = [
        "Photo-specific stereo calibration — experimental",
        f"Global fit (previous run): 21.914 px stereo RMS, 854.65 mm baseline, "
        f"27.711 px rectification RMS. That fit required one rotation and translation "
        f"for every pair. Independent board poses showed relative rotation changing "
        f"across views. Allowing each pair its own transform better fits its image geometry.",
        global_result,
        f"Common canvas {size}; camera offsets {offsets}. Checkerboard polarity supported "
        f"reversing the right detector order in pairs {reversals}.",
        f"Shared intrinsics were refit on all {len(rows)} pairs independently for each camera. "
        f"Monocular RMS left/right: {mono[0][0]:.4f}/{mono[1][0]:.4f} px.",
        f"Full-board vertical rectification RMS {span('rectification_rms_px')} px; "
        f"pooled two-view reprojection RMS {span('reprojection_rms_px')} px. "
        f"Mean triangulated checkerboard depth per pair {span('mean_depth_mm')} mm "
        f"in the rectified left frame.",
        f"Held-out experiment: leave the test pair out of both intrinsics fits, then use "
        f"{rows[0]['train_corners']} corners per camera for pose fitting and "
        f"{rows[0]['held_out_corners']} different corners per camera for scoring.",
        f"Training reprojection / vertical RMS ranges: {span('train_reprojection_rms_px')} / "
        f"{span('train_rectification_rms_px')} px. Held-out ranges: "
        f"{span('held_out_reprojection_rms_px')} / {span('held_out_rectification_rms_px')} px.",
        f"Baselines {span('baseline_mm')} mm; median {baseline:.2f} mm, "
        f"{baseline - c.REFERENCE_BASELINE_MM:+.2f} mm versus the measured "
        f"{c.REFERENCE_BASELINE_MM:.1f} mm. Board square size assumed {c.SQUARE_SIZE_MM:.1f} mm.",
        f"If square size alone explained the median discrepancy, it would have to be "
        f"{c.SQUARE_SIZE_MM * c.REFERENCE_BASELINE_MM / baseline:.2f} mm. That is a sensitivity "
        f"calculation. The fits and reported lengths retain the estimated 33.7 mm scale.",
        f"Overall full-board vertical RMS {rms([row['rectification_rms_px'] for row in rows]):.4f} px "
        f"and overall held-out vertical RMS "
        f"{rms([row['held_out_rectification_rms_px'] for row in rows]):.4f} px. "
        f"Each pair contributes the same number of corners.",
        "The approximate 13 in width and 9.5 in height imply 33.02 and 34.47 mm per "
        "cell respectively. The adopted equal 33.7 mm spacing reflects measurement uncertainty.",
        "Changing square size uniformly scales translations, triangulated depths, and "
        "lengths while leaving ideal image reprojection and epipolar geometry unchanged. "
        "The baseline discrepancy could also reflect pose or intrinsics bias.",
        "Held-out corners test spatial generalization on the same plane. Object points "
        "supply a separate correspondence check, but metric accuracy requires an "
        "independently measured distance or dimension. The pair-specific models do "
        "not establish centimeter-level accuracy or a calibration for future captures.",
    ]
    if demo is not None:
        m = demo["result"]
        text.append(f"Independent image-feature demonstration: pair {demo['pair']:02d}, "
                    f"{demo['description']}. Mean Z {m['mean_depth_mm']:.2f} mm, visible edge "
                    f"{m['edge_length_mm']:.2f} mm, vertical residuals "
                    f"{np.round(m['vertical_mismatch_px'], 3).tolist()} px and "
                    f"reprojection RMS {m['reprojection_rms_px']:.3f} px. "
                    "The display edge is close to the checkerboard plane. Physical ground truth "
                    "for this edge and distance was unavailable.")
    (OUTPUT / "diagnostic_report.txt").write_text("\n\n".join(text) + "\n", encoding="utf-8")


def mark_endpoints(image, points):
    """Show the actual image features used for triangulation."""
    marked = image.copy()
    for label, point in enumerate(points, 1):
        xy = tuple(np.rint(point).astype(int))
        cv2.drawMarker(marked, xy, (0, 255, 255), cv2.MARKER_CROSS, 35, 3)
        cv2.putText(marked, str(label), (xy[0] + 17, xy[1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
    return marked


def save_demo(path):
    selection = json.loads(path.read_text(encoding="utf-8"))
    number = int(selection["pair"])
    with np.load(OUTPUT / f"pair_{number:02d}_experimental.npz") as archive:
        p = dict(archive)
    selection["result"] = measure_edge(selection["left_canvas_xy"], selection["right_canvas_xy"], p)
    paths = c.discover_pairs(lambda _: None)[number]
    marked = []
    for side, image_path in zip(SIDES, paths):
        image = c.fit_image(image_path, float(p[f"{side}_scale"]),
                            tuple(p[f"{side}_offset"]), tuple(p["image_size"]))
        marked.append(mark_endpoints(image, selection[f"{side}_canvas_xy"]))
    comparison = np.hstack(marked)
    c.save_image(OUTPUT / "measurement_demo_endpoints.png", comparison)
    (OUTPUT / "measurement_demo.json").write_text(json.dumps(selection, indent=2) + "\n",
                                                  encoding="utf-8")
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurement", type=Path, default=HISTORICAL_MEASUREMENT,
                        help="JSON of manually selected image points")
    args = parser.parse_args()
    summary = calibrate()
    demo = save_demo(args.measurement) if args.measurement else None
    write_report(*summary, demo=demo)
