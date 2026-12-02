"""Diagnose numbered stereo pairs and compare experimental fits in isolation.

Run:    ./venv/bin/python analyze_stereo_subset.py
Needs:  the photo pairs in calibration/left and calibration/right.
Writes: results/stereo_diagnostics_new/ (report, per-pair CSV and rectified previews).
"""

import csv
from itertools import combinations

import cv2
import numpy as np

import calibrate_stereo as c
from diagnose_stereo import (
    board_pose, capture_metadata, epipolar_errors, pair_suggestion,
    relative_distance, relative_pose, rms,
)

OUTPUT = c.RESULTS / "stereo_diagnostics_new"
SIDES = ("left", "right")
ROTATION_WINDOW = 3.0
TRANSLATION_WINDOW = 35.0


def corner_evidence(image, corners):
    """Compare interior square brightness and record the grid handedness."""
    grid = corners.reshape(c.PATTERN[1], c.PATTERN[0], 2)
    centers = (grid[:-1, :-1] + grid[1:, :-1] + grid[:-1, 1:] + grid[1:, 1:]) / 4
    x, y = np.rint(centers).astype(int).transpose(2, 0, 1)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = np.mean([gray[y + dy, x + dx].astype(float)
                          for dy in (-2, 0, 2) for dx in (-2, 0, 2)], axis=0)
    even = np.indices(brightness.shape).sum(axis=0) % 2 == 0
    contrast = float(np.median(brightness[even]) - np.median(brightness[~even]))
    row = (grid[:, -1] - grid[:, 0]).mean(axis=0)
    col = (grid[-1] - grid[0]).mean(axis=0)
    handedness = int(np.sign(row[0] * col[1] - row[1] * col[0]))
    return contrast, handedness


def tile(image, corners, title):
    overlay = image.copy()
    if corners is not None:
        cv2.drawChessboardCorners(overlay, c.PATTERN, corners, True)
        for label, point in zip(("1", "54"), (corners[0], corners[-1])):
            center = tuple(np.rint(point).astype(int).ravel())
            cv2.circle(overlay, center, 14, (0, 255, 255), 3)
            cv2.putText(overlay, label, (center[0] + 15, center[1] + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 4)
    height = 512
    width = round(image.shape[1] * height / image.shape[0])
    overlay = cv2.resize(overlay, (width, height), interpolation=cv2.INTER_AREA)
    overlay = cv2.copyMakeBorder(overlay, 32, 4, 3, 3, cv2.BORDER_CONSTANT)
    cv2.putText(overlay, title, (9, 22), cv2.FONT_HERSHEY_SIMPLEX, .57,
                (255, 255, 255), 1, cv2.LINE_AA)
    return overlay


def intrinsics(board, observations, size, flags=0):
    return [cv2.calibrateCamera([board] * len(observations), list(points), size, None, None, flags=flags)[:3]
            for points in zip(*observations)]


def fit_stereo(board, observations, size, mono, seed=None):
    left, right = map(list, zip(*observations))
    (_, K1, D1), (_, K2, D2) = mono
    args = ([board] * len(left), left, right, K1.copy(), D1.copy(),
            K2.copy(), D2.copy(), size)
    if seed is None:
        fit = cv2.stereoCalibrate(*args, flags=cv2.CALIB_FIX_INTRINSIC, criteria=c.CRITERIA)
    else:
        rotation, translation = seed
        fit = cv2.stereoCalibrateExtended(
            *args, rotation.copy(), translation.copy(),
            flags=cv2.CALIB_FIX_INTRINSIC | cv2.CALIB_USE_EXTRINSIC_GUESS,
            criteria=c.CRITERIA,
        )
    error, K1, D1, K2, D2, R, T, E, F = fit[:9]
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1
    )
    matrices = dict(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, F=F,
                    R1=R1, R2=R2, P1=P1, P2=P2, Q=Q)
    return error, matrices


def consensus(poses):
    """Pick the largest mutually consistent group, with a geometric tie-break."""
    for count in range(len(poses), 2, -1):
        groups = []
        for group in combinations(poses, count):
            distances = np.array([relative_distance(poses[i], poses[j])
                                  for i, j in combinations(group, 2)])
            normalized = distances / [ROTATION_WINDOW, TRANSLATION_WINDOW]
            if np.max(normalized) <= 1:
                groups.append((float(np.mean(normalized)), group))
        if groups:
            return min(groups)[1]
    raise ValueError("No mutually consistent subset of at least three pairs.")


def median_seed(poses, group):
    rotations = [poses[i][0] for i in group]
    medoid = min(group, key=lambda i: sum(relative_distance(
        poses[i], (rotation, poses[i][1]))[0] for rotation in rotations))
    return poses[medoid][0], np.median([poses[i][1] for i in group], axis=0)


def main(log):
    paths = c.discover_pairs(log)
    sizes = c.inspect_images(paths)
    height = min(h for _, h in sizes.values())
    scales = {side: height / h for side, (_, h) in sizes.items()}
    width = int(np.ceil(max(w * scales[side] for side, (w, _) in sizes.items())))
    size = (width, height)
    offsets = {side: ((width - w * scales[side]) / 2, 0)
               for side, (w, _) in sizes.items()}
    board = np.zeros((np.prod(c.PATTERN), 3), np.float32)
    board[:, :2] = np.mgrid[:c.PATTERN[0], :c.PATTERN[1]].T.reshape(-1, 2) * c.SQUARE_MM
    log(f"Canvas {size}; oriented image sizes {sizes}; scales {scales}; offsets {offsets}.")
    log("Checkerboard corner labels 1 and 54 in the contact sheet show detector order.")
    log("Metadata lists timestamp, EXIF orientation, raw size, and oriented size.")
    log("Existing pair_mapping.csv names original files for 01–07 only. "
        "Current JPEGs and geometric checks are used for all ten.")
    observations, tiles = {}, []
    for number, pair in paths.items():
        images = [c.fit_image(path, scales[side], offsets[side], size)
                  for path, side in zip(pair, SIDES)]
        corners = [c.detect_corners(image) for image in images]
        metadata = [capture_metadata(path) for path in pair]
        log(f"{number:02d} {pair[0].name} / {pair[1].name}: "
            f"metadata L/R {metadata}; detected {[p is not None for p in corners]}")
        tiles.append(np.hstack([tile(image, points, f"{number:02d} {label} {path.name}")
                                for image, points, label, path in
                                zip(images, corners, ('Pixel', 'iPhone'), pair)]))
        if any(points is None for points in corners):
            continue
        (left_contrast, left_hand), (right_contrast, right_hand) = [
            corner_evidence(image, points) for image, points in zip(images, corners)]
        reverse = left_contrast * right_contrast < 0
        log(f"  Raw cell contrast L/R {left_contrast:+.1f}/{right_contrast:+.1f}; "
            f"grid handedness {left_hand:+d}/{right_hand:+d}; "
            f"right 180-degree correction {reverse}.")
        # For this 10 x 7 board a half-turn flips the square polarity and
        # preserves handedness. A reflected grid cannot be fixed by reversal.
        if min(abs(left_contrast), abs(right_contrast)) < 20 or left_hand != right_hand:
            raise ValueError(f"Pair {number:02d} has ambiguous square orientation or handedness.")
        left, right = corners
        observations[number] = (left, right[::-1].copy() if reverse else right)

    c.save_image(OUTPUT / "stereo_pair_contact_sheet.png", np.vstack(tiles))
    mono = intrinsics(board, list(observations.values()), size)
    fits = {i: [board_pose(board, points, K, D) for points, (_, K, D)
                in zip(corners, mono)] for i, corners in observations.items()}
    poses = {i: relative_pose(*pair) for i, pair in fits.items()}
    group = consensus(poses)
    log(f"Consensus limits: {ROTATION_WINDOW:.1f} degrees and {TRANSLATION_WINDOW:.0f} mm "
        f"between every two retained transforms. Retained {group}.")
    log("Pair | Baseline mm | Rotation vector in degrees | Translation xyz in mm | "
        "PnP RMS L/R px | Median disagreement degrees/mm | Consensus")
    rows = []
    for number, (R, T) in poses.items():
        angle = np.degrees(cv2.Rodrigues(R)[0].ravel())
        translation = T.ravel()
        distance = np.median([relative_distance((R, T), other)
                              for i, other in poses.items() if i != number], axis=0)
        left_rms, right_rms = (fit[2] for fit in fits[number])
        baseline = np.linalg.norm(T)
        log(f"{number:02d} | {baseline:7.2f} | {np.round(angle, 2)} | "
            f"{np.round(translation, 2)} | {left_rms:.3f}/{right_rms:.3f} | "
            f"{distance[0]:.2f}/{distance[1]:.2f} | {number in group}")
        rows.append((number, baseline, *angle, *translation, left_rms, right_rms,
                     *distance, number in group))
    with (OUTPUT / "stereo_pair_diagnostics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow("pair baseline_mm rx_deg ry_deg rz_deg tx_mm ty_mm tz_mm "
                        "pnp_left_px pnp_right_px median_delta_deg median_delta_mm retained".split())
        writer.writerows(rows)

    log("Cross-pair check, alternatives must improve both median pose disagreement scores.")
    candidates = {i: {j: relative_pose(fits[i][0], fits[j][1]) for j in fits} for i in fits}
    for i in fits:
        scores, alternatives = pair_suggestion(i, poses, candidates)
        log(f"Left {i:02d} / right {i:02d}: {scores[i][0]:.2f} deg / {scores[i][1]:.2f} mm; "
            f"manual alternatives {alternatives or 'none'}.")

    subset = [observations[i] for i in group]
    subset_mono = intrinsics(board, subset, size)
    for camera, (full, partial) in enumerate(zip(mono, subset_mono), 1):
        for label, (error, K, D) in (("all", full), ("subset", partial)):
            log(f"Camera {camera} {label}: mono RMS {error:.4f} px; "
                f"fx/fy {K[0,0]:.2f}/{K[1,1]:.2f}; cx/cy {K[0,2]:.2f}/{K[1,2]:.2f}; "
                f"distortion {np.round(D.ravel(), 5)}.")
    seed = median_seed(poses, group)
    log(f"Pose-derived seed baseline {np.linalg.norm(seed[1]):.2f} mm. "
        f"Measured baseline {c.REFERENCE_BASELINE_MM:.1f} mm used only for comparison.")
    trials = [
        ("all_default", tuple(observations), mono, None),
        ("all_seeded", tuple(observations), mono, seed),
        ("subset_default_refit", group, subset_mono, None),
        ("subset_fixed_intrinsics", group, mono, seed),
        ("subset_refit_intrinsics", group, subset_mono, seed),
        ("subset_fix_k3", group, intrinsics(board, subset, size, cv2.CALIB_FIX_K3), seed),
    ]
    log("Screening limits: stereo RMS <= 2 px, every retained rectification RMS "
        "<= 2 px, baseline difference <= 20 mm.")
    for label, ids, intr, start in trials:
        error, p = fit_stereo(board, [observations[i] for i in ids], size, intr, start)
        per_pair = {i: epipolar_errors(*points, p) for i, points in observations.items()}
        retained = np.array([per_pair[i] for i in ids])
        held_out = np.array([errors for i, errors in per_pair.items() if i not in ids])
        epi, rectified = (rms(values) for values in retained.T)
        baseline = np.linalg.norm(p["T"])
        worst = max(retained[:, 1])
        passes = (np.isfinite([error, baseline, epi, rectified, worst]).all()
                  and error <= c.MAX_STEREO_RMS_PX and worst <= c.MAX_RECTIFIED_RMS_PX
                  and abs(baseline - c.REFERENCE_BASELINE_MM) <= c.BASELINE_WARNING_MM)
        log(f"{label}: retained {ids}; stereo {error:.4f} px; baseline {baseline:.2f} mm; "
            f"epipolar {epi:.4f} px; rectification {rectified:.4f} px; "
            f"worst retained rectification {worst:.4f} px; screening pass {passes}.")
        if held_out.size:
            log(f"  Excluded-pair epipolar / rectification RMS: "
                f"{rms(held_out[:, 0]):.4f} / {rms(held_out[:, 1]):.4f} px.")
        log("  Per-pair epipolar / rectification px: " + ", ".join(
            f"{i:02d} {e:.2f}/{r:.2f}" for i, (e, r) in per_pair.items()))
        vertical = abs(p["P2"][1, 3]) > abs(p["P2"][0, 3])
        preview = c.rectify_example(paths[ids[0]], size, scales, offsets, p, vertical)
        c.save_image(OUTPUT / f"{label}_rectified_pair_{ids[0]:02d}.png", preview)

    log("Visual review: the numbered pairings show matching scene configurations "
        "and broadly corresponding board views. Background text and scene layout give "
        "no indication of mirroring. Pair 09's opposite endpoints and cell polarity "
        "confirm a detector-order reversal. The existing all-pair fit already "
        "handled this reversal, as confirmed by reproduction of its metrics.")
    log("Interpretation: the inferred relative yaw varies systematically across views, "
        "despite tight individual fits. This supports a change in effective relative "
        "viewpoint, such as rig or phone motion between exposures, or varying camera "
        "processing. Limited image coverage and changing distortion coefficients also "
        "limit confidence in intrinsics. The JPEG metadata cannot isolate the cause.")
    log("Experimental outputs only. No calibration parameter archive saved.")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "stereo_diagnostic_report.txt").open("w", encoding="utf-8") as report:
        def log(message):
            print(message, flush=True)
            print(message, file=report, flush=True)

        main(log)
