"""Calibrate the Pixel and iPhone stereo rig from matching checkerboard pairs.

Part 1. Fits one stereo calibration over all pairs. On my photos this exits
with status 1 because the fit fails its checks (the phones moved between shots),
but it still writes the metrics and corner images.

Run:    ./venv/bin/python calibrate_stereo.py
        ./venv/bin/python calibrate_stereo.py --square-size 38.1 --output-dir results/corrected_checkerboard/global_38_1_reference
Needs:  the photo pairs in calibration/left and calibration/right.
Writes: results/corrected_checkerboard/global/ unless --output-dir is given.
"""

import argparse
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
CALIBRATION = ROOT / "calibration"
RESULTS = ROOT / "results"
PATTERN = (9, 6)
SQUARE_MM = 38.1  # Historical scale used by the legacy diagnostic scripts.
SQUARE_SIZE_MM = 33.7
CORRECTED_RESULTS = RESULTS / "corrected_checkerboard"
REFERENCE_BASELINE_MM = 203.2
BASELINE_WARNING_MM = 20.0
MIN_PAIRS = 3
MAX_STEREO_RMS_PX = 2.0
MAX_RECTIFIED_RMS_PX = 2.0
CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)


def image_path(side, number):
    return CALIBRATION / side / f"{side}_{number:02d}.jpg"


def discover_pairs(log):
    """Match numbered image files by numeric ID and sort in capture order."""
    images = {}
    for side in ("left", "right"):
        paths = {}
        pattern = re.compile(rf"{side}_([0-9]+)\.(?:jpe?g|png)", re.IGNORECASE)
        for path in sorted((CALIBRATION / side).iterdir()):
            match = pattern.fullmatch(path.name)
            if match and path.is_file():
                number = int(match[1])
                if number in paths:
                    raise ValueError(f"Ambiguous {side} pair {number:02d}: "
                                     f"{paths[number].name} and {path.name}.")
                paths[number] = path
        images[side] = paths

    left, right = images["left"], images["right"]
    for number in sorted(left.keys() ^ right.keys()):
        side = "right" if number in left else "left"
        log(f"Skipping unmatched pair {number:02d}: missing {side} image.")
    pairs = {number: (left[number], right[number])
             for number in sorted(left.keys() & right.keys())}
    log(f"Discovered {len(pairs)} matching stereo pairs.")
    if not pairs:
        raise ValueError("No matching numbered images in calibration/left and calibration/right.")
    return pairs


def inspect_images(pairs):
    """Require a consistent oriented frame size within each camera's set."""
    sizes = {}
    for index, side in enumerate(("left", "right")):
        camera_sizes = set()
        for paths in pairs.values():
            with Image.open(paths[index]) as image:
                width, height = image.size
                if image.getexif().get(274) in (5, 6, 7, 8):
                    width, height = height, width
                camera_sizes.add((width, height))
        if len(camera_sizes) != 1:
            raise ValueError(f"{side} has inconsistent oriented dimensions {sorted(camera_sizes)}. "
                             "Use the same camera mode and orientation for all captures.")
        sizes[side] = camera_sizes.pop()
    return sizes


def fit_image(path, scale, offset, size):
    with Image.open(path) as photo:
        rgb = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if scale == 1 and offset == (0, 0) and image.shape[1::-1] == size:
        return image
    # A uniform affine transform preserves aspect ratio, including when the
    # scaled dimensions are fractional. The unused canvas is filled with black.
    transform = np.array([[scale, 0, offset[0]], [0, scale, offset[1]]])
    return cv2.warpAffine(image, transform, size, flags=cv2.INTER_LINEAR)


def detect_corners(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(
            gray, PATTERN, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
        )
        if found:
            return corners

    found, corners = cv2.findChessboardCorners(
        gray, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if found:
        return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA)
    return None


def align_corner_order(left, right):
    """Resolve a 180-degree ordering flip for cameras with similar orientation."""
    def axes(corners):
        grid = corners.reshape(PATTERN[1], PATTERN[0], 2)
        row = (grid[:, -1] - grid[:, 0]).mean(axis=0)
        col = (grid[-1] - grid[0]).mean(axis=0)
        return row / np.linalg.norm(row), col / np.linalg.norm(col)

    if sum(np.dot(a, b) for a, b in zip(axes(left), axes(right))) < 0:
        return right[::-1].copy()
    return right


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def collect_pairs(pairs, sizes, log, corners_dir=RESULTS / "calibration_corners"):
    height = min(height for _, height in sizes.values())
    scales = {side: height / h for side, (_, h) in sizes.items()}
    width = int(np.ceil(max(w * scales[side] for side, (w, _) in sizes.items())))
    size = (width, height)
    offsets = {side: ((width - w * scales[side]) / 2, 0)
               for side, (w, _) in sizes.items()}
    for side, (w, h) in sizes.items():
        log(f"{side.title()} oriented size {w} x {h}, aspect ratio {w / h:.6f}, "
            f"scale {scales[side]:.8f}, horizontal padding {offsets[side][0]:.2f} px per side.")
    log(f"Common calibration canvas {width} x {height} pixels.")

    corners_dir.mkdir(parents=True, exist_ok=True)
    valid = []
    for number, paths in pairs.items():
        images = [fit_image(path, scales[side], offsets[side], size)
                  for side, path in zip(("left", "right"), paths)]
        left, right = [detect_corners(image) for image in images]
        accepted = left is not None and right is not None
        log(f"Pair {number:02d} | left {'found' if left is not None else 'failed'} | "
            f"right {'found' if right is not None else 'failed'} | "
            f"{'accepted' if accepted else 'rejected'}")
        if accepted:
            right = align_corner_order(left, right)
            valid.append((number, left, right))
        for side, image, corners in zip(("left", "right"), images, (left, right)):
            if corners is not None:
                cv2.drawChessboardCorners(image, PATTERN, corners, True)
            else:
                cv2.putText(image, "Checkerboard not detected", (24, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)
            save_image(corners_dir / f"{side}_{number:02d}.jpg", image)
    return valid, size, scales, offsets


def rectification_residual(left, right, matrices, vertical):
    points = [cv2.undistortPoints(
        corners, matrices[f"K{camera}"], matrices[f"D{camera}"],
        R=matrices[f"R{camera}"], P=matrices[f"P{camera}"],
    ) for camera, corners in enumerate((left, right), 1)]
    axis = 0 if vertical else 1
    residual = points[0][..., axis] - points[1][..., axis]
    if not np.isfinite(residual).all():
        raise ValueError("Rectified checkerboard coordinates are non-finite.")
    return residual


def rectify_example(paths, size, scales, offsets, matrices, vertical):
    images = []
    for camera, (side, path) in enumerate(zip(("left", "right"), paths), 1):
        K, D, rotation, projection = (matrices[f"{key}{camera}"] for key in ("K", "D", "R", "P"))
        map_x, map_y = cv2.initUndistortRectifyMap(K, D, rotation, projection, size, cv2.CV_32FC1)
        image = fit_image(path, scales[side], offsets[side], size)
        images.append(cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR))

    preview = np.hstack(images)
    if vertical:
        for start in (0, size[0]):
            for x in range(64, size[0], 128):
                cv2.line(preview, (start + x, 0), (start + x, size[1] - 1), (0, 220, 0), 1)
    else:
        for y in range(64, size[1], 128):
            cv2.line(preview, (0, y), (preview.shape[1] - 1, y), (0, 220, 0), 1)

    return preview


def checkerboard_points(square_mm):
    """Return row-major points with one physical spacing on both axes."""
    if not np.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("Checkerboard square size must be positive and finite.")
    board = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    board[:, :2] = np.mgrid[:PATTERN[0], :PATTERN[1]].T.reshape(-1, 2) * square_mm
    return board


def calibrate(log, square_mm=SQUARE_SIZE_MM, output_dir=CORRECTED_RESULTS / "global"):
    log(f"Checkerboard {PATTERN[0]} x {PATTERN[1]} internal corners, {square_mm} mm squares.")
    pairs = discover_pairs(log)
    sizes = inspect_images(pairs)
    valid, size, scales, offsets = collect_pairs(pairs, sizes, log, output_dir / "calibration_corners")
    log(f"Valid stereo pairs: {len(valid)} of {len(pairs)}.")
    if len(valid) < MIN_PAIRS:
        raise ValueError(f"Need at least {MIN_PAIRS} usable pairs. Check the corner overlays, "
                         "board visibility, focus, and the 9 x 6 internal-corner count.")

    board = checkerboard_points(square_mm)
    objects = [board for _ in valid]
    pair_numbers, left_points, right_points = map(list, zip(*valid))

    left_rms, K1, D1, _, _ = cv2.calibrateCamera(objects, left_points, size, None, None)
    right_rms, K2, D2, _, _ = cv2.calibrateCamera(objects, right_points, size, None, None)
    stereo_rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objects, left_points, right_points, K1, D1, K2, D2, size,
        flags=cv2.CALIB_FIX_INTRINSIC, criteria=CRITERIA,
    )
    baseline = float(np.linalg.norm(T))
    if baseline <= np.finfo(float).eps or min(K1[0, 0], K1[1, 1], K2[0, 0], K2[1, 1]) <= 0:
        raise ValueError("Calibration produced degenerate focal lengths or baseline.")
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1
    )
    matrices = dict(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F,
                    R1=R1, R2=R2, P1=P1, P2=P2, Q=Q)
    if not all(np.isfinite(value).all() for value in
               (*matrices.values(), left_rms, right_rms, stereo_rms, baseline)):
        raise ValueError("Calibration produced non-finite parameters or errors.")

    log(f"Left reprojection RMS: {left_rms:.4f} px")
    log(f"Right reprojection RMS: {right_rms:.4f} px")
    log(f"Stereo reprojection RMS: {stereo_rms:.4f} px")
    difference = abs(baseline - REFERENCE_BASELINE_MM)
    log(f"Estimated baseline: {baseline:.2f} mm | measured reference: "
        f"{REFERENCE_BASELINE_MM:.1f} mm | absolute difference: {difference:.2f} mm")
    if difference > BASELINE_WARNING_MM:
        log(f"WARNING: Baseline difference exceeds {BASELINE_WARNING_MM:.0f} mm. "
            "Check pair matching, board scale, pose diversity, and rig stability.")
    for key, matrix in matrices.items():
        log(f"{key}{' (mm)' if key == 'T' else ''} =\n{np.array2string(matrix, precision=8)}")

    vertical = abs(P2[1, 3]) > abs(P2[0, 3])
    direction = "vertical" if vertical else "horizontal"
    residuals = [rectification_residual(left, right, matrices, vertical)
                 for _, left, right in valid]
    per_pair_rms = [float(np.sqrt(np.mean(residual ** 2))) for residual in residuals]
    for number, error in zip(pair_numbers, per_pair_rms):
        log(f"Rectified pair {number:02d}: {direction} epipolar lines, "
            f"RMS across lines {error:.4f} px.")
    rectified_rms = float(np.sqrt(np.mean(np.concatenate(residuals) ** 2)))
    worst_rms = max(per_pair_rms)
    log(f"Rectification RMS across all accepted pairs: {rectified_rms:.4f} px "
        f"(worst pair {pair_numbers[per_pair_rms.index(worst_rms)]:02d}: {worst_rms:.4f} px).")
    preview = rectify_example(pairs[pair_numbers[0]], size, scales, offsets, matrices, vertical)
    save_image(output_dir / "stereo_rectified_example.png", preview)

    # Screen the fit on the calibration images before replacing the archive.
    # Passing these limits still requires independent measurement validation.
    passed = (stereo_rms <= MAX_STEREO_RMS_PX and worst_rms <= MAX_RECTIFIED_RMS_PX
              and difference <= BASELINE_WARNING_MM)
    metrics = dict(square_size_mm=square_mm, measured_baseline_mm=REFERENCE_BASELINE_MM,
                   accepted_pairs=pair_numbers, left_rms_px=left_rms, right_rms_px=right_rms,
                   stereo_rms_px=stereo_rms, baseline_mm=baseline,
                   rectification_rms_px=rectified_rms, per_pair_rectification_rms_px=per_pair_rms,
                   screening_pass=passed)
    (output_dir / "global_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n",
                                                    encoding="utf-8")
    if not passed:
        log(f"Calibration rejected. Limits: stereo RMS {MAX_STEREO_RMS_PX:.1f} px, "
            f"worst-pair rectification RMS {MAX_RECTIFIED_RMS_PX:.1f} px, "
            f"baseline difference {BASELINE_WARNING_MM:.0f} mm. Parameter archive was not updated.")
        return False

    np.savez(
        output_dir / "stereo_parameters.npz", **matrices,
        image_size=size, square_size_mm=square_mm, baseline_mm=baseline,
        left_rms=left_rms, right_rms=right_rms, stereo_rms=stereo_rms,
        valid_pairs=pair_numbers, left_original_size=sizes["left"],
        right_original_size=sizes["right"],
        left_scale=scales["left"], right_scale=scales["right"],
        left_offset=offsets["left"], right_offset=offsets["right"],
    )
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--square-size", type=float, default=SQUARE_SIZE_MM)
    parser.add_argument("--output-dir", type=Path, default=CORRECTED_RESULTS / "global")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(message):
        print(message, flush=True)
        lines.append(message)

    status = 0
    try:
        status = 0 if calibrate(log, args.square_size, args.output_dir) else 1
    except (OSError, ValueError, cv2.error) as error:
        log(f"Calibration failed: {error}")
        if isinstance(error, cv2.error):
            log("Check the corner overlays and pair matching. Poor pose diversity "
                "or inconsistent corner correspondences can make the solve unstable.")
        log("Any parameter archive or rectified preview from an earlier run may be stale.")
        status = 1
    (args.output_dir / "calibration_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return status


if __name__ == "__main__":
    sys.exit(main())
