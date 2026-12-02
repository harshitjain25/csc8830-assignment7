"""Inspect the stereo inputs and saved calibration without fitting new parameters.

Run:    ./venv/bin/python diagnose_stereo.py
Needs:  the photo pairs in calibration/ and the saved calibration/stereo_parameters.npz.
Writes: results/stereo_diagnostic_report.txt and results/stereo_pair_diagnostics.csv.
"""

import csv
from itertools import combinations

import cv2
import numpy as np
from PIL import Image, ImageOps

from calibrate_stereo import (
    CALIBRATION, RESULTS, PATTERN, SQUARE_MM, align_corner_order, detect_corners,
    REFERENCE_BASELINE_MM, fit_image, image_path, save_image,
)

SIDES = ("left", "right")
PAIRS = range(1, 8)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def capture_metadata(path):
    with Image.open(path) as photo:
        exif = photo.getexif()
        details = exif.get_ifd(34665)
        timestamp = details.get(36867, exif.get(36867))
        subsecond = details.get(37521, exif.get(37521))
        offset = details.get(36881, exif.get(36881))
        if timestamp:
            time = str(timestamp)
            if subsecond:
                time += f".{subsecond}"
            time += f" {offset}" if offset else " (timezone missing)"
        else:
            time = "missing DateTimeOriginal"
        return time, exif.get(274), photo.size, ImageOps.exif_transpose(photo).size


def board_pose(board, corners, K, D):
    ok, rotation, translation = cv2.solvePnP(board, corners, K, D)
    if not ok:
        raise ValueError("solvePnP failed for a detected checkerboard.")
    fitted, _ = cv2.projectPoints(board, rotation, translation, K, D)
    residual = fitted.reshape(-1, 2) - corners.reshape(-1, 2)
    return cv2.Rodrigues(rotation)[0], translation, rms(np.linalg.norm(residual, axis=1))


def relative_pose(left, right):
    left_R, left_T, _ = left
    right_R, right_T, _ = right
    rotation = right_R @ left_R.T
    return rotation, right_T - rotation @ left_T


def rotation_deg(rotation):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(rotation)[0])))


def epipolar_errors(left, right, p):
    # F acts on undistorted canvas pixels, not the distorted measurements.
    a, b = [cv2.convertPointsToHomogeneous(
        cv2.undistortPoints(points, p[f"K{j}"], p[f"D{j}"], P=p[f"K{j}"])
    ).reshape(-1, 3) for j, points in enumerate((left, right), 1)]
    right_lines = a @ p["F"].T
    left_lines = b @ p["F"]
    residual = np.abs(np.sum(b * right_lines, axis=1))
    symmetric = [residual / np.linalg.norm(lines[:, :2], axis=1)
                 for lines in (left_lines, right_lines)]
    rectified = [cv2.undistortPoints(
        points, p[f"K{j}"], p[f"D{j}"], R=p[f"R{j}"], P=p[f"P{j}"]
    ) for j, points in enumerate((left, right), 1)]
    axis = int(abs(p["P2"][0, 3]) >= abs(p["P2"][1, 3]))
    return rms(symmetric), rms(rectified[0][..., axis] - rectified[1][..., axis])


def relative_distance(first, second):
    return rotation_deg(first[0] @ second[0].T), float(np.linalg.norm(first[1] - second[1]))


def pair_suggestion(number, poses, candidates):
    # Score each candidate against the other numbered pairs, leaving out any
    # reference involving either candidate image. Median limits outlier influence.
    scores, alternatives = {}, []
    for right, pose in candidates[number].items():
        reference = [other for i, other in poses.items() if i not in (number, right)]
        if not reference:
            continue
        scores[right] = np.median([relative_distance(pose, other) for other in reference], axis=0)
        current = np.median([relative_distance(poses[number], other)
                             for other in reference], axis=0)
        if right != number and np.all(scores[right] < current):
            alternatives.append(right)
    return scores, alternatives


def contact_tile(image, corners, side, number):
    shown = image.copy()
    if corners is not None:
        cv2.drawChessboardCorners(shown, PATTERN, corners, True)
    height = 360
    width = round(image.shape[1] * height / image.shape[0])
    shown = cv2.resize(shown, (width, height), interpolation=cv2.INTER_AREA)
    shown = cv2.copyMakeBorder(shown, 34, 4, 3, 3, cv2.BORDER_CONSTANT)
    camera = "Pixel" if side == "left" else "iPhone"
    label = f"{number:02d}  {side.title()} / {camera}"
    if corners is None:
        label += "  (no corners)"
    cv2.putText(shown, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                0.57, (255, 255, 255), 1, cv2.LINE_AA)
    return shown


def main():
    with np.load(CALIBRATION / "stereo_parameters.npz") as archive:
        p = dict(archive)
    size = tuple(int(value) for value in p["image_size"])
    board = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    board[:, :2] = np.mgrid[:PATTERN[0], :PATTERN[1]].T.reshape(-1, 2) * SQUARE_MM
    report = [
        "Stereo pair diagnosis",
        "Input: seven numbered Pixel/iPhone pairs and saved intrinsics and stereo calibration.",
        "PnP fits the 38.1 mm planar checkerboard separately in each frame.",
        "Relative transform maps Pixel coordinates into iPhone coordinates.",
        f"Saved stereo fit: {float(p['stereo_rms']):.4f} px RMS, "
        f"{float(p['baseline_mm']):.2f} mm baseline.",
        f"Measured lens-to-lens reference: {REFERENCE_BASELINE_MM:.1f} mm. "
        f"Saved estimate minus reference: "
        f"{float(p['baseline_mm']) - REFERENCE_BASELINE_MM:+.2f} mm.",
        f"Common canvas: {size[0]} x {size[1]} px.",
    ]
    for j, side in enumerate(SIDES, 1):
        w, h = p[f"{side}_original_size"]
        report.append(
            f"{side}: oriented {w} x {h}, ratio {w / h:.5f}, "
            f"scale {float(p[f'{side}_scale']):.6f}, offset {p[f'{side}_offset'].tolist()}, "
            f"fx/fy {p[f'K{j}'][0, 0]:.2f}/{p[f'K{j}'][1, 1]:.2f} px, "
            f"distortion {np.round(p[f'D{j}'].ravel(), 5).tolist()}."
        )

    frames, corners, metadata, fits = {}, {}, {}, {}
    for j, side in enumerate(SIDES, 1):
        for number in PAIRS:
            path = image_path(side, number)
            key = (side, number)
            metadata[key] = capture_metadata(path)
            if metadata[key][3] != tuple(p[f"{side}_original_size"]):
                raise ValueError(f"{path.name} oriented dimensions differ from the saved calibration.")
            frames[key] = fit_image(path, float(p[f"{side}_scale"]),
                                    tuple(p[f"{side}_offset"]), size)
            corners[key] = detect_corners(frames[key])
            if corners[key] is not None:
                fits[key] = board_pose(board, corners[key], p[f"K{j}"], p[f"D{j}"])

    report += [
        "",
        "Capture metadata",
        "DateTimeOriginal is used when available. Time differences require comparable clocks.",
        "File modification times and filename sequence are not capture-time evidence.",
    ]
    rows, tiles, poses, candidates = [], [], {}, {}
    for number in PAIRS:
        left, right = (corners[side, number] for side in SIDES)
        row = {"pair": f"{number:02d}"}
        for side in SIDES:
            stamp, orientation, raw, oriented = metadata[side, number]
            row.update({f"{side}_timestamp": stamp, f"{side}_exif_orientation": orientation,
                        f"{side}_raw_size": f"{raw[0]}x{raw[1]}",
                        f"{side}_oriented_size": f"{oriented[0]}x{oriented[1]}"})
        report.append(f"{number:02d}: left {row['left_timestamp']}, "
                      f"right {row['right_timestamp']}, EXIF orientation "
                      f"{row['left_exif_orientation']}/{row['right_exif_orientation']}.")
        if left is not None and right is not None:
            aligned = align_corner_order(left, right)
            row["right_order_reversed"] = not np.array_equal(right, aligned)
            left_fit = fits["left", number]
            right_fit = board_pose(board, aligned, p["K2"], p["D2"])
            rotation, translation = poses[number] = relative_pose(left_fit, right_fit)
            rotvec = np.degrees(cv2.Rodrigues(rotation)[0].ravel())
            epi, rectified = epipolar_errors(left, aligned, p)
            row.update(zip(("rx_deg", "ry_deg", "rz_deg", "tx_mm", "ty_mm", "tz_mm"),
                           (*rotvec, *translation.ravel())))
            row.update(baseline_mm=float(np.linalg.norm(translation)),
                       rotation_vs_saved_deg=relative_distance(poses[number], (p["R"], p["T"]))[0],
                       left_pnp_px=left_fit[2],
                       right_pnp_px=right_fit[2], epipolar_px=epi, rectified_px=rectified)
            row["baseline_minus_reference_mm"] = row["baseline_mm"] - REFERENCE_BASELINE_MM
            right = aligned
        row["both_detected"] = number in poses
        tiles.append(np.hstack([contact_tile(frames[side, number], points, side, number)
                                for side, points in zip(SIDES, (left, right))]))
        rows.append(row)

    report += ["", "Numbered-pair geometry",
               "Epipolar RMS uses symmetric point-to-line distances on undistorted pixels. "
               "Rectified RMS measures the coordinate perpendicular to the epipolar lines."]
    for row in rows:
        number = int(row["pair"])
        if number in poses and len(poses) > 1:
            disagreement = [relative_distance(poses[number], pose)
                            for i, pose in poses.items() if i != number]
            row["median_rotation_disagreement_deg"], row["median_translation_disagreement_mm"] = (
                np.median(disagreement, axis=0)
            )
        if not row["both_detected"]:
            report.append(f"{row['pair']}: missing checkerboard detection.")
            continue
        report.append(
            "{pair}: rotation vector ({rx_deg:.2f}, {ry_deg:.2f}, {rz_deg:.2f}) deg, "
            "T ({tx_mm:.2f}, {ty_mm:.2f}, {tz_mm:.2f}) mm, baseline {baseline_mm:.2f} mm, "
            "PnP RMS {left_pnp_px:.3f}/{right_pnp_px:.3f} px, "
            "epipolar {epipolar_px:.2f} px, rectified {rectified_px:.2f} px, "
            "rotation vs saved {rotation_vs_saved_deg:.2f} deg, "
            "right corner order reversed {right_order_reversed}.".format(**row)
        )
    valid = [row for row in rows if row["both_detected"]]
    for label, field in (("Epipolar RMS", "epipolar_px"), ("Rectified RMS", "rectified_px")):
        ranked = sorted(valid, key=lambda row: row[field], reverse=True)
        report.append(f"{label}, worst first: " +
                      ", ".join(f"{r['pair']} ({r[field]:.2f} px)" for r in ranked))
    baselines = [row["baseline_mm"] for row in valid]
    if baselines:
        report.append(f"Per-pair baseline range: {min(baselines):.2f}–{max(baselines):.2f} mm. "
                      f"Signed difference from measured reference: "
                      f"{min(baselines) - REFERENCE_BASELINE_MM:+.2f} to "
                      f"{max(baselines) - REFERENCE_BASELINE_MM:+.2f} mm.")
    differences = [relative_distance(a, b) for a, b in combinations(poses.values(), 2)]
    if differences:
        for label, values in zip(("rotation (deg)", "translation (mm)"), zip(*differences)):
            report.append(f"Pair-to-pair {label}: median {np.median(values):.2f}, "
                          f"max {max(values):.2f}.")

    report += ["", "View diversity"]
    for side in SIDES:
        views = [fit for (camera, _), fit in fits.items() if camera == side]
        depths = [fit[1][2, 0] for fit in views]
        normals = [fit[0][:, 2] for fit in views]
        angles = [np.degrees(np.arccos(np.clip(a @ b, -1, 1)))
                  for a, b in combinations(normals, 2)]
        points = [value.reshape(-1, 2) for (camera, _), value in corners.items()
                  if camera == side and value is not None]
        if depths:
            raw_xy = (np.vstack(points) - p[f"{side}_offset"]) / p[f"{side}_scale"]
            low, high = raw_xy.min(axis=0), raw_xy.max(axis=0)
            coverage = (high - low) / p[f"{side}_original_size"]
            report.append(f"{side}: combined corner envelope spans "
                          f"{coverage[0]:.0%} of native width and {coverage[1]:.0%} of height.")
            report.append(f"{side}: board-origin depth {min(depths):.0f}–{max(depths):.0f} mm, "
                          f"maximum change in board normal {max(angles, default=0):.1f} deg.")

    report += ["", "Cross-pair check for manual confirmation",
               "Scores below are median rotation and translation disagreements against "
               "the other numbered pairs, excluding both candidate indices from the reference. "
               "A lower score is a clue only. Nearby checkerboard poses can be ambiguous."]
    for number in poses:
        candidates[number] = {
            other: relative_pose(
                fits["left", number],
                board_pose(board, align_corner_order(corners["left", number], right),
                           p["K2"], p["D2"]),
            )
            for other in PAIRS if (right := corners["right", other]) is not None
        }
        scores, alternatives = pair_suggestion(number, poses, candidates)
        if number in scores:
            report.append(f"Left {number:02d}, right {number:02d} score "
                          f"{scores[number][0]:.2f} deg / {scores[number][1]:.2f} mm. "
                          "Alternatives improving both metrics: " +
                          (", ".join(f"{i:02d} ({scores[i][0]:.2f} deg / "
                                    f"{scores[i][1]:.2f} mm)" for i in alternatives) or "none"))
            rows[number - 1]["alternate_right_candidates"] = " ".join(
                f"{i:02d}" for i in alternatives)

    report += [
        "",
        "Interpretation",
        "Matching: Use the sheet to compare board tilt and background framing. "
        "Visual similarity and sequence numbers cannot establish that the rig stayed still. "
        "Any suggested alternate needs manual confirmation against the source captures.",
        "Rig stability: Variation in inferred relative rotation and translation can come "
        "from movement between exposures, changes to the mount, or biased intrinsics. "
        "A square-size error rescales the translations but cannot explain rotation scatter.",
        "Pose coverage: The corner envelope and depth range describe where the camera "
        "model was constrained. Low PnP error on these same views does not validate "
        "intrinsics at image edges or under changed focus, zoom, or phone processing.",
        "Preprocessing: PnP and epipolar checks use the saved common-canvas transforms. "
        "Equal heights and unit scales mean the resolution difference is handled by a "
        "constant horizontal offset. Check the original files for focus, lens selection, "
        "zoom, and processing metadata before attributing residual errors to the camera model.",
        "Scale: Verify the displayed square size and measure the lens-center separation. "
        "Compare those measurements with the per-pair translations and the saved fit.",
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    save_image(RESULTS / "stereo_pair_contact_sheet.png", np.vstack(tiles))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (RESULTS / "stereo_pair_diagnostics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return report


if __name__ == "__main__":
    lines = main()
    output = "\n".join(lines) + "\n"
    (RESULTS / "stereo_diagnostic_report.txt").write_text(output, encoding="utf-8")
    print(output, end="")
