"""Reconstruct the numbered laptop circle from the five new stereo pairs.

Part 1. Triangulates the numbered rim markers in each circle pair, fits a 3D
circle and reports the diameter.

Run:    ./venv/bin/python measure_real_circle.py
Needs:  the photo pairs in circle_capture/left and circle_capture/right.
Writes: results/part1_real_circle/ (measurements, per-pair images and poses).
"""

import csv
import json
import re

import cv2
import numpy as np
from PIL import Image, ImageOps

import calibrate_stereo as c
from analyze_stereo_subset import corner_evidence
from calibrate_per_pair import OUTPUT, SIDES, errors, rectified_points, solve_pair
from measure_stereo_shapes import measure_shape, physical_error

CAPTURE = c.ROOT / "circle_capture"
RESULTS = c.RESULTS / "part1_real_circle"
REFERENCE_MM = 152.4
# Inspected in the oriented native images. Each box encloses the numbered
# target on the laptop, independently of the checkerboard and scene objects.
SCREEN_ROIS = {
    1: ((890, 1090, 1130, 1300), (720, 1060, 950, 1260)),
    2: ((860, 1140, 1100, 1315), (675, 1110, 875, 1280)),
    3: ((810, 1130, 1010, 1385), (840, 1030, 1055, 1260)),
    4: ((855, 1150, 1090, 1380), (835, 1035, 1050, 1235)),
    5: ((820, 1000, 1060, 1240), (910, 970, 1160, 1190)),
}


def capture_pairs():
    cameras = []
    for side in SIDES:
        paths = {}
        for path in sorted((CAPTURE / side).iterdir()):
            match = re.fullmatch(rf"{side}_(\d+)\.jpg", path.name, re.IGNORECASE)
            if match and path.is_file():
                number = int(match[1])
                if number in paths:
                    raise ValueError(f"Duplicate {side} capture for pair {number:02d}.")
                paths[number] = path
        cameras.append(paths)
    left, right = cameras
    if set(left) != set(right) or set(left) != set(SCREEN_ROIS):
        raise ValueError("The script requires the five inspected stereo pairs and their screen ROIs.")
    return {i: (left[i], right[i]) for i in sorted(left)}


def red_markers(image, roi, cutoff=17):
    """Find dot centroids and apply the visually confirmed clockwise IDs."""
    x0, y0, x1, y1 = roi
    b, g, r = cv2.split(image[y0:y1, x0:x1].astype(np.int16))
    red = r - np.maximum(b, g)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats((red >= cutoff).astype(np.uint8))
    points = [
        centroids[label] + (x0, y0)
        for label in range(1, n)
        if 4 <= stats[label, cv2.CC_STAT_AREA] <= 180
        and 2 <= stats[label, cv2.CC_STAT_WIDTH] <= 18
        and 2 <= stats[label, cv2.CC_STAT_HEIGHT] <= 18
        and red[labels == label].max() >= 50
    ]
    if len(points) != 8:
        raise ValueError(f"Found {len(points)} red dots; eight are required for automatic ID assignment.")
    points = np.array(points)
    delta = points - points.mean(axis=0)
    ordered = points[np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))]
    # The printed 1 is at the top of every target in these specific captures.
    return np.roll(ordered, -int(ordered[:, 1].argmin()), axis=0)


def annotate(image, points):
    shown = image.copy()
    center = points.mean(axis=0)
    for number, position in enumerate(points, 1):
        x, y = np.rint(position).astype(int)
        direction = (position - center) / np.linalg.norm(position - center)
        text_xy = tuple(np.rint(position - 26 * direction - [5, -6]).astype(int))
        cv2.circle(shown, (x, y), 7, (10, 220, 255), 1, cv2.LINE_AA)
        for color, thickness in (((0, 0, 0), 4), ((10, 220, 255), 1)):
            cv2.putText(shown, str(number), text_xy, cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, color, thickness, cv2.LINE_AA)
    return shown


def reconstruction_plot(result, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    xyz = np.asarray(result["endpoints_xyz_mm"])
    center = np.asarray(result["circle_center_xyz_mm"])
    _, _, axes = np.linalg.svd(xyz - xyz.mean(axis=0), full_matrices=False)
    angles = np.linspace(0, 2 * np.pi, 180)
    ring = center + result["radius_mm"] * (
        np.cos(angles)[:, None] * axes[0] + np.sin(angles)[:, None] * axes[1]
    )
    fig = Figure(figsize=(6, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(projection="3d")
    ax.plot(*ring.T, label="Fitted circle")
    ax.scatter(*xyz.T, color="#bd323d", label="Triangulated red centers")
    for number, point in enumerate(xyz, 1):
        ax.text(*point, str(number))
    ax.scatter(*center, color="#242b36", marker="+", label="Fitted center")
    ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)")
    ax.set_box_aspect(np.ptp(ring, axis=0) + 10)
    ax.legend(loc="upper left")
    fig.savefig(path, dpi=145)


def run_pair(number, paths, intrinsic, camera_metadata):
    size = tuple(int(v) for v in intrinsic["image_size"])
    board = c.checkerboard_points(c.SQUARE_SIZE_MM)
    indices = np.arange(len(board))
    train = indices[(indices % 9 + indices // 9) % 3 != 0]
    test = np.setdiff1d(indices, train)
    corners, ordering, raw_images, detections = [], [], [], []
    for side, path, roi in zip(SIDES, paths, SCREEN_ROIS[number]):
        with Image.open(path) as photo:
            image = cv2.cvtColor(np.array(ImageOps.exif_transpose(photo).convert("RGB")),
                                 cv2.COLOR_RGB2BGR)
        if image.shape[1::-1] != tuple(intrinsic[f"{side}_original_size"]):
            raise ValueError(f"{side}: oriented image dimensions differ from the calibrated camera mode.")
        raw_images.append(image)
        offset = intrinsic[f"{side}_offset"]
        scale = float(intrinsic[f"{side}_scale"])
        canvas = c.fit_image(path, scale, tuple(offset), size)
        points = c.detect_corners(canvas)
        if points is None:
            raise ValueError(f"{side}: checkerboard not detected.")
        corners.append(points)
        ordering.append(corner_evidence(canvas, points))
        detections.append(f"{side}: checkerboard detected")
    (contrast_l, hand_l), (contrast_r, hand_r) = ordering
    if hand_l != hand_r or min(abs(contrast_l), abs(contrast_r)) < 20:
        raise ValueError("Checkerboard order or handedness could not be confirmed.")
    reverse = bool(contrast_l * contrast_r < 0)
    if reverse:
        corners[1] = corners[1][::-1].copy()
    mono = [(0, intrinsic[f"K{i}"], intrinsic[f"D{i}"]) for i in (1, 2)]
    fits, model = solve_pair(board, corners, mono, indices, size)
    board_reproj, board_rect = errors(board, corners, fits, model, indices)
    split_fits, split_model = solve_pair(board, corners, mono, train, size)
    held_reproj, held_rect = errors(board, corners, split_fits, split_model, test)
    if not np.isfinite([board_reproj, board_rect, held_reproj, held_rect]).all():
        raise ValueError("Nonfinite checkerboard fit.")
    if max(board_reproj, board_rect, held_reproj, held_rect) > 1:
        raise ValueError(f"Existing intrinsics compatibility check failed: held-out RMS "
                         f"reprojection {held_reproj:.2f} px, rectification {held_rect:.2f} px.")
    model.update(camera_metadata)

    def canvas_markers(cutoff):
        selected = []
        for image, roi, side in zip(raw_images, SCREEN_ROIS[number], SIDES):
            try:
                native = red_markers(image, roi, cutoff)
            except ValueError as exc:
                raise ValueError(f"{side}: {exc}") from exc
            selected.append(native * intrinsic[f"{side}_scale"] + intrinsic[f"{side}_offset"])
        return selected

    markers = canvas_markers(17)
    measurement = measure_shape("Circle", *markers, model)
    if measurement["diameter_mm"] is None:
        raise ValueError(" ".join(measurement["warnings"]))
    measurement["radius_mm"] = measurement["diameter_mm"] / 2
    measurement["physical_validation"] = physical_error(measurement["diameter_mm"], REFERENCE_MM)
    measurement["marker_vertical_rms_px"] = float(np.sqrt(np.mean(np.square(measurement["vertical_mismatch_px"]))))
    for cutoff in (27, 37):
        try:
            check = measure_shape("Circle", *canvas_markers(cutoff), model)
            measurement[f"diameter_at_red_threshold_{cutoff}_mm"] = check["diameter_mm"]
        except ValueError:
            measurement[f"diameter_at_red_threshold_{cutoff}_mm"] = None

    annotated_filenames = []
    for side, image, roi, xy in zip(SIDES, raw_images, SCREEN_ROIS[number], markers):
        native = (xy - intrinsic[f"{side}_offset"]) / intrinsic[f"{side}_scale"]
        shown = annotate(image, native)
        x0, y0, x1, y1 = roi
        name = f"pair_{number:02d}_{side}_markers.png"
        c.save_image(RESULTS / name, shown[y0:y1, x0:x1])
        annotated_filenames.append(name)
    preview = c.rectify_example(paths, size, {s: float(intrinsic[f"{s}_scale"]) for s in SIDES},
                                {s: tuple(intrinsic[f"{s}_offset"]) for s in SIDES}, model, False)
    width = size[0]
    aligned = [annotate(view, rectified_points(xy, model, i))
               for i, (view, xy) in enumerate(zip((preview[:, :width], preview[:, width:]), markers), 1)]
    rectified_name = f"pair_{number:02d}_rectified.png"
    c.save_image(RESULTS / rectified_name, np.hstack(aligned))
    plot_name = f"pair_{number:02d}_reconstruction.png"
    reconstruction_plot(measurement, RESULTS / plot_name)
    np.savez(RESULTS / f"pair_{number:02d}_pose.npz", **model, image_size=size,
             square_size_mm=c.SQUARE_SIZE_MM, measured_baseline_mm=c.REFERENCE_BASELINE_MM,
             left_marker_canvas_xy=markers[0], right_marker_canvas_xy=markers[1])

    return dict(pair=number, status="accepted", accepted_markers=8, marker_ids=list(range(1, 9)),
                baseline_mm=float(np.linalg.norm(model["T"])), board_reprojection_rms_px=board_reproj,
                board_rectification_rms_px=board_rect, held_out_board_reprojection_rms_px=held_reproj,
                held_out_board_rectification_rms_px=held_rect, right_board_order_reversed=reverse,
                board_detections=detections,
                images=[str(path.relative_to(c.ROOT)) for path in paths],
                annotated_images=annotated_filenames, rectified_image=rectified_name, plot=plot_name,
                **measurement)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    keys = ("K1", "D1", "K2", "D2", "image_size", *(f"{s}_{suffix}" for s in SIDES
             for suffix in ("scale", "offset", "original_size")))
    # Explicitly read only intrinsics and preprocessing; no old pose or projections.
    source = OUTPUT / "pair_07_experimental.npz"
    with np.load(source) as archive:
        intrinsic = {key: archive[key] for key in keys}
    camera_metadata = {key: intrinsic[key] for key in keys
                       if key.endswith(("_scale", "_offset", "_original_size"))}
    rows = []
    for number, paths in capture_pairs().items():
        try:
            row = run_pair(number, paths, intrinsic, camera_metadata)
            print(f"Pair {number:02d}: {row['diameter_mm']:.2f} mm, "
                  f"reprojection RMS {row['reprojection_rms_px']:.3f} px.")
        except (ValueError, cv2.error) as exc:
            row = dict(pair=number, status="rejected", issue=str(exc))
            print(f"Pair {number:02d}: rejected. {exc}")
        rows.append(row)
    valid = [row for row in rows if row["status"] == "accepted"]
    summary = dict(physical_diameter_mm=REFERENCE_MM,
                   intrinsics_source=str(source.relative_to(c.ROOT)), pairs=rows)
    if valid:
        sizes = [r["diameter_mm"] for r in valid]
        median = float(np.median(sizes))
        best = min(valid, key=lambda row: row["reprojection_rms_px"])
        closest = min(valid, key=lambda row: row["physical_validation"]["absolute_error_mm"])
        summary.update(median_diameter_mm=median, min_diameter_mm=min(sizes),
                       max_diameter_mm=max(sizes), sample_std_mm=float(np.std(sizes, ddof=1))
                       if len(sizes) > 1 else None, median_validation=physical_error(median, REFERENCE_MM),
                       lowest_reprojection_pair=best["pair"], closest_to_reference_pair=closest["pair"])
    (RESULTS / "circle_measurements.json").write_text(json.dumps(summary, indent=2, allow_nan=False)
                                                     + "\n", encoding="utf-8")
    fields = ("pair", "status", "issue", "accepted_markers", "baseline_mm", "mean_depth_mm",
              "radius_mm", "diameter_mm", "circle_fit_rms_mm", "reprojection_rms_px",
              "marker_vertical_rms_px", "absolute_error_mm", "percent_error",
              "held_out_board_reprojection_rms_px", "held_out_board_rectification_rms_px")
    with (RESULTS / "circle_measurements.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **row.get("physical_validation", {})})
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
