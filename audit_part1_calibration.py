"""Audit reusable stereo geometry with genuinely held-out photo pairs.

Run:    ./venv/bin/python audit_part1_calibration.py
Needs:  the photo pairs in calibration/left and calibration/right.
Writes: held-out calibration metrics to results/part1_submission/.
"""

import csv
import json

import cv2
import numpy as np

import calibrate_stereo as c
from analyze_stereo_subset import intrinsics, median_seed
from calibrate_per_pair import OUTPUT, rectified_points
from diagnose_stereo import board_pose, relative_pose, rms

SUBMISSION = c.RESULTS / "part1_submission"


def audit():
    pairs = c.discover_pairs(print)
    archives = [OUTPUT / f"pair_{i:02d}_experimental.npz" for i in pairs]
    data = {}
    for number, path in zip(pairs, archives):
        with np.load(path) as p:
            data[number] = dict(p)
    example = next(iter(data.values()))
    size = tuple(int(x) for x in example["image_size"])
    board = c.checkerboard_points(c.SQUARE_SIZE_MM)
    np.testing.assert_allclose(example["checkerboard_object_points_mm"], board)
    pixels = {i: [p[f"{s}_checkerboard_canvas_xy"].reshape(-1, 1, 2)
                  for s in ("left", "right")] for i, p in data.items()}
    rows = []
    for held_out, (left, right) in pixels.items():
        training = {i: v for i, v in pixels.items() if i != held_out}
        mono = intrinsics(board, list(training.values()), size)
        poses = {i: relative_pose(*(board_pose(board, points, K, D)
                                   for points, (_, K, D) in zip(v, mono)))
                 for i, v in training.items()}
        R, T = median_seed(poses, tuple(poses))
        (_, K1, D1), (_, K2, D2) = mono
        L, t, _ = board_pose(board, left, K1, D1)
        predicted, _ = cv2.projectPoints(board, cv2.Rodrigues(R @ L)[0],
                                         R @ t + T, K2, D2)
        right_rms = rms(np.linalg.norm(predicted.reshape(-1, 2) - right.reshape(-1, 2), axis=1))
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
            K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1)
        model = dict(K1=K1, D1=D1, K2=K2, D2=D2, R1=R1, R2=R2, P1=P1, P2=P2)
        a, b = rectified_points(left, model, 1), rectified_points(right, model, 2)
        axis = 1 if abs(P2[0, 3]) >= abs(P2[1, 3]) else 0
        rectification = rms(a[:, axis] - b[:, axis])
        rows.append(dict(held_out_pair=f"{held_out:02d}", baseline_mm=float(np.linalg.norm(T)),
                         right_prediction_rms_px=right_rms, rectification_rms_px=rectification,
                         left_fx_px=K1[0, 0], right_fx_px=K2[0, 0],
                         left_k3=D1.ravel()[4], right_k3=D2.ravel()[4]))
    SUBMISSION.mkdir(parents=True, exist_ok=True)
    details = {
        "square_size_mm": c.SQUARE_SIZE_MM,
        "measured_lens_separation_mm": c.REFERENCE_BASELINE_MM,
        "shared_intrinsics_and_canvas": {key: example[key].tolist() for key in
                                         ("K1", "D1", "K2", "D2", "image_size",
                                          "left_offset", "right_offset")},
        "photo_specific_transforms": {f"{i:02d}": {key: model[key].tolist() for key in
                                                ("R", "T", "R1", "R2", "P1", "P2")}
                                     for i, model in data.items()},
    }
    (SUBMISSION / "calibration_details.json").write_text(
        json.dumps(details, indent=2) + "\n", encoding="utf-8")
    with (SUBMISSION / "fixed_rig_held_out.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for key in rows[0].keys() - {"held_out_pair"}:
        values = [row[key] for row in rows]
        print(f"{key}: range {min(values):.4f}–{max(values):.4f}, pooled RMS {rms(values):.4f}")


if __name__ == "__main__":
    audit()
