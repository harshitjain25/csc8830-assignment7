"""Compare archived 38.1 mm results with the refit at 33.7 mm.

Run:    ./venv/bin/python compare_checkerboard.py
Needs:  both calibrate_stereo.py runs and calibrate_per_pair.py to have been run.
Writes: results/corrected_checkerboard/scale_comparison.md.
"""

import csv
import json
import math
from statistics import median
from pathlib import Path

from calibrate_per_pair import OUTPUT
from calibrate_stereo import REFERENCE_BASELINE_MM, RESULTS, SQUARE_SIZE_MM


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_metrics(folder):
    with (folder / "per_pair_metrics.csv").open(newline="", encoding="utf-8") as file:
        return {int(row["pair"]): row for row in csv.DictReader(file)}


def pooled(rows, key):
    # All included pairs contribute the same number of points for each metric.
    return math.sqrt(sum(float(row[key]) ** 2 for row in rows.values()) / len(rows))


def compare(output: Path = OUTPUT):
    previous = RESULTS / "per_pair_calibration"
    old, new = read_metrics(previous), read_metrics(output)
    old_global = read_json(output / "global_38_1_reference" / "global_metrics.json")
    new_global = read_json(output / "global" / "global_metrics.json")
    if not (old.keys() == new.keys() == set(old_global["accepted_pairs"])
            == set(new_global["accepted_pairs"])):
        raise ValueError("Comparison requires identical accepted pair IDs.")
    old_demo = read_json(previous / "measurement_demo.json")
    new_demo = read_json(output / "measurement_demo.json")
    for field in ("pair", "left_canvas_xy", "right_canvas_xy"):
        if old_demo[field] != new_demo[field]:
            raise ValueError("Monitor comparison requires identical endpoints.")

    lines = [
        "# Checkerboard scale comparison",
        "",
        f"Same ten stereo pairs, image preprocessing and corner assignments. Both global "
        f"fits were rerun, and the {SQUARE_SIZE_MM:.1f} mm per-pair fit was recomputed. "
        f"The measured baseline reference is {REFERENCE_BASELINE_MM:.1f} mm.",
        "",
        "| Metric | 38.1 mm | 33.7 mm |",
        "| --- | ---: | ---: |",
        f"| Accepted pairs | {len(old)} | {len(new)} |",
    ]

    def add(label, left, right, digits=4):
        lines.append(f"| {label} | {left:.{digits}f} | {right:.{digits}f} |")

    for label, key in [
        ("Left monocular reprojection RMS (px)", "left_rms_px"),
        ("Right monocular reprojection RMS (px)", "right_rms_px"),
        ("Global stereo RMS (px)", "stereo_rms_px"),
        ("Global overall rectification RMS (px)", "rectification_rms_px"),
        ("Global baseline (mm)", "baseline_mm"),
    ]:
        add(label, old_global[key], new_global[key])
    add("Global baseline excess (mm)", old_global["baseline_mm"] - REFERENCE_BASELINE_MM,
        new_global["baseline_mm"] - REFERENCE_BASELINE_MM)
    baselines = [median(float(row["baseline_mm"]) for row in rows.values()) for rows in (old, new)]
    add("Per-pair median baseline (mm)", *baselines)
    add("Median baseline excess (mm)", *(value - REFERENCE_BASELINE_MM for value in baselines))
    for label, key in [
        ("Per-pair overall rectification RMS (px)", "rectification_rms_px"),
        ("Per-pair overall reprojection RMS (px)", "reprojection_rms_px"),
        ("Training vertical RMS (px)", "train_rectification_rms_px"),
        ("Training reprojection RMS (px)", "train_reprojection_rms_px"),
        ("Held-out vertical RMS (px)", "held_out_rectification_rms_px"),
        ("Held-out reprojection RMS (px)", "held_out_reprojection_rms_px"),
    ]:
        add(label, pooled(old, key), pooled(new, key))
    for label, key in [("Monitor mean optical depth Z (mm)", "mean_depth_mm"),
                       ("Monitor top edge (mm)", "edge_length_mm")]:
        add(label, old_demo["result"][key], new_demo["result"][key], 2)
    lines.extend([
        "",
        "| Pair | Old baseline (mm) | New baseline (mm) | Old per-pair vertical RMS (px) | "
        "New per-pair vertical RMS (px) | Old global vertical RMS (px) | New global vertical RMS (px) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    global_pairs = [dict(zip(data["accepted_pairs"], data["per_pair_rectification_rms_px"]))
                    for data in (old_global, new_global)]
    for pair in sorted(old):
        a, b = old[pair], new[pair]
        lines.append(f"| {pair:02d} | {float(a['baseline_mm']):.2f} | {float(b['baseline_mm']):.2f} | "
                     f"{float(a['rectification_rms_px']):.4f} | {float(b['rectification_rms_px']):.4f} | "
                     f"{global_pairs[0][pair]:.4f} | {global_pairs[1][pair]:.4f} |")
    lines.extend([
        "",
        "Changing checkerboard scale reduces the photo-specific translations and lengths by "
        "about 11.5%. The median baseline moves closer to the measurement. Monocular "
        "and per-pair image errors are essentially unchanged. The global image errors "
        "also remain essentially unchanged and both fits fail fixed-rig screening.",
        "",
        "The held-out test uses 36 corners for pose and 18 for scoring with intrinsics "
        "trained on the other nine pairs. It tests geometric alignment on the checkerboard plane. "
        "The monitor measurement uses the same two real endpoints and lacks physical ground truth. "
        "No fitted translation was constrained to the measured baseline.",
    ])
    (output / "scale_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    compare()
