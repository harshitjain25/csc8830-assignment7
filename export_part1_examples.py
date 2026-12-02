"""Export the inspected real-image measurements without refitting calibration.

Part 1. Saves the edge, rectangle and polygon examples with their marked images.

Run:    ./venv/bin/python export_part1_examples.py
        ./venv/bin/python export_part1_examples.py --submission
Needs:  the per-pair calibration from calibrate_per_pair.py.
Writes: results/part1_final/, or results/part1_submission/ with --submission.
"""

import argparse
import json

import cv2

import numpy as np

import calibrate_stereo as c
from calibrate_per_pair import OUTPUT, SIDES, mark_endpoints, rectified_points
from measure_stereo_shapes import measure_shape, physical_error


PART1 = c.RESULTS / "part1_final"


def export(destination=PART1):
    destination.mkdir(parents=True, exist_ok=True)
    points_file = c.RESULTS / "part1_final" / "example_points.json"
    examples = json.loads(points_file.read_text(encoding="utf-8"))
    pairs = c.discover_pairs(print)
    for shape, example in examples.items():
        number = example["pair"]
        if "correspondence_file" in example:
            saved = json.loads((points_file.parent / example["correspondence_file"]).read_text(encoding="utf-8"))
            if saved["pair"] != number:
                raise ValueError("Saved example pair does not match.")
            for side in SIDES:
                example[f"{side}_canvas_xy"] = saved[f"{side}_canvas_xy"]
        selected = [example[f"{side}_canvas_xy"] for side in SIDES]
        with np.load(OUTPUT / f"pair_{number:02d}_experimental.npz") as archive:
            p = dict(archive)
        result = example["result"] = measure_shape(shape, *selected, p)
        if "physical_length_inches" in example:
            actual = example["physical_length_inches"] * 25.4
            example["physical_validation"] = physical_error(result["edges_mm"][0], actual)
        images = [mark_endpoints(c.fit_image(path, float(p[f"{side}_scale"]),
                                             tuple(p[f"{side}_offset"]), tuple(p["image_size"])), xy)
                  for side, path, xy in zip(SIDES, pairs[number], selected)]
        name = shape.lower().replace(" ", "_") + "_example.png"
        c.save_image(destination / name, np.hstack(images))
        preview = cv2.imread(str(OUTPUT / f"pair_{number:02d}_rectified.png"))
        if preview is None:
            raise OSError("Cannot load rectified preview.")
        width = int(p["image_size"][0])
        views = preview[:, :width], preview[:, width:]
        rectified = [mark_endpoints(view, rectified_points(points, p, j))
                     for j, (view, points) in enumerate(zip(views, selected), 1)]
        c.save_image(destination / name.replace("_example", "_rectified"), np.hstack(rectified))
        print(f"{shape}: {result}")
    (destination / "measurements.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", action="store_true", help="Write to part1_submission")
    args = parser.parse_args()
    export(c.RESULTS / "part1_submission" if args.submission else PART1)
