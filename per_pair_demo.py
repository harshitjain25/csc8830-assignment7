"""Streamlit demo for the ten existing, independently calibrated stereo pairs.

Part 1 page of the web app: pick a photo pair, enter matching points and get
the depth and size of an edge, rectangle, circle or polygon.

Run:    ./venv/bin/python -m streamlit run app.py   (then choose Part 1 in the sidebar)
        ./venv/bin/python -m streamlit run per_pair_demo.py   (Part 1 only)
Needs:  the saved calibration in results/corrected_checkerboard/.
"""

import csv
import json

import cv2
import numpy as np
from PIL import Image, ImageOps
import streamlit as st

import example_outputs

import calibrate_stereo as c
from calibrate_per_pair import OUTPUT, SIDES, mark_endpoints, rectified_points
from measure_stereo_shapes import SHAPES, measure_shape, physical_error


title = "Calibrated Stereo Vision | 3D Object Measurement"
st.set_page_config(page_title=title, layout="wide")
st.title(title)
st.write(
    "This application uses stereo camera calibration, image rectification, and 3D "
    "triangulation to calculate object distances and dimensions from paired images."
)

example_path = c.RESULTS / "part1_final" / "measurements.json"
examples = json.loads(example_path.read_text(encoding="utf-8")) if example_path.is_file() else {}
monitor = examples.get("Single edge", {})
verified = monitor.get("physical_validation")

st.subheader("Calibration information")
physical, validation = st.columns(2, gap="large")
with physical:
    st.markdown("**Physical calibration measurements**")
    st.write(f"Checkerboard cell size: approximately {c.SQUARE_SIZE_MM:.1f} mm")
    st.write(f"Physically measured camera lens separation: {c.REFERENCE_BASELINE_MM:.1f} mm")

if verified:
    actual_cm = round(verified["actual_mm"] / 10, 2)
    stereo_cm = round(monitor["result"]["edges_mm"][0] / 10, 2)
    display_error_cm = round(verified["absolute_error_mm"] / 10, 2)
    # Use the displayed lengths for this summary. The stored result retains full precision.
    display_error_pct = 100 * display_error_cm / actual_cm
    with validation:
        st.markdown("**Physical validation · Pair 07 monitor edge**")
        st.write(f"Measured monitor edge: {actual_cm:.2f} cm")
        st.write(f"Stereo-calculated monitor edge: {stereo_cm:.2f} cm")
        st.write(f"Absolute error: {display_error_cm:.2f} cm")
        st.write(f"Percentage error: {display_error_pct:.2f}%")

metrics_path = OUTPUT / "per_pair_metrics.csv"
if not metrics_path.is_file():
    st.error("Run calibrate_per_pair.py to generate the experimental models.")
    example_outputs.part1()
    st.stop()
with metrics_path.open(newline="", encoding="utf-8") as file:
    rows = {int(row["pair"]): row for row in csv.DictReader(file)}

pair = st.selectbox("Stereo pair", sorted(rows), index=list(sorted(rows)).index(7) if 7 in rows else 0,
                    format_func=lambda value: f"Pair {value:02d}")
paths = c.discover_pairs(lambda _: None)[pair]
row = rows[pair]
with np.load(OUTPUT / f"pair_{pair:02d}_experimental.npz") as archive:
    p = dict(archive)

with st.expander("Calibration methodology and limitations"):
    st.write(
        "Each camera’s intrinsics were estimated from the checkerboard observations. "
        "The relative pose was fitted separately for each existing photo pair. The "
        "203.2 mm lens separation serves as an independent reference. The global "
        "fixed-rig calibration failed screening."
    )
    st.write(
        "Rectification and triangulation use the selected pair’s pose. These models "
        "apply only to their corresponding photos. Physical references are available "
        "for the monitor edge and the numbered laptop circle. Depth and other dimensions are estimates."
    )
    for col, (label, value) in zip(st.columns(4), (
        ("Stereo-estimated baseline", f"{float(row['baseline_mm']):.2f} mm"),
        ("Board vertical RMS", f"{float(row['rectification_rms_px']):.3f} px"),
        ("Held-out vertical RMS", f"{float(row['held_out_rectification_rms_px']):.3f} px"),
        ("Board reprojection RMS", f"{float(row['reprojection_rms_px']):.3f} px"),
    )):
        col.metric(label, value)

    st.caption(f"Estimated minus measured baseline: "
               f"{float(row['baseline_mm']) - c.REFERENCE_BASELINE_MM:+.2f} mm.")
    if verified:
        st.caption(f"The summary percentage uses the displayed lengths. "
                   f"With unrounded values, the error is {verified['percent_error']:.2f}%.")

originals, detections, rectified, measurement = st.tabs(
    ("Original images", "Checkerboard detections", "Rectified alignment", "Measure a shape")
)
with originals:
    for col, path, label in zip(st.columns(2), paths, ("Left · Pixel", "Right · iPhone")):
        with Image.open(path) as photo:
            col.image(ImageOps.exif_transpose(photo).copy(), caption=label, width="stretch")

with detections:
    for col, side, path in zip(st.columns(2), SIDES, paths):
        image = c.fit_image(path, float(p[f"{side}_scale"]), tuple(p[f"{side}_offset"]),
                            tuple(p["image_size"]))
        pixels = p[f"{side}_checkerboard_canvas_xy"].reshape(-1, 1, 2)
        cv2.drawChessboardCorners(image, c.PATTERN, pixels, True)
        col.image(image, channels="BGR", caption=f"{side.title()} matched checkerboard corners",
                  width="stretch")

with rectified:
    st.image(str(OUTPUT / f"pair_{pair:02d}_rectified.png"),
             caption="Left and right rectified views with horizontal epipolar guides.", width="stretch")

def display_length(mm):
    return f"{mm:.2f} mm ({mm / 10:.2f} cm)"


def show_real_circle():
    folder = c.RESULTS / "part1_real_circle"
    summary_path = folder / "circle_measurements.json"
    if not summary_path.is_file():
        st.caption("Run measure_real_circle.py to generate the saved laptop circle captures.")
        return

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    captures = {row["pair"]: row for row in summary["pairs"]}
    preferred = summary.get("lowest_reprojection_pair", min(captures))
    with st.expander("Real circle · Numbered laptop target", expanded=True):
        selection = st.selectbox("Circle capture pair", sorted(captures),
                                 index=sorted(captures).index(preferred),
                                 format_func=lambda value: f"Circle pair {value:02d}")
        row = captures[selection]
        if row["status"] != "accepted":
            st.warning(row["issue"])
            return
        st.metric("Mean optical depth Z", display_length(row["mean_depth_mm"]))
        check = row["physical_validation"]
        for col, (label, value) in zip(st.columns(4), (
            ("Measured diameter", display_length(check["actual_mm"])),
            ("Stereo-estimated diameter", display_length(row["diameter_mm"])),
            ("Absolute error", display_length(check["absolute_error_mm"])),
            ("Percentage error", f"{check['percent_error']:.2f}%"),
        )):
            col.metric(label, value)
        center = ", ".join(f"{value:.2f}" for value in row["circle_center_xyz_mm"])
        st.caption(f"Fitted center (X, Y, Z) in the rectified left frame: ({center}) mm. "
                   f"Radius {display_length(row['radius_mm'])}. "
                   f"3D circle fit RMS {row['circle_fit_rms_mm']:.3f} mm. "
                   f"Reprojection RMS {row['reprojection_rms_px']:.3f} px. "
                   f"Accepted marker matches {row['accepted_markers']}/8.")
        xyz = np.asarray(row["endpoints_xyz_mm"])
        if 7 in row["marker_ids"] and 3 in row["marker_ids"]:
            i, j = (row["marker_ids"].index(marker) for marker in (7, 3))
            chord = np.linalg.norm(xyz[i] - xyz[j])
            st.caption(f"Direct marker 7–3 center distance: {display_length(chord)}. "
                       "The stereo-estimated diameter uses a 3D circle fit to all eight centers.")
        st.caption(f"Median diameter over the accepted pairs: "
                   f"{display_length(summary['median_diameter_mm'])}. "
                   "The physical diameter is used for comparison after fitting.")
        for col, original, annotated, label in zip(st.columns(2), row["images"],
                                                   row["annotated_images"], ("Pixel", "iPhone")):
            col.image(str(c.ROOT / original), caption=f"{label} original", width="stretch")
            col.image(str(folder / annotated), caption=f"{label} numbered red marker centers",
                      width="stretch")
        st.image(str(folder / row["rectified_image"]), caption="Rectified match positions",
                 width="stretch")
        st.image(str(folder / row["plot"]), caption="Triangulated markers and fitted 3D circle")

    with st.expander("Synthetic circle verification"):
        st.write("The independent geometry test recovers a known 110 mm tilted circle "
                 "from projected pixels. Six other angles check the fitted radius. "
                 "This test uses ideal synthetic data.")
        st.code("./venv/bin/python -m unittest -v test_part1_geometry", language="bash")


with measurement:
    shape = st.selectbox("Shape", SHAPES, index=3)
    if shape == "Circle":
        show_real_circle()
        st.subheader("Manual circle measurement")
    example = examples.get(shape, {})
    if example.get("pair") != pair:
        example = {}
    if example:
        st.caption(f"Loaded example · {example['description']}")
    instructions = {
        "Rectangle": "Enter upper left, upper right, lower right, then lower left.",
        "Circle": "Enter at least four distinct, identifiable points spread around the same rim.",
        "Polygon": "Enter the vertices in visible edge order. Close the path only if the final edge is visible in both images.",
        "Single edge": "Enter the two ends of the same visible edge.",
    }
    st.write(instructions[shape] + " Match point numbers across cameras. Use the unrectified "
             "canvas grid below with its origin at the upper left. The Pixel canvas includes padding.")

    if shape in ("Polygon", "Circle"):
        count = st.number_input("Number of points", min_value=4 if shape == "Circle" else 3,
                                max_value=20, value=6 if shape == "Circle" else 3, step=1,
                                key=f"count_{pair}_{shape}")
    else:
        count = 4 if shape == "Rectangle" else 2
    closed = shape == "Polygon" and st.checkbox("Include visible last-to-first edge",
                                                key=f"close_{pair}")
    width, height = map(int, p["image_size"])
    measurement_key = f"measurement_{pair}_{shape}_{count}_{closed}"
    if measurement_key not in st.session_state and example and count == len(example["left_canvas_xy"]) and not closed:
        st.session_state[measurement_key] = (
            [example[f"{side}_canvas_xy"] for side in SIDES], example["result"]
        )
    with st.form(f"points_{measurement_key}"):
        selected = []
        for column, side in zip(st.columns(2), SIDES):
            column.markdown(f"**{side.title()} canvas**")
            points = []
            # The preset is an open path. Closing it requires a fresh selection.
            defaults = [] if closed else example.get(f"{side}_canvas_xy", [])
            for index in range(count):
                default = defaults[index] if index < len(defaults) else (None, None)
                x = column.number_input(f"Point {index + 1} x", min_value=0.0, max_value=float(width - 1),
                                        value=default[0], key=f"{measurement_key}_{side}_{index}_x")
                y = column.number_input(f"Point {index + 1} y", min_value=0.0, max_value=float(height - 1),
                                        value=default[1], key=f"{measurement_key}_{side}_{index}_y")
                points.append((x, y))
            selected.append(points)
        submitted = st.form_submit_button("Triangulate matching points")
    if submitted:
        st.session_state[measurement_key] = None
        if any(value is None for points in selected for point in points for value in point):
            st.error("Enter all pixel coordinates for both images.")
        else:
            try:
                result = measure_shape(shape, *selected, p, close_polygon=closed)
                st.session_state[measurement_key] = (selected, result)
            except ValueError as error:
                st.error(str(error))

    displayed = st.session_state.get(measurement_key)
    if displayed:
        selected, result = displayed
        st.metric("Estimated mean optical depth Z", display_length(result["mean_depth_mm"]))
        if shape == "Rectangle":
            st.metric("Estimated width", display_length(result["width_mm"]))
            st.metric("Estimated height", display_length(result["height_mm"]))
        if shape == "Circle":
            if result["diameter_mm"] is not None:
                st.metric("Estimated diameter", display_length(result["diameter_mm"]))
                reference_mm = st.number_input(
                    "Physically measured outer diameter (mm, optional)", min_value=0.01,
                    value=None, key=f"physical_diameter_{measurement_key}",
                )
                if reference_mm is not None:
                    check = physical_error(result["diameter_mm"], reference_mm)
                    st.caption(f"Physical reference {display_length(reference_mm)}. "
                               f"Absolute error {display_length(check['absolute_error_mm'])} "
                               f"({check['percent_error']:.2f}%).")
                center = ", ".join(f"{value:.2f}" for value in result["circle_center_xyz_mm"])
                st.caption(f"Fitted center (X, Y, Z) in the rectified left frame: {center} mm.")
            st.caption(f"3D circle fit RMS {display_length(result['circle_fit_rms_mm'])} "
                       f"across {result['circle_arc_deg']:.1f}° of the fitted circle.")
        if shape == "Polygon":
            st.metric("Total visible edge length", display_length(result["visible_perimeter_mm"]))
        if shape == "Single edge":
            st.metric("Estimated 3D edge length", display_length(result["edges_mm"][0]))
        if shape in ("Rectangle", "Polygon"):
            edge_names = ("Top width", "Right height", "Bottom width", "Left height")
            st.table([{"Visible edge": (edge_names[n - 1] if shape == "Rectangle"
                                        else f"{n} → {n + 1 if n < count else 1}"),
                       "Estimated length": display_length(length)}
                      for n, length in enumerate(result["edges_mm"], 1)])
        for warning in result["warnings"]:
            st.warning(warning)
        st.caption(f"Reprojection RMS {result['reprojection_rms_px']:.3f} px. "
                   f"Maximum vertical mismatch {max(map(abs, result['vertical_mismatch_px'])):.3f} px. "
                   "Inspect the marks to confirm the correspondence.")
    elif not submitted or any(value is None for points in selected for point in points for value in point):
        selected = [None, None]

    # The coordinate grid is a manual picking aid. Padding is visible here.
    for col, side, path, points in zip(st.columns(2), SIDES, paths, selected):
        image = c.fit_image(path, float(p[f"{side}_scale"]), tuple(p[f"{side}_offset"]), (width, height))
        if points is not None:
            image = mark_endpoints(image, points)
        for x in range(200, width, 200):
            cv2.line(image, (x, 0), (x, height - 1), (120, 140, 120), 1)
            cv2.putText(image, str(x), (x + 4, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        for y in range(200, height, 200):
            cv2.line(image, (0, y), (width - 1, y), (120, 140, 120), 1)
            cv2.putText(image, str(y), (8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        col.image(image, channels="BGR", caption=f"{side.title()} measurement canvas", width="stretch")

    if displayed:
        with st.expander("Matched points in rectified images"):
            preview = cv2.imread(str(OUTPUT / f"pair_{pair:02d}_rectified.png"))
            if preview is not None:
                for camera, (col, view, points) in enumerate(
                    zip(st.columns(2), (preview[:, :width], preview[:, width:]), selected), 1
                ):
                    marked = mark_endpoints(view, rectified_points(points, p, camera))
                    col.image(marked, channels="BGR", caption=f"{SIDES[camera - 1].title()} rectified",
                              width="stretch")

# Saved example outputs stay visible below the live demo.
example_outputs.part1()
