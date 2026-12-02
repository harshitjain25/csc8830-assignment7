# CSC 8830 Assignment 7 — Stereo camera calibration

**Live web app (Assignment 7):** https://csc8830-assignment7-iajrbzwphjrpcawixapwam.streamlit.app/

**Course portfolio (all assignments):** https://csc8830-computer-vision-portfolio-7arvgdczrahopgpltw2eom.streamlit.app/

**Report:** [CSC8830_Assignment7_Report.pdf](CSC8830_Assignment7_Report.pdf)

The left camera is a Google Pixel and the right camera is an iPhone. Keep both
phones fixed on the same rigid platform. Capture the same stationary checkerboard
pose with both phones for each pair, using consistent camera settings. Vary the
checkerboard's position, tilt, and distance across pairs so the corners cover
different parts of both frames.

## Run the corrected photo-specific demo

Use the existing ten Pixel/iPhone pairs and run these commands from the project root:

```sh
./venv/bin/python calibrate_stereo.py
./venv/bin/python calibrate_stereo.py --square-size 38.1 --output-dir results/corrected_checkerboard/global_38_1_reference
./venv/bin/python calibrate_per_pair.py
./venv/bin/python compare_checkerboard.py
./venv/bin/python -m streamlit run per_pair_demo.py
```

Both global commands exit with status 1 on these images because their fits fail
screening. They still write metrics and diagnostic images. Run the commands
individually so the per-pair calibration and comparison execute after those
rejections. If the corrected artifacts are already present, launch only Streamlit.

The scripts require OpenCV, NumPy, and Pillow. The demo also uses Streamlit.
These dependencies are listed in `requirements.txt`.

The script discovers all numbered JPEG or PNG pairs in `calibration/left/` and
`calibration/right/`, matches them by numeric ID, and reports unmatched files.
The current dataset contains pairs 01–10. It applies EXIF
orientation, checks that each camera's oriented dimensions are consistent, scales
each camera's images uniformly to the smaller input height, and centers them on a
shared canvas with horizontal padding as needed. The supplied images already
share a height, so the Pixel frames receive 192 pixels of padding on each side
and both cameras retain their input scale.

The checkerboard has 9 × 6 internal corners and uses 33.7 mm spacing on both
axes. This is an estimate from the manually measured board dimensions. The script
requires detections in both frames of an accepted pair. It fits each camera's
intrinsics independently, then estimates the relative pose with those intrinsics
fixed. The measured lens-to-lens baseline of 203.2 mm is a reference, and a
difference greater than 20 mm triggers a warning. The stereo solve estimates its
translation from the images and checkerboard scale.

## Outputs

| Path | Contents |
| --- | --- |
| `results/corrected_checkerboard/global/` | Corrected global fit metrics, corner overlays, and rectified preview |
| `results/corrected_checkerboard/global_38_1_reference/` | Rerun of the historical global fit at 38.1 mm |
| `results/corrected_checkerboard/pair_*_experimental.npz` | Photo-specific intrinsics, distortion, stereo pose, rectification matrices, and triangulated checkerboard |
| `results/corrected_checkerboard/per_pair_metrics.csv` | Baselines, reprojection and alignment errors, and held-out scores |
| `results/corrected_checkerboard/measurement_demo.json` | Pair 07 monitor correspondences, depth, length, and pixel residuals |
| `results/corrected_checkerboard/scale_comparison.md` | Old vs. new calibration and measurement metrics |
| `results/corrected_checkerboard/diagnostic_report.txt` | Evaluation methods and their limitations |

Pair 07 opens with the monitor example. Use the measurement tab to inspect the
marked endpoints or enter your own corresponding pixels. The input coordinates
are in the unrectified common canvas, including the Pixel's 192 px horizontal
offset. The app reports depth and edge length only after checking positive depth,
vertical alignment, and reprojection. Verify that the marks show the same real
features in both images.

All 10 pairs passed corner detection. With 33.7 mm squares, the per-pair median
baseline is 222.38 mm, 19.18 mm above the measured 203.2 mm. The pooled per-pair
vertical RMS is 0.1278 px and the held-out vertical RMS is 0.1826 px. Global
stereo RMS remains 21.9140 px, with a 755.95 mm baseline and 27.7112 px
rectification RMS. The monitor example estimates a mean Z of 103.22 cm and
a 52.98 cm visible edge. The top edge was physically measured at 21 in (53.34 cm). Depth has no
independently measured ground truth. The per-pair calibration demonstrates alignment and triangulation for
the existing image pairs. Future captures and room videos require their own
validation.

Camera 1 is the Pixel and camera 2 is the iPhone. The intrinsics and projection
matrices use the common image canvas. Apply EXIF orientation and the saved
per-camera scale and offset before using these parameters on frames from the
same camera settings and dimensions. The left-to-right translation `T` and
estimated baseline are in millimeters.

Use the corner overlays, individual and stereo RMS errors, rectified alignment,
and baseline comparison together to judge the fit. The global script writes any accepted parameter archive only in its chosen
output directory and exits with a nonzero status if stereo RMS exceeds
2 px, any accepted pair has rectification RMS above 2 px, or the baseline differs
from the reference by more than 20 mm. These are screening limits for the
calibration set. Validate the fit on independent images before using it for
measurements.

The earlier seven-pair baseline rerun is documented in
`results/baseline_203_2_rerun/`. It was run in an isolated project copy because
the calibration command writes to the archive in its own project directory.
The rerun showed poor stereo alignment, so its archive was discarded. The
existing archive is retained for comparison and should not be used for measurements.

## Part 1 shape measurements

From the project root, the existing corrected calibration is sufficient:

```sh
./venv/bin/python export_part1_examples.py
./venv/bin/python -m streamlit run per_pair_demo.py
```

Choose an existing pair and open **Measure a shape**. Match the same physical
point numbers in the left and right coordinate grids. The grids use unrectified
canvas pixels with an upper-left origin. The left canvas includes 192 pixels of
padding. Pair 07 loads the available real-image examples. Enter rectangle
corners in upper-left, upper-right, lower-right, lower-left order. For a polygon,
enter consecutive visible vertices and include the last-to-first edge only when
that edge is visible in both images. Circle mode needs at least four distinct,
identifiable points on the same rim, spread across the rim rather than clustered.

The app undistorts and rectifies the selected pixels, then triangulates each
pair using the two rectified projection matrices. It reports mean optical depth
first, with `mean Z = sum(Z_i) / N` in the rectified left camera frame. An edge
is `||X_j - X_i||₂`. Rectangle width and height average the respective
opposite edges. Polygon length sums the selected consecutive visible edges.
Circle fitting uses an SVD plane and a least-squares circle projected onto
that plane. Diameter is `2r`. Fit RMS combines out-of-plane and radial
residuals. Diameter is withheld when fitted arc coverage is below 120° or fit
RMS exceeds 5% of the radius.

The correspondence checks require points inside both image contents, at least
1 px of forward disparity, positive depth in both cameras, at most 2 px of
vertical mismatch, and at most 2 px reprojection error at each point in each
camera. These checks screen the input. Visually confirm the marks because
unrelated points can still satisfy epipolar constraints.

**One physical validation.** Pair 07’s active-display top edge measured 21 in
(53.34 cm). Stereo estimated 52.98 cm, an absolute error of 0.36 cm (about 0.67%
using displayed lengths, or 0.68% using unrounded values). Estimated mean
optical depth was 103.22 cm and reprojection RMS was 0.101 px. This validates
one edge length only.

| Mode | Real-image example | Estimated results |
| --- | --- | --- |
| Single edge | Monitor active-display top edge | Z 103.22 cm, edge 52.98 cm |
| Rectangle | White page displayed on the monitor | Z 103.72 cm, width 40.04 cm, height 28.38 cm |
| Polygon | Open monitor boundary along top and left edges | Z 105.27 cm, edges 52.98 and 29.81 cm, visible total 82.79 cm |
| Circle | Projected-point software test only | Recovered the test diameter of 110 mm. No tape-roll estimate is reported because identifiable shared rim samples were unavailable. |

The page and open-boundary examples are estimates. The per-pair models apply
only to their selected photos. The global calibration failed fixed-rig screening.

[Saved measurements and residuals](results/part1_final/measurements.json) ·
[Marked rectangle](results/part1_final/rectangle_example.png) ·
[Marked open polygon](results/part1_final/polygon_example.png)

![Streamlit rectified alignment screenshot](results/part1_final/app_rectified.png)

![Streamlit verified monitor measurement screenshot](results/part1_final/app_verified_edge.png)

## Part 1 submission package

The objective is to estimate depth and visible dimensions from selected
corresponding pixels in the existing Pixel/iPhone stereo photographs. See the
[submission methodology](results/part1_submission/methodology.md) for the
camera frames, distortion model, pose and triangulation equations, and the
[validation summary](results/part1_submission/validation.md) for physical,
real-image and synthetic checks.

An independent leave-one-pair-out fixed-rig test estimated a robust pose on
nine pairs and predicted the omitted pair from its left board observations.
It produced 130.68 px pooled right-image reprojection RMS and 37.24 px
pooled rectification RMS. Retain the photo-specific calibration for this demo.
Other views of the monitor clip at least one endpoint of the verified edge,
and the tape roll lacks identifiable shared rim points. The physical reference
therefore verifies one edge only.

```sh
./venv/bin/python audit_part1_calibration.py
./venv/bin/python export_part1_examples.py --submission
./venv/bin/python -m unittest -v test_part1_geometry
./venv/bin/python -m streamlit run per_pair_demo.py
```

For two lengths in the same units, absolute error is `|estimate − reference|`
and percentage error is `100 × absolute error / reference`. Enter an independent
outer diameter in Circle mode if available. The measurement panel also shows
numbered correspondence markers in the original and rectified views.

Academic references are Zhang’s planar calibration paper and the OpenCV
calibration and reconstruction reference. [Zhang](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr98-71.pdf) · [OpenCV calib3d](https://legacy-docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

## Real circle measurement from the five laptop-target pairs

The `circle_capture/` dataset adds a numbered red-dot circle on the laptop
and a separate checkerboard on the HP monitor. The physical circle reference
is **152.4 mm (6 in)**. The pipeline checks camera dimensions and held-out
checkerboard errors before reusing the existing intrinsics. It estimates a
new stereo pose for each pair and uses only red-dot centers inside inspected
laptop screen regions. Marker IDs follow the visible printed labels.
Each accepted point must pass disparity, positive-depth, rectification and
reprojection checks before 3D plane and circle fitting.

From the project root:

```sh
./venv/bin/python measure_real_circle.py
./venv/bin/python -m streamlit run per_pair_demo.py
```

In **Measure a shape**, choose **Circle** and select a **Circle capture pair**
inside **Real circle · Numbered laptop target**. The original pair selector
still controls the existing manual measurement workflow. The earlier synthetic
circle verification appears separately.

| Result | Value |
| --- | ---: |
| Accepted pairs | 5 / 5 |
| Accepted marker correspondences | 8 per pair |
| Median diameter | 136.49 mm (13.65 cm) |
| Diameter range | 136.20–138.51 mm |
| Sample standard deviation | 0.96 mm |
| Median absolute error vs. 152.4 mm | 15.91 mm (10.44%) |
| Lowest reprojection RMS | Pair 05, 0.124 px |
| Closest to the physical diameter | Pair 03, 138.51 mm (9.11% error) |

The earlier tape-roll result applies to the original photos, which lacked
identifiable rim points. The numbered target provides real correspondences
and repeatable estimates, with a consistent underestimate relative to the
physical diameter. No baseline or diameter constraint was applied.

[Circle results and methodology](results/part1_real_circle/methodology.md) ·
[Per-pair CSV](results/part1_real_circle/circle_measurements.csv) ·
[Pair 05 3D reconstruction](results/part1_real_circle/pair_05_reconstruction.png)

### Circle scale audit

The fitted diameter uses all eight red centers. The direct distance between
markers 7 and 3 has a median of **137.57 mm**, compared with the **136.49 mm**
fitted median. The audit reproduced the marker coordinates, poses and
triangulation. Alternate distortion fits and the visible line thickness did
not account for the gap to 152.4 mm. Adjusting the approximate checkerboard
scale enough to erase that gap would worsen agreement with the measured
baseline. The physical reference and off-board scale remain unresolved,
so the original measurements are retained.

[Circle scale audit](results/part1_real_circle/scale_audit/report.md) ·
[Opposite-point distances and fit residuals](results/part1_real_circle/scale_audit/pair_diagnostics.csv)

## Part 3 · Room measurement from video

Launch the web app from the project root. It opens on Part 3 and lists
Part 1 in the sidebar:

```sh
./venv/bin/python -m streamlit run app.py
```

Install the project dependencies with `./venv/bin/python -m pip install -r requirements.txt`
if the environment is missing them. MP4 and MOV are accepted when OpenCV can
decode the codec. H.264 in MP4 or MOV is a practical capture choice.

Part 3 uses one phone and needs no stereo calibration. The two-phone rig
from Part 1 is not involved.

### Recommended workflow · Reference in view

This mode needs no feature tracking, so it works on plain floors and across
frames that are far apart.

1. **Mark a large floor reference.** Tape a rectangle on the floor near the
   middle of the room and measure both sides. Make it as large as practical,
   ideally 1 m × 1 m. Put a distinct mark on one corner and call it R1.
   A letter sheet is too small: in a simulated 3 × 4 m room with 1 px click
   noise it gave about 10% median error, while a 1 m square gave under 1%.
2. **Mark a vertical edge.** On one floor-to-ceiling edge, such as a room
   corner, put tape marks at two measured heights, for example 100 cm and 200 cm.
3. **Record one video** in good light with the main lens and no zoom. Stand in
   one corner, hold the phone high, and pan slowly across the room so the
   reference and the far corners are in frame together. Repeat from the
   opposite corner so every floor corner appears with the reference at least
   once. Finish with a steady view of the whole marked edge.
4. **Floor plan → Reference in view.** Enter the reference sides. On a frame
   that shows the reference, click R1 → R4 in the same physical order every
   time, then choose **Room corner 1–4** and click the corners visible in that
   frame. Number the room corners around the perimeter, starting along a long
   wall. Repeat on other frames until all four are covered.
5. **Wall height → Marked vertical edge.** Enter the two mark heights and click
   the floor point, lower mark, upper mark and ceiling point on the edge.
6. Select **Save measurement results**.

Each frame gets its own image-to-floor homography from the reference, so
every clicked corner lands in the same centimeter frame. A corner clicked in
two frames is averaged and the app reports the disagreement, which checks the
result independently because the frames are calibrated separately. The combined
footprint is drawn back into each measured frame and should follow the wall
bases. The height uses the cross-ratio of four collinear points: three known
heights (0 and the two marks) fix the 1D projective map along the edge, and the
ceiling click is read from it.

### Measured result · balcony floor

The balcony floor was measured from `IMG_6137.MOV` with **Floor plan →
Reference in view**. The floor reference was a US Letter sheet, 21.59 cm from
R1 to R2 and 27.94 cm from R2 to R3. Room corners 1, 2 and 3 were each clicked
in one frame (161, 268 and 437). Corner 4 was clicked in two frames (542 and
554) and averaged.

| Dimension | App estimate | Tape measure | Absolute error | Percent error |
| --- | ---: | ---: | ---: | ---: |
| Short side | 166.8 cm | 165.1 cm | 1.7 cm | 1.03% |
| Long side | 326.3 cm | 327.7 cm | 1.4 cm | 0.43% |
| Floor area | 5.440 m² | 5.410 m² (165.1 × 327.7 cm) | 0.030 m² | 0.55% |

The four edges measured 167.8, 325.5, 165.7 and 327.0 cm, and each reported
side is the mean of its two opposite edges. The corner angles were 90.6°,
89.0°, 91.5° and 88.9°, so the footprint passed the rectangle check. The area
is the shoelace area of the four corners. The tape area is the product of the
two tape-measured sides.

**Accuracy and repeatability are separate checks.** The tape comparison
measures how accurate the final dimensions are. The cross-frame check measures
how well independent clicks of the same corner agree. The two estimates of
room corner 4, from frames 542 and 554, landed 33.3 cm apart on the floor
plane. The app reports this as 16.7 cm, which is the distance from each
estimate to their average. Each frame is calibrated from its own four clicks
on the letter sheet, so this disagreement shows how far a small reference can
move a corner several meters away. It does not measure the error of the final
dimensions, which use the averaged corner.

An earlier save of the same video used only the frame 542 click for corner 4
and gave 170.8 cm × 333.8 cm, 3.4% and 1.9% from the tape values. Adding the
second view of corner 4 brought both sides within about 1%. Corners 1, 2 and 3
have a single click each and no cross-frame check, so a larger floor reference
or a second view of each corner would make the result more repeatable.

Balcony height and volume are not measured. The height result below comes
from a different space.


[Saved measurement](results/part3_final/20261202T034006Z_1f730a5e/measurements.json) ·
[Annotated frame](results/part3_final/20261202T034006Z_1f730a5e/floor_annotated.png) ·
[Earlier single-view save](results/part3_final/20261202T033602Z_e6d3a796/measurements.json)

![Balcony footprint drawn back into a measured frame](results/part3_final/20261202T034006Z_1f730a5e/floor_annotated.png)

### Measured result · indoor room height

The height of an indoor room was measured from frame 0 of `IMG_6140.MOV` with
**Wall height → Marked vertical edge**. Two marks at 100 cm and 200 cm above
the floor were placed on the edge of a door frame. The four clicks were the
floor point, the two marks and the ceiling point.

| Quantity | Value |
| --- | ---: |
| App estimate | 278.4 cm (2.784 m) |
| Tape measure | 274.3 cm (9 ft) |
| Absolute error | 4.1 cm |
| Percent error | 1.5% |
| Largest click offset from one straight line | 4.8 px |

Repeating
the calculation with 3 px of random noise on each click moved the height by
about ±4 cm (95% range 274.5–282.6 cm). The door frame ends just above the upper mark, so the
ceiling point was clicked on the wall above it, where the wall-to-ceiling line
is faint in this frame. That click is the least certain of the four.

This room is not the balcony measured above. The two results are reported
separately and no volume is computed from them.

[Saved measurement](results/part3_final/20261202T044012Z_1a31f93e/measurements.json) ·
[Annotated frame](results/part3_final/20261202T044012Z_1a31f93e/wall_annotated.png)

The sections below describe the earlier single-frame, tracking and numeric
modes, which remain available.

### Record and measure the references

1. Choose a rectangular room with visible floor-to-wall boundaries and a
   straight floor-to-ceiling edge. Record one room per video. Move slowly,
   use one lens without zooming or switching lenses, and keep the phone
   steady in good light.
2. Mark a rectangle on the **floor** with four pieces of tape. Measure its
   two perpendicular sides in centimeters. Place the marks far enough apart
   to span a useful portion of the scene. Include the marks and all four
   floor-boundary corners in a frame. Select the actual floor intersections
   rather than the top of a baseboard.
3. Mark a separate rectangle flat against one **wall**. Measure its
   horizontal side and its vertical side with a tape measure. Verify the
   wall reference is level and plumb. Keep the marks and a floor-to-ceiling
   edge on that same wall visible. The wall can use a different frame from
   the floor. Avoid using a door or furniture edge on a different plane.
4. For a tracking demonstration, pan slowly through nearby frames and keep
   textured features visible. Select only the target plane in the tracking
   region. Avoid people, moving shadows, and shiny areas. A steady reference
   frame alone is sufficient for a measurement.

### Measure a floor from one frame

1. Upload the video or choose it under **Project video**, then open **Floor
   plan → Single frame**. Scrub to a frame showing the paper and all four
   true floor corners. If a corner is hidden, use another view.
2. Leave **Paper width** and **Paper height** at **21.59 cm** and **27.94 cm**
   for the US Letter reference. Click the actual paper corners in order
   upper-left, upper-right, lower-right, lower-left. Check the yellow outline
   and select **Confirm paper corners**.
3. Select **Floor boundary** and click the four true floor-level corners in
   perimeter order, starting with the length edge. **Undo** removes the last
   click and **Reset** clears the active group.
4. Click **Calculate floor dimensions**, then **Save measurement results**.
   Calculation is enabled only when both point sets pass geometry checks
   in the same frame. Single-frame measurement needs no feature tracking.

### Advanced multi-frame tracking

If the paper and floor boundary never share one frame, select **Advanced
multi-frame tracking**. Confirm paper corners on the reference frame, then
confirm a convex **Tracking region** around broad, textured bare floorboards.
Keep chairs, railings, walls, and dark shadow edges outside the region.
The tracker masks out the paper and uses reduced-resolution feature detection
with native-pixel refinement and geometric validation.

Confirm additional floorboard regions on overlapping frames as needed.
Select **Register this frame** before clicking a distant boundary corner,
and accept only **Registered** frames. Direct keyframe links use mutual
matches, RANSAC, and an independent forward/backward check. If adjacent
and direct registration both fail, select a nearer view or start a separate
measurement from a visible measured reference.

The audit of `IMG_5941.MOV` tested a clean floorboard mask across the 35 → 36
link and found that clean, wider support improved agreement. Frame 36
registered, while the tested chain became uncertain at 37 → 38.
[4K tracking audit, masks and match images](results/part3_final/4k_tracking_audit/report.md).

### Advanced numeric entry and wall height

Choose **Advanced numeric entry** for the prior floor workflow, or open
**Wall height** for the independent vertical plane. The reference-frame grid
and the original-size download provide pixel coordinates. Enter one
reference pixel `x, y` per line and its physical plane coordinates in cm
on the same line in the matching field. A rectangle uses `0, 0`, `a, 0`,
`a, b`, and `0, b` with measured lengths. The wall's second axis points up.
Enter four floor boundary corners or the two endpoints of the same
floor-to-ceiling wall edge. The optional numeric tracking region should
cover only the selected plane.

### Method and validation

Each plane has its own image-to-centimeter homography. The click interface
converts the displayed image position to native video pixels before measurement. OpenCV RANSAC fits
measured reference coordinates to pixels using a 3 px cutoff, then the
inverse maps boundary pixels to centimeters. With only four correspondences
there is no redundant point to identify a bad reference. The floor reports
opposite-edge average lengths and shoelace area. The wall reports a vertical
coordinate difference. Volume is floor area times height and is withheld
when either plane is missing or the footprint fails the rectangle checks.

For later frames, the app detects Shi–Tomasi features in each plane's
region, tracks them with forward and backward Lucas–Kanade flow, and fits an
interframe homography with RANSAC. It rejects weakly supported transforms
and identifies the failing transition. A confirmed floor-only keyframe can
add a directly matched link when the views overlap. The current visible floor
patch, the normalized transform, and the selected measurement points are
checked separately. Tracking carries the annotations forward. The dimensions are estimated from the reference frame and a
tracked overlay does not independently validate them. Wide-angle distortion,
incorrect coplanarity, and measurements extrapolated far past the references
can reduce accuracy. Check a room of known dimensions before relying on the
estimates.

Run automated tests with `./venv/bin/python -m unittest discover -v`.
`test_room_views.py` covers the reference-in-view and marked-edge calculations.
[Part 3 verification](results/part3_final/verification.md) documents the
earlier synthetic tests. The real balcony floor result is reported above. Part 1 keeps its own
application and calibration.
