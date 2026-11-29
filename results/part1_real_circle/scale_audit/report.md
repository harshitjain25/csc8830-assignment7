# Real circle scale audit

The audit reproduced the five saved fits. The diameter is twice the radius
of a 3D circle fit to all eight red centers. The direct 7–3 center distance
is a separate near-horizontal chord. The angle at the fitted center is
178.90–179.40°. The photos do not establish whether the supplied 6 in was
measured between these two centers, at the ink outline, or from the intended
display size.

| Pair | Fit (mm) | 1–5 (mm) | 2–6 (mm) | 7–3 (mm) | 4–8 (mm) | Mean Z (mm) | Plane RMS (mm) | Radial RMS (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | 136.37 | 135.84 | 135.76 | 137.43 | 136.43 | 1240.09 | 0.387 | 0.401 |
| 02 | 136.20 | 135.99 | 133.30 | 137.70 | 137.73 | 1294.18 | 0.462 | 0.958 |
| 03 | 138.51 | 136.74 | 139.11 | 141.78 | 136.35 | 1160.15 | 0.360 | 1.093 |
| 04 | 137.37 | 137.42 | 136.35 | 137.57 | 138.11 | 1226.94 | 0.501 | 0.415 |
| 05 | 136.49 | 136.22 | 136.64 | 137.38 | 135.66 | 1114.62 | 0.297 | 0.354 |

The fitted median is **136.49 mm**, **10.44% below** 152.4 mm. The direct
7–3 median is **137.57 mm**, **9.73% below** 152.4 mm if that reference
applies to the two centers. Fitted radii span 68.10–69.26 mm. Fitted center
Z is within 0.21 mm of mean depth. The detailed JSON contains all XYZ
centers, relative rotations and translations.

## Correspondences and geometry

Visual review of all ten target crops confirmed each printed ID next to
its matched red component. The saved coordinates reproduced the red
centroids. All photos appear upright, with no EXIF orientation tags.
Pixel and iPhone native dimensions match their respective calibration
archives. A 192 px horizontal offset and unit scale put Pixel measurements
into the calibrated canvas, while iPhone coordinates remain native.

Both intrinsics and distortion vectors matched the stored ten-pair
monocular calibration exactly. Fresh HP-checkerboard solves reproduce
each saved relative pose and rectification. Baselines span 222.42–233.24 mm
and relative rotation angles span 3.04–8.34°. The measured baseline did
not enter the fit.

The rectified pipeline undistorts each camera's measurements before
triangulation. A second path triangulated normalized undistorted rays
with identity left pose and the saved right pose, then transformed
the resulting XYZ into the rectified left frame. It agreed with the saved
coordinates within 0.031 mm. Every marker had positive depth. The largest
vertical mismatch was 1.205 px.

## Scale findings

The HP board supplies the model's metric scale. The laptop target is
469–606 px to its right, comparing centroids in the rectified images.
Board alignment provides only a local check and the earlier monitor-edge
ruler check used different photos.

Two sensitivity models refit the ten original checkerboard views with
the third radial term fixed to zero, then with the tangential terms also
fixed to zero. Each model solved fresh poses from the new HP board images
and was evaluated on the same red centers. The median diameters were
137.36 and 137.48 mm. The largest change to any pair was 1.18 mm. These
model choices cannot account for the roughly 16 mm discrepancy, though
they do not exhaust possible off-board model or camera-processing errors.

An image-space scan of the dark ring between dots found median line
centers within 0.25% of the ellipse radius from dot centers. The outer
half-contrast boundary was 1.1–1.8% farther out. Ordinary stroke thickness
is too small to explain the gap. This scan does not recover the physical
size of the rendered circle.

A 1 mm change in board cell size changes the median fitted diameter by
4.05 mm with image geometry held fixed. The approximate prior HP width
and height imply 33.02–34.47 mm cells, corresponding to 133.73–139.61 mm
diameters. Matching 152.4 mm through board scale alone would require
37.63 mm cells. It would also increase the 228.82 mm median estimated
baseline to about 255.50 mm, farther from the measured 203.2 mm. A single
uniform scale correction cannot reconcile both discrepancies.

The likely issue is a systematic metric or physical-reference discrepancy.
The relative contributions of on-screen scale, physical measurement and
camera/pose bias remain unresolved. An independent ruler check between
the displayed centers of 7 and 3 at the photographed zoom would test
whether the reference and reconstructed chord describe the same length.
No implementation correction or metric rescaling was justified.

Reproduce with **./venv/bin/python audit_circle_scale.py**.

[Pair diagnostics](pair_diagnostics.csv) · [Detailed audit](audit_details.json)
· [Original measurements](../circle_measurements.csv)
