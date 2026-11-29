# Numbered laptop circle measurement

All five new `circle_capture` pairs were processed. The 9 × 6 checkerboard
was detected in both cameras for every pair, with consistent corner order.
The EXIF-oriented native dimensions matched the existing Pixel and iPhone
models. Capture settings are absent from the JPEG metadata. As an empirical
compatibility check, the existing intrinsics were evaluated against a fresh
checkerboard pose fitted with 36 corners and scored on the remaining 18.
Across the five pairs, held-out board reprojection RMS was 0.162–0.288 px
and held-out vertical RMS was 0.097–0.212 px. This supports local use of
the intrinsics. It does not independently verify the lens mode or distortion
at the laptop's position.

The final pose for each pair used all 54 checkerboard corners. Object points
use the nominal checkerboard step of 33.7 mm on both axes. The two board
poses from solvePnP give a fresh relative rotation and translation
(`R = R_right R_leftᵀ`, `T = t_right − R t_left`). Neither older stereo
extrinsics nor the physical 203.2 mm lens separation were used to fit the
new poses. The estimated baselines were 222.42–233.24 mm.

The script searches manually inspected regions around the target within
the laptop screen. It finds red connected components and uses their
centroids. The visible printed numbers were checked in all ten photos
against the detected dots and their clockwise ordering starting with 1
at the top. Printed digits are used for identity only. All eight centers
were visible in every pair, including pair 04 where foreground hardware
partially covers the area to the right of the circle. No marker was filled
in. The saved numbered crops preserve the printed labels beside the fitted
centers for visual review.

Each point passed checks for forward disparity, positive depth in both
cameras, vertical rectification mismatch ≤2 px, and reprojection error
≤2 px in each view. The eight triangulated points define an SVD plane
and a least-squares circle. The reported 3D residual combines radial and
out-of-plane error. A color-threshold sensitivity check increased the
red cutoff from 17 to 27 and 37 without changing the labels. The largest
observed diameter change was 0.61 mm. This is a centroid sensitivity check,
with no adjustment to fit the physical reference.

| Pair | Matches | Mean Z (mm) | Diameter (mm) | 3D fit RMS (mm) | Reprojection RMS (px) | Absolute error (mm) | Percent error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | 8 | 1240.09 | 136.37 | 0.557 | 0.151 | 16.03 | 10.52% |
| 02 | 8 | 1294.18 | 136.20 | 1.063 | 0.252 | 16.20 | 10.63% |
| 03 | 8 | 1160.15 | 138.51 | 1.150 | 0.190 | 13.89 | 9.11% |
| 04 | 8 | 1226.94 | 137.37 | 0.650 | 0.499 | 15.03 | 9.86% |
| 05 | 8 | 1114.62 | 136.49 | 0.462 | 0.124 | 15.91 | 10.44% |

The median diameter was **136.49 mm (13.65 cm)**, range **136.20–138.51 mm**,
and sample standard deviation **0.96 mm**. Pair 05 had the lowest
reprojection and 3D circle-fit residuals. Pair 03 was closest to the supplied
physical diameter of **152.4 mm**. The median is **15.91 mm low (10.44%)**.
The five pairs demonstrate reconstruction repeatability with a systematic
difference from the physical reference. Pixel alignment and fit residuals
cannot establish metric scale. Plausible contributors include uncertainty
in the checkerboard scale, extrapolation of lens distortion from the board
to the laptop target, and how the displayed outline was physically measured.
These captures do not isolate those contributions. Neither the 152.4 mm
circle diameter nor the measured baseline was used to rescale any result.

The CSV and JSON contain pair-level metrics. JSON also includes the fitted
circle center, both cameras' per-point reprojection errors, and the eight
triangulated XYZ coordinates. The pose files, cropped annotations, rectified
comparisons and 3D plots are stored beside them. The original synthetic
110 mm circle remains a separate software verification.
