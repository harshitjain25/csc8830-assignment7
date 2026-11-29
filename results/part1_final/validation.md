# Part 1 verification

The saved 33.7 mm photo-specific calibration was reused. No camera parameters
were refit. All measurements below use pair 07.

| Example | Optical depth Z | Size | Reprojection RMS |
| --- | ---: | --- | ---: |
| Monitor active-display top edge | 103.22 cm | 52.98 cm | 0.101 px |
| White page displayed on the monitor | 103.72 cm | 40.04 × 28.38 cm | 0.192 px |
| Open monitor boundary, top and left edges | 105.27 cm | 52.98 + 29.81 = 82.79 cm visible length | 0.135 px |

The monitor top edge has a user-supplied physical length of 21 in (53.34 cm).
The absolute error is 0.36 cm. Percentage error is about 0.67% from the displayed
lengths and 0.68% from the unrounded estimate. This validates one edge length
only. Depth, rectangle size, and the other monitor edge lack physical checks.

The circle interface and fitter were exercised using six known projected
points on a 110 mm circle. This is a software test. The tape roll did not
provide four reliably identifiable matched rim samples, so there is no
real-image diameter. The open polygon total excludes the last-to-first
segment and all other unmeasured edges.

The app also rejected missing coordinates, padding clicks entered as
coordinates, weak or reversed disparity, and excessive vertical mismatch.
A narrow circle arc produced a warning and withheld the diameter.
