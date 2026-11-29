# Part 1 measurement validation

| Pair 07 example | Mean optical depth Z | Stereo estimate | Reprojection RMS |
| --- | ---: | --- | ---: |
| Active-display top edge | 103.22 cm | 52.98 cm | 0.101 px |
| White page on the display | 103.72 cm | Top 40.04 cm, bottom 40.04 cm, left 28.33 cm, right 28.43 cm. Mean 40.04 × 28.38 cm. | 0.192 px |
| Open top/left display boundary | 105.27 cm | Top 52.98 cm, left 29.81 cm, visible total 82.79 cm | 0.135 px |

Selected points and triangulated XYZ coordinates are recorded in
[measurements.json](measurements.json). The numbered marks can be checked
on both the original and rectified image exports.

## Physical reference

The actual top active-display edge measured 21 in (53.34 cm). The estimate
was 52.98 cm. Absolute error is 0.36 cm. Percentage error is 0.67% using
displayed lengths or 0.68% using the unrounded estimate. The ruler check
validates one edge. The page dimensions, left display edge and optical depths
have no independent physical references.

I reviewed all ten pairs for the same active-display edge. In pairs 01–06,
08 and 10, the Pixel view clips the active-display upper-right endpoint.
Pair 09 shows the whole edge in the Pixel view, while the iPhone view clips
the upper-left endpoint. I excluded those pairs from the ruler comparison
because both independently visible endpoints are required. No extrapolated
or substituted endpoints were used.

## Circle

The tape roll is visible in several pairs. Some views cut off part of the
rim. Even the clearer pairs show a smooth rim with no reliable point
identities around the two views. The apparent rim extrema shift with
viewpoint. Matching them would pair different physical points. A real
demonstration would require distinct shared marks or texture samples on the
same rim, spread over the arc, and a physical outer diameter for validation.
No real-image diameter was saved.

The synthetic test used independently projected pixels from a tilted circle
of known 110 mm diameter and center with unequal camera intrinsics, radial
distortion and a nonzero relative rotation. Six angles were used for fitting.
The other six were scored against the fitted center and radius. Diameter,
center and the unseen radial residuals agreed with ground truth to within
0.000001 mm on this noiseless case. This verifies the implementation under
the model assumptions. The app accepts an optional physical diameter for
a user-confirmed real correspondence set.

Other analytic tests verified the relative-pose formula, tilted rectangle
opposite edges and mean depth, single edge, open and closed paths, ruler
error calculations and rejection of negative depth.
