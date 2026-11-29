# 4K balcony registration audit

OpenCV decoded the project file **videos/IMG_5941.MOV** as 2160 × 3840.
The container reports 871 indexed frames, with zero-based indexing.
The reported failure was reproduced on frames 35 → 36 with two visually
inspected masks. The original Streamlit session's tracking polygon was
unavailable, so the values below describe the audit masks.

| Region and pipeline | Forward/backward matches | RANSAC inliers | Result |
| --- | ---: | ---: | --- |
| Narrow left strip, native resolution | 178 | 114 (64.0%) | Rejected |
| Same strip, 720-wide working view | 235 | 185 (78.7%) | Accepted |
| Broad clean floorboards, native resolution | 192 | 159 (82.8%) | Accepted |
| Same broad floor region, 720-wide working view | 230 | 214 (93.0%) | Accepted |
| Top shadow region, native resolution | 156 | 91 (58.3%) | Rejected |
| Top shadow region, 720-wide working view | 232 | 126 (54.3%) | Rejected |

The exact rejection in the reproduced case is the **65% RANSAC inlier
ratio**. There were enough features, but too many tracks in the narrow or
shadowed regions disagreed with one homography. The floorboards remain
visible and overlap strongly from 35 to 36. The contact sheet shows a
large shadow and shoes at the bottom of the image, with an intrusive leg
becoming visible later. The clean-mask comparison shows that successful
registration is possible on the same frames without using those objects.
It does not establish that chair motion or blur caused the original
session rejection. The native-coordinate check and successful native
broad-mask fit give no evidence of a click-scaling or homography bug.

Tracking now uses a 720 × 1280 working image for this portrait clip,
maps the search results back with the correct pixel-center transform,
and refines them at native resolution. The 1.5 px forward/backward check,
3 px RANSAC threshold, and 65% inlier cutoff still operate in native pixels.
Keyframe SIFT matches likewise receive native-pixel refinement before
independent forward and backward checks. Paper masking is automatic.
A user-confirmed floor-only polygon excludes chairs, walls, railings and
other objects by leaving them outside the region.

With the tested broad mask and a keyframe at 31, the reference chain
registered frame **36** with **205/223 inliers and 1.32 px native RMS**
on its final link. The next unresolved transition was **37 → 38** after
three low-support links. Direct links **35 → 36** and **35 → 37** passed
with **65/78** and **35/45** independent inliers, respectively. Direct
tests from 31 to 36 or 45 and from 35–37 to 39 or 41 did not pass. The
app therefore has a supported short recovery path, with no verified
video-wide path for this clip.

The sampled frames did not show the paper together with all four true
floor corners. The single-frame app accepted a real sheet selection
on frame 0 and withheld dimensions with the remaining inputs missing.
A synthetic browser exercise tested the complete eight-click workflow.
No balcony dimensions were inferred or saved.

## Diagnostic images

- [Frames around the failure and later views](frame_contact_sheet.jpg)
- [Native-resolution narrow-strip rejection](native_left_strip.jpg)
- [Same strip with reduced-resolution tracking and native validation](reduced_left_strip.jpg)
- [Clean floor registration](reduced_floor.jpg)
- [Shadow region still rejected](reduced_top_shadow.jpg)
- [Source mask coordinates, counts, and keyframe checks](diagnostics.json)
