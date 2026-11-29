# Balcony registration horizon audit

## What failed

The original implementation projected every corner of the full frame-0
tracking mask through the entire accumulated homography, even after the
floor visible in that frame had left later views. It rejected the current
link if any of those old corners crossed the projective horizon.

This failure was reproduced at **236 → 237** with the previously documented
0/105/141 mask setup. The local fit had **28/32 inliers** and **0.64 px RMS**.
The accumulated matrix was finite. Its raw pixel-coordinate condition number
was about **788,878**, but it was only **1.72** after expressing the same
homography in centered, image-scale units. The homogeneous denominators of
the four original vertices were approximately −0.00131, +0.38956, +0.47583,
and +0.08745. The first vertex projected to approximately (234,240, −276,587)
pixels, far outside the 512 × 910 image.

That observed failure was an out-of-view extrapolation check triggered by
camera motion. It did not come from dividing incorrectly or from weak local
matches at 236 → 237. Aggregate drift is still possible in any long chain.
The user's exact mask clicks from the original session were unavailable.
A separate replay of keyframe numbers 0, 105, 187, and 252 with inspected
floor masks did not reproduce the old error at 253–256. The same outdated
frame-0 extrapolation dependency was present there.

## Correction and checks

The tracker now clips projected masks to the visible image before
homogeneous division for masking. It checks local floor geometry, the
condition of the accumulated matrix in normalized coordinates, and the
valid projective chart of the supported floor. Measurement coordinates
remain unclipped and are tested on their own. A floor point is mapped into
the centimeter plane through the composed transform without an intermediate
Euclidean division at frame 0.

At confirmed keyframes the app tries direct floor-only matches. It compares
mutual SIFT matches, fits both directions using RANSAC, and checks reserved
spatially distinct matches and round-trip consistency. If direct matching
fails, a separately accepted adjacent chain can still reach the keyframe.
A direct link can bridge untrackable frames only when confirmed regions
have enough independent overlap. Existing clicks keep their original
frame number and pixels while the affected transforms are revalidated.

## What this clip supports

With the floor regions recorded in the JSON, the revised chain reached
**frame 436** from frame 0. Frames 131, 252 and 256 registered. At frame
256 the normalized condition was **1.91** and the final link had **122/123
inliers** and **0.85 px RMS**. The Streamlit test retained two draft clicks
on 131 and 252 while registering 256.

Frame **454 did not register in this test**. The adjacent route stopped
at **436 → 437** after three low-support links. The closest tested direct
comparison, **435 → 454**, produced **7** mutually matched floorboard
locations, below the required 18. The clip shows perspective and lighting
changes in this interval. The available matches did not establish an
independent link. Frame 436 is the furthest frame verified with these
regions, rather than a limit imposed by the app.

Keep the two confirmed corners. Try a nearby frame where the next corner
and overlapping floorboards are visible, then confirm a floor-only region
to register it. For a view without usable overlap, start an independent
measurement with a visible measured paper in that view, or use a steadier
overlapping clip that keeps floor texture and the missing corners in view.
A disconnected reference does not locate itself in the original floor
coordinate system. No complete balcony measurement was verified or exported.

[Legacy horizon trace](legacy_horizon_trace.txt) ·
[Keyframe regions, homographies, conditions and floor projections](new_chain.json) ·
[Run log](current_run.txt)
