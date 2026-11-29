# Balcony frame registration

OpenCV indexes this file from 0 through 858. Confirm the 21.59 × 27.94 cm
sheet and the floorboard region on [frame 0](frame_000_region.png).
Refresh the floor mask in **Tracking region** on
[frame 105](frame_105_region.png). Each four-corner region is ordered T1–T4.
Then switch to **Floor boundary**, go to frame 141, and click **Register
this frame**. The test reached frame 141 using 238 inliers out of 243 and
0.62 px reprojection RMS on the final interframe link. The number describes
the final link only. It does not measure long-chain drift or metric error.

A separate test added fresh regions on [frame 141](frame_141_region.png) and
[frame 235](frame_235_region.png), then registered frame 300. The first
failure in that particular chain was 338 → 339 at the RANSAC inlier check.
An overlapping, already-registered floor frame can serve as a new keyframe.
A segment without visible overlapping floor must be measured with its own
visible physical reference.

No complete balcony footprint or real dimensions were verified or saved.
