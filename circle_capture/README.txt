CSC 8830 Assignment 7 - additional circle-target stereo captures
5 newly taken Pixel-left and iPhone-right photo pairs. Pairs 01-05 matched by capture order and visual viewpoint.
Use separately from the existing 10 checkerboard calibration pairs. Do not overwrite calibration/left or calibration/right.
Physical target: circle displayed on laptop, user measured diameter 6 in = 152.4 mm.
Checkerboard on separate monitor: 9 x 6 inner corners, approx 33.7 mm cell size.
Physical lens separation measured by user: 203.2 mm; do not force fit.
For each new pair estimate separate camera pose using checkerboard, then triangulate matching numbered circle perimeter points.
Do not reuse OLD per-pair extrinsics; the rig moved. Re-estimate R/T for each new pair.
Note: Visual matching is provisional; validate epipolar geometry and correspondence when processing.
