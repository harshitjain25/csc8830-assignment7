# Part 1 calibration audit and methodology

## Inputs and coordinate systems

Ten numbered Pixel-left/iPhone-right photo pairs. The 9 × 6 internal corner
grid has modeled coordinates `(33.7 c, 33.7 r, 0)` mm. The nominal equal-cell
size comes from approximate manual board dimensions. The measured 203.2 mm
lens separation is a reference. The optimizer did not use it as a constraint.

The photos appear upright. The JPEGs lack EXIF capture timestamps and orientation
tags. The loader handles EXIF orientation when available. Pixel frames are
1152 × 2048 and iPhone frames are 1536 × 2048. The calibration preserves image
scale and pads the Pixel horizontally by 192 pixels per side. Images, corners,
intrinsics and manual coordinates all use the same canvas convention.
Checkerboard square polarity and grid handedness were checked. Pair 09 required
a right-image detector-order reversal. The calibration uses that correction.

## Camera model and reconstruction

Independent planar calibration estimates each camera's focal lengths, principal
point and radial/tangential distortion. Saved mono RMS was 0.1633 px for the
Pixel and 0.1493 px for the iPhone. In the ten nine-pair fits, Pixel focal
length in x was 1625.24–1641.05 px and iPhone was 1543.32–1566.29 px.
Pixel k3 ranged from −3.789 to −0.072 and iPhone k3 from 1.886 to 2.734.
Focal lengths are relatively stable on this dataset. High-order distortion is
sensitive to which images are included, especially on the Pixel. Low corner
residuals do not establish reliable extrapolation at the full image edges.

Each board pose maps board coordinates to its camera frame. For per-pair board
poses (R_L, t_L) and (R_R, t_R), the left-to-right transform is
`R = R_R R_Lᵀ`, `T = t_R − R t_L`. Its estimated baseline is `||T||₂`.
OpenCV stereo rectification provides the rotations and the projection matrices
P1 and P2. Each selected pixel is undistorted and mapped into its rectified
view before linear homogeneous triangulation. Dividing XYZ by w places the
point in the rectified left camera frame. The method checks forward disparity,
finite homogeneous reconstruction, positive depth in both original camera
frames, cross-line alignment and reprojection into both distorted input canvases.

Mean optical depth is the mean of the reconstructed Z coordinates. Edge
length is the 3D Euclidean endpoint distance. Rectangle width and height are
averages of the respective opposite edges. The visible polygon path length
sums the selected consecutive edges and includes closure only when explicitly
selected. Circle mode fits a plane by SVD, then fits a circle in that plane.
It reports center, diameter, arc coverage and combined radial/out-of-plane RMS.
In each mode, geometry checks supplement visual confirmation of correspondence.

## Independent fixed-rig check

The original all-ten fixed-rig fit failed. Its stereo RMS was 21.9140 px,
baseline 755.95 mm and rectification RMS 27.7112 px at 33.7 mm cell spacing.

A separate robust leave-one-pair-out check refit intrinsics on nine pairs,
derived nine relative poses, and formed a single pose using a rotation medoid
and coordinate-wise median translation. For each held-out pair, its left
board observations alone established the board pose. The fixed transform
predicted right-camera corner locations. The right observations were used
only for scoring. No folds were selected using held-out error.

The pooled held-out right prediction RMS was **130.68 px** (20.02–196.67 px).
Held-out rectification RMS was **37.24 px** pooled (1.06–72.09 px). This robust
test did not validate reusable geometry. The pose disagreement could reflect
viewpoint or camera-model differences. The available metadata cannot isolate
the cause. No reusable calibration was installed.

The photo-specific model reaches **0.1278 px** pooled rectification RMS and
**0.2029 px** held-out reprojection RMS. Its corner holdout leaves the pair
out of the intrinsics fit and fits its pose from 36 corners before scoring
the other 18. This measures same-plane prediction within that photo pair.
Estimated baselines span 217.63–231.49 mm, with median **222.38 mm**.
The median exceeds the physical reference by 19.18 mm. Board size scales
translations and reconstructed lengths jointly. No post-fit rescaling was
applied. These models apply to the photographed scenes.

## References

- Zhengyou Zhang, *A Flexible New Technique for Camera Calibration*. [Microsoft Research technical report](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr98-71.pdf)
- OpenCV, *Camera Calibration and 3D Reconstruction*, including pose estimation,
  distortion, stereo rectification and homogeneous triangulation. [OpenCV calib3d documentation](https://legacy-docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
