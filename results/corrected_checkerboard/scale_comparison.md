# Checkerboard scale comparison

Same ten stereo pairs, image preprocessing and corner assignments. Both global fits were rerun, and the 33.7 mm per-pair fit was recomputed. The measured baseline reference is 203.2 mm.

| Metric | 38.1 mm | 33.7 mm |
| --- | ---: | ---: |
| Accepted pairs | 10 | 10 |
| Left monocular reprojection RMS (px) | 0.1633 | 0.1633 |
| Right monocular reprojection RMS (px) | 0.1493 | 0.1493 |
| Global stereo RMS (px) | 21.9140 | 21.9140 |
| Global overall rectification RMS (px) | 27.7112 | 27.7112 |
| Global baseline (mm) | 854.6513 | 755.9534 |
| Global baseline excess (mm) | 651.4513 | 552.7534 |
| Per-pair median baseline (mm) | 251.4166 | 222.3815 |
| Median baseline excess (mm) | 48.2166 | 19.1815 |
| Per-pair overall rectification RMS (px) | 0.1278 | 0.1278 |
| Per-pair overall reprojection RMS (px) | 0.1565 | 0.1565 |
| Training vertical RMS (px) | 0.1533 | 0.1533 |
| Training reprojection RMS (px) | 0.1886 | 0.1886 |
| Held-out vertical RMS (px) | 0.1826 | 0.1826 |
| Held-out reprojection RMS (px) | 0.2029 | 0.2029 |
| Monitor mean optical depth Z (mm) | 1167.00 | 1032.23 |
| Monitor top edge (mm) | 598.96 | 529.79 |

| Pair | Old baseline (mm) | New baseline (mm) | Old per-pair vertical RMS (px) | New per-pair vertical RMS (px) | Old global vertical RMS (px) | New global vertical RMS (px) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | 247.66 | 219.06 | 0.1126 | 0.1126 | 41.1571 | 41.1572 |
| 02 | 251.38 | 222.35 | 0.1115 | 0.1115 | 11.6569 | 11.6569 |
| 03 | 261.71 | 231.49 | 0.1343 | 0.1343 | 10.7188 | 10.7188 |
| 04 | 251.46 | 222.42 | 0.1058 | 0.1058 | 26.2292 | 26.2293 |
| 05 | 246.05 | 217.63 | 0.1137 | 0.1137 | 25.4426 | 25.4426 |
| 06 | 257.48 | 227.74 | 0.1386 | 0.1386 | 31.7410 | 31.7410 |
| 07 | 253.80 | 224.49 | 0.1381 | 0.1381 | 46.6690 | 46.6691 |
| 08 | 246.51 | 218.04 | 0.0972 | 0.0972 | 11.2213 | 11.2214 |
| 09 | 248.25 | 219.58 | 0.1893 | 0.1893 | 32.4594 | 32.4594 |
| 10 | 253.64 | 224.35 | 0.1111 | 0.1111 | 5.8391 | 5.8391 |

Changing checkerboard scale reduces the photo-specific translations and lengths by about 11.5%. The median baseline moves closer to the measurement. Monocular and per-pair image errors are essentially unchanged. The global image errors also remain essentially unchanged and both fits fail fixed-rig screening.

The held-out test uses 36 corners for pose and 18 for scoring with intrinsics trained on the other nine pairs. It tests geometric alignment on the checkerboard plane. The monitor measurement uses the same two real endpoints and lacks physical ground truth. No fitted translation was constrained to the measured baseline.
