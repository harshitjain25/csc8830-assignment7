# Photo-specific stereo demo

From the project root:

```sh
./venv/bin/python calibrate_per_pair.py --measurement results/per_pair_calibration/monitor_correspondences.json
./venv/bin/python -m streamlit run per_pair_demo.py
```

Pair 07 opens with the monitor display edge example. Inspect the labeled
endpoints in the measurement tab. To try another visible edge, enter both
endpoint coordinates for each camera in the unrectified common canvas. The
canvas has a top-left origin and includes 192 px of left-side Pixel padding.
Use the same physical endpoints and keep their order consistent. The demo
screens vertical alignment and positive depth. Visual confirmation remains
necessary because unrelated points can lie on the same epipolar line.

Experimental NPZ files are for the corresponding existing image pairs only.
The monitor edge values use the checkerboard scale and have no physical ground
truth. See the diagnostic report for the held-out test and scale discrepancy.
