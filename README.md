# CSc 8830 Computer Vision · Assignment 7

Harshit Jain

- **Live app for this assignment:** https://csc8830-assignment7-iajrbzwphjrpcawixapwam.streamlit.app/
- **All my assignments in one place:** https://csc8830-computer-vision-portfolio-7arvgdczrahopgpltw2eom.streamlit.app/
- **Report (PDF):** [CSC8830_Assignment7_Report.pdf](CSC8830_Assignment7_Report.pdf)
- **Part 2 handwritten derivation:** [Assignment =7.pdf](Assignment%20%3D7.pdf)

## What this assignment covers

| Part | What I did | Result |
| --- | --- | --- |
| 1 | Measured the size of objects using two phones as a stereo pair | Monitor edge 52.98 cm against 53.34 cm measured (0.67% error) |
| 2 | Derived by hand how to measure size with uncalibrated stereo | Seven scanned pages, included in the report |
| 3 | Measured a floor and a room height from a phone video | Balcony floor within about 1% of the tape, room height within 1.5% |

Both apps show saved example outputs below the working demo, so you can see
the results without clicking anything.

## How to run it

You need Python 3.9 or newer.

```sh
python -m venv venv
./venv/bin/python -m pip install -r requirements.txt
./venv/bin/python -m streamlit run app.py
```

The app opens on Part 3. Part 1 is in the sidebar on the left.

To run the tests:

```sh
./venv/bin/python -m unittest discover -v
```

---

## Part 1 · Object size from calibrated stereo

### Setup

I used a Google Pixel as the left camera and an iPhone as the right camera. The
two lenses were 203.2 mm apart. For calibration I showed a checkerboard on my
monitor (9 × 6 inner corners, squares about 33.7 mm) and took ten photo pairs.
They are in `calibration/left/` and `calibration/right/`.

### How it works

1. I calibrate each phone on its own to get its focal length and lens distortion.
2. For a photo pair, I use the checkerboard to find how the right camera is
   rotated and shifted compared to the left one.
3. I rectify the two images so the same point sits on the same row in both.
4. For a point that I click in both images, the shift between them is the
   disparity `d`, and the depth is `Z = f · B / d`, where `f` is the focal
   length in pixels and `B` is the distance between the cameras.
5. Once every clicked point has a 3D position, the size is just the distance
   between points.

What the app reports for each shape:

- **Edge:** the distance between two points.
- **Rectangle:** width and height, each the average of the two opposite sides.
- **Circle:** it fits a circle to the points on the rim and reports the diameter.
- **Any other polygon:** the length of every visible edge.

Before showing a result, the app checks that each pair of clicks makes sense:
the depth must be positive, the two points must line up on the same row within
2 px, and the reprojection error must be under 2 px.

### The problem I ran into

Each phone calibrated fine by itself, and the checkerboard was found in all ten
pairs. But when I calibrated the two phones together, the result was wrong. It
said the cameras were 756 mm apart when they were really 203.2 mm apart, with a
reprojection error of 21.9 px.

I checked each pair one by one and found the reason. The angle between the two
phones changed by up to about 10° from one pair to the next, which means the
phones moved a little between shots. I also checked whether the checkerboard
corners were being read in reverse order, and they were not.

To get around this, I work out the camera positions separately for each photo
pair, using the checkerboard that is visible in that pair. This gave a good
alignment (0.13 px). The downside is that a checkerboard has to be in the photo,
and the calibration from one pair cannot be reused for another.

### Results

| Shape | Object | Depth | App estimate | Measured | Error |
| --- | --- | ---: | ---: | ---: | ---: |
| Edge | Top edge of my monitor | 103.22 cm | 52.98 cm | 53.34 cm | 0.36 cm (0.67%) |
| Rectangle | White page on the monitor | 103.72 cm | 40.04 × 28.38 cm | not measured | – |
| Polygon | Top and left monitor edges | 105.27 cm | 52.98 and 29.81 cm | top edge 53.34 cm | 0.67% |
| Circle | Circle on my laptop, 5 pairs | – | 136.49 mm (median) | 152.4 mm | 15.91 mm (10.44%) |

The edge result is close to the real value. The circle is about 10% too small,
but it is consistent: all five pairs gave between 136.20 and 138.51 mm. I took
the circle photos in a separate session, and I think the checkerboard squares on
the screen were a different size that day. If the squares were 38.1 mm, which is
the value I wrote down the first time, the diameter would come out as 154.3 mm
(1.3% error). I could not confirm this, so I am reporting the original number.

![Part 1 app showing the monitor edge measurement](results/part1_final/app_verified_edge.png)

### Running the Part 1 scripts

The saved calibration is already in the repo, so the app works right away. To
rebuild everything from the photos:

```sh
./venv/bin/python calibrate_stereo.py       # both phones together (this one fails its checks, as explained above)
./venv/bin/python calibrate_per_pair.py     # one calibration per photo pair
./venv/bin/python export_part1_examples.py  # saves the edge, rectangle and polygon examples
./venv/bin/python measure_real_circle.py    # measures the circle in the five circle pairs
```

In the app, pick a pair, open **Measure a shape**, choose the shape, and enter
the matching points for the left and right images.

---

## Part 2 · Uncalibrated stereo (by hand)

This part is a handwritten derivation, so there is no code for it. The scanned
pages are in [Assignment =7.pdf](Assignment%20%3D7.pdf) and also inside the report.

In short, it covers:

- the epipolar constraint and finding the fundamental matrix from eight point matches
- building the two camera matrices and triangulating points
- why uncalibrated stereo alone cannot give real sizes
- how the essential matrix and a known baseline fix the scale
- the depth and size formulas, with a worked example

---

## Part 3 · Room dimensions from video

### The idea

This part uses only one phone, so it does not need the stereo calibration from
Part 1. I put an object of known size in the scene and use it as a ruler.

**Floor.** The floor is flat, so a sheet of known size lying on it tells me how
image pixels map to real positions on the floor (a homography). After that, I
can click any point on the floor and get its position in centimeters.

A whole floor does not fit in one frame, so I click on several frames. Each
frame works out its own mapping from the same sheet, so all the corners end up
in the same coordinate system. This means I do not need to track anything
between frames.

**Height.** I put two tape marks at known heights on a vertical edge. Together
with the floor point, that gives three known heights on one line. Because
perspective keeps the cross-ratio of points on a line, those three points are
enough to work out the height of a fourth point, which is the ceiling.

### How to use the app

1. Put a rectangle of known size flat on the floor and mark one corner as corner 1.
2. Record a video with the normal lens and no zoom. Move slowly so every floor
   corner shows up together with the whole rectangle at least once.
3. Open **Floor plan → Reference in view**. On a frame, click the four corners
   of the rectangle in the same order every time, then click the room corners
   you can see. Repeat on other frames until all four room corners are done.
4. For height, put two marks at measured heights on a vertical edge. Open
   **Wall height → Marked vertical edge** and click the floor point, the lower
   mark, the upper mark and the ceiling.
5. Click **Save measurement results**.

### Floor result · my balcony

Video: `videos/IMG_6137.MOV`. Reference: a US Letter sheet (21.59 × 27.94 cm).

| | App | Tape | Error |
| --- | ---: | ---: | ---: |
| Short side | 166.8 cm | 165.1 cm | 1.7 cm (1.03%) |
| Long side | 326.3 cm | 327.7 cm | 1.4 cm (0.43%) |
| Area | 5.440 m² | 5.410 m² | 0.030 m² (0.55%) |

The four edges came out as 167.8, 325.5, 165.7 and 327.0 cm, and the corner
angles were all within 1.5° of 90°, so the shape is close to a rectangle.

![The measured floor drawn back onto the four frames I used](results/part3_final/20261202T034006Z_1f730a5e/floor_views.jpg)

![Top-down plan of the measured floor](results/part3_final/20261202T034006Z_1f730a5e/floor_plan.jpg)

**How repeatable is it?** The tape comparison tells me how accurate the final
numbers are. To check repeatability, I clicked corner 4 in two different frames
(542 and 554). The two estimates were 33.3 cm apart, and the app uses their
average. This happens because the paper is small compared to the floor, so a
tiny error in clicking the paper corners turns into a large shift far away.

My first run used only one click for corner 4 and gave 170.8 × 333.8 cm, which
is 3.4% and 1.9% off. Averaging two views brought both sides to within about 1%.

I also ran a small simulation of a 3 × 4 m room. A letter sheet gave about 10%
error, while a 1 × 1 m reference gave under 1%. So a bigger reference on the
floor would be the best way to improve this.

### Height result · indoor room

Video: `videos/IMG_6140.MOV`, frame 0. Marks at 100 cm and 200 cm on the edge of
a door frame.

| | Value |
| --- | ---: |
| App | 278.4 cm |
| Tape | 274.3 cm (9 ft) |
| Error | 4.1 cm (1.5%) |

When I added a few pixels of random error to the clicks, the answer moved by
about 4 cm either way, so the 4.1 cm difference is about what I would expect
from clicking. The ceiling click was the hardest one, because the door frame
ends just above the upper mark and I had to click on the plain wall above it.

![Height measured along the marked edge](results/part3_final/20261202T044012Z_1a31f93e/wall_annotated.png)

### Limitations

- I could not find a rectangular indoor room at home with all four floor corners
  clear, so I measured the floor on the balcony and the height in an indoor
  room. Both have the same measured height of 9 ft. I am not reporting a volume.
- The paper reference was small compared to the floor, which hurt repeatability.
- Only corner 4 was clicked in two frames. The other three corners have no
  second check.
- I did not correct for lens distortion in Part 3.

### Other modes in the app

Before I settled on **Reference in view**, I built three other ways to measure
the floor. They are still in the app:

- **Single frame:** for when the paper and all four floor corners fit in one frame.
- **Advanced multi-frame tracking:** follows the floor from frame to frame using
  feature tracking. On my balcony video the tracking kept breaking partway
  through, which is why I moved to the reference-in-view method.
- **Advanced numeric entry:** type pixel and real-world coordinates by hand.

---

## What is in this repo

| File or folder | What it is |
| --- | --- |
| `app.py` | Starts the web app with both parts |
| `per_pair_demo.py` | Part 1 page |
| `room_measurement_demo.py` | Part 3 page |
| `example_outputs.py`, `example_outputs/` | The saved outputs shown below each demo |
| `calibrate_stereo.py`, `calibrate_per_pair.py` | Stereo calibration |
| `measure_stereo_shapes.py`, `measure_real_circle.py` | Size calculations for Part 1 |
| `room_measurement.py` | Floor and height calculations for Part 3 |
| `floor_registration.py`, `floor_overlap.py` | Floor tracking for the older Part 3 modes |
| `diagnose_stereo.py`, `analyze_stereo_subset.py`, `audit_*.py`, `compare_checkerboard.py` | Scripts I used to find out why the stereo calibration failed |
| `test_*.py` | Automated tests |
| `calibration/`, `circle_capture/` | Stereo photos for Part 1 |
| `videos/` | Videos for Part 3 |
| `results/` | Saved calibration files, measurements and images |

## References

1. Z. Zhang, "A flexible new technique for camera calibration," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 22, no. 11, pp. 1330–1334, 2000.
2. OpenCV, "Camera Calibration and 3D Reconstruction (calib3d module)." https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
3. R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004.
4. H. C. Longuet-Higgins, "A computer algorithm for reconstructing a scene from two projections," *Nature*, vol. 293, pp. 133–135, 1981.
5. R. I. Hartley, "In defense of the eight-point algorithm," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 19, no. 6, pp. 580–593, 1997.
6. A. Criminisi, I. Reid and A. Zisserman, "Single view metrology," *International Journal of Computer Vision*, vol. 40, no. 2, pp. 123–148, 2000.
7. M. A. Fischler and R. C. Bolles, "Random sample consensus," *Communications of the ACM*, vol. 24, no. 6, pp. 381–395, 1981.
8. S. K. Nayar, "First Principles of Computer Vision," Columbia University. https://www.youtube.com/@firstprinciplesofcomputerv3258/playlists
9. Streamlit. https://streamlit.io
