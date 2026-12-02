"""Saved example outputs shown below each demo in the web app.

Called at the end of room_measurement_demo.py and per_pair_demo.py, which
app.py serves (run with: ./venv/bin/python -m streamlit run app.py). The
images are reduced copies of the saved results in results/, so the page shows
what the app produced even before the viewer interacts with it.
"""

from pathlib import Path

import streamlit as st

FOLDER = Path(__file__).resolve().parent / "example_outputs"


def _image(name, caption, width="stretch"):
    path = FOLDER / name
    if path.is_file():
        st.image(str(path), caption=caption, width=width)


def part3():
    st.divider()
    st.header("Example outputs")
    st.write("Saved results from this app on my own videos, compared with tape measurements.")
    st.table([
        {"Measurement": "Balcony floor, short side", "App": "166.8 cm", "Tape": "165.1 cm", "Error": "1.7 cm (1.03%)"},
        {"Measurement": "Balcony floor, long side", "App": "326.3 cm", "Tape": "327.7 cm", "Error": "1.4 cm (0.43%)"},
        {"Measurement": "Balcony floor area", "App": "5.440 m²", "Tape": "5.410 m²", "Error": "0.030 m² (0.55%)"},
        {"Measurement": "Indoor room height", "App": "278.4 cm", "Tape": "274.3 cm (9 ft)", "Error": "4.1 cm (1.5%)"},
    ])
    st.subheader("Floor plan · Reference in view")
    _image("part3_floor_views.jpg",
           "Video IMG_6137.MOV. The measured footprint (blue) drawn back into the four frames used. "
           "The red circle is the room corner clicked in that frame and the letter-size reference sheet is outlined in yellow.")
    _image("part3_floor_plan.jpg",
           "Top-down plan of the measured balcony floor with all four edge lengths. "
           "Red dots are the individual corner estimates and blue circles are the corners used.")
    st.subheader("Wall height · Marked vertical edge")
    left, _ = st.columns((1, 1))
    with left:
        _image("part3_height.jpg",
               "Video IMG_6140.MOV, frame 0. Marks at 100 cm and 200 cm on the door-frame edge give a ceiling height of 278.4 cm.")


def part1():
    st.divider()
    st.header("Example outputs")
    st.write("Saved results from this app on my own stereo photographs (left: Google Pixel, right: iPhone).")
    st.table([
        {"Shape": "Edge", "Object": "Top edge of monitor display", "Depth Z": "103.22 cm",
         "Estimated size": "52.98 cm", "Measured": "53.34 cm", "Error": "0.36 cm (0.67%)"},
        {"Shape": "Rectangle", "Object": "White page on the monitor", "Depth Z": "103.72 cm",
         "Estimated size": "40.04 × 28.38 cm", "Measured": "not measured", "Error": "n/a"},
        {"Shape": "Polygon", "Object": "Top and left monitor edges", "Depth Z": "105.27 cm",
         "Estimated size": "52.98 cm and 29.81 cm", "Measured": "top edge 53.34 cm", "Error": "0.67% on top edge"},
        {"Shape": "Circle", "Object": "Circle on laptop, five pairs", "Depth Z": "n/a",
         "Estimated size": "136.49 mm median diameter", "Measured": "152.4 mm", "Error": "15.91 mm (10.44%)"},
    ])
    _image("part1_edge.jpg", "Single edge: matched endpoints of the monitor's top edge in the left and right images.")
    _image("part1_rectangle.jpg", "Rectangle: matched corners of the white page shown on the monitor.")
    _image("part1_polygon.jpg", "Polygon: matched vertices along the top and left edges of the monitor.")
    _image("part1_circle_pair.jpg",
           "Circle: one of the five circle pairs. The circle with numbered rim markers is on the laptop "
           "and the checkerboard is on the monitor.")
    left, _ = st.columns((2, 1))
    with left:
        _image("part1_circle_fit.jpg", "Circle: triangulated rim points and the fitted 3D circle for the same pair.")
    _image("part1_calibration_pairs.jpg", "The ten checkerboard calibration pairs.")
