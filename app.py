"""CSC 8830 Assignment 7 web app: Part 1 stereo object size and Part 3 room measurement.

Run with: ./venv/bin/python -m streamlit run app.py
"""

import streamlit as st

pages = st.navigation([
    st.Page("room_measurement_demo.py", title="Part 3 · Room dimensions from video", default=True),
    st.Page("per_pair_demo.py", title="Part 1 · Object size from calibrated stereo"),
])
pages.run()
