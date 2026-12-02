"""Register the room point picker from an importable module.

Loads the click-on-image component in room_measurement_click/. It is imported
by room_measurement_demo.py and is not run on its own. To use it, start the web app:

Run:    ./venv/bin/python -m streamlit run app.py
"""

from pathlib import Path

import streamlit.components.v1 as components

point_picker = components.declare_component(
    "room_point_picker",
    path=str(Path(__file__).resolve().with_name("room_measurement_click")),
)
