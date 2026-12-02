"""Register the room point picker from an importable module."""

from pathlib import Path

import streamlit.components.v1 as components

point_picker = components.declare_component(
    "room_point_picker",
    path=str(Path(__file__).resolve().with_name("room_measurement_click")),
)
