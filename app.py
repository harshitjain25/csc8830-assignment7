from pathlib import Path
from runpy import run_path

run_path(str(Path(__file__).with_name("room_measurement_demo.py")), run_name="__main__")
