"""Streamlit interface for physically referenced video room measurements.

Part 3 page of the web app: measure a floor footprint and a room height from
a phone video by clicking points on its frames.

Run:    ./venv/bin/python -m streamlit run app.py   (opens on this page)
        ./venv/bin/python -m streamlit run room_measurement_demo.py   (Part 3 only)
Needs:  a video in videos/, or upload an MP4 or MOV in the app.
Writes: results/part3_final/<timestamp>/ when you select Save measurement results.
"""

import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import streamlit as st
import example_outputs

from floor_registration import FAILED, REGISTERED, UNCERTAIN, FloorRegistration
from room_point_picker import point_picker

from room_measurement import (
    RESULTS, annotate_floor_view, click_pixel, floor_dimensions, height_from_marks, map_points,
    measure_floor_views, measure_plane, measure_registered_floor,
    open_video, paper_calibration, parse_points, read_frame, volume_cm3,
)

st.set_page_config(page_title="Room measurement from video", layout="wide")
st.title("Room measurement from video")
st.write("Measure a floor footprint and room height from separate planar references.")
with st.expander("Recording and reference instructions"):
    st.markdown(
        "1. Measure a rectangle on the floor and a separate vertical rectangle on a wall. "
        "Use a tape measure for both sides of each rectangle. Mark the four corners with tape.\n"
        "2. Record an MP4 or MOV using one camera lens, steady movement and good lighting. "
        "Keep the floor reference and floor boundary visible in one frame, and the wall "
        "reference and a floor-to-ceiling wall edge visible in a wall frame. They can be "
        "different frames of the same room.\n"
        "3. Enter each reference's image pixels and matching physical plane coordinates "
        "in centimetres. For a measured rectangle, use (0,0), (width,0), "
        "(width,height), (0,height). Enter the measured values in place of those labels. "
        "For the wall, the second coordinate increases upwards.\n"
        "4. Add an optional tracking region covering only that plane. Use textured "
        "surfaces and keep the selected features visible when moving between frames."
    )
    st.caption("A frame grid gives image coordinates. The image origin is the top-left pixel. "
               "Use the original-size download to inspect precise positions.")
    st.caption("Distances depend on accurate references, flat surfaces, and lens distortion. "
               "Tracking transfers your selections between frames. It does not independently verify scale.")

upload = st.file_uploader("Room video", type=("mp4", "mov"))
video_dir = Path(__file__).resolve().parent / "videos"
local_videos = sorted((path for path in video_dir.iterdir()
                       if path.is_file() and path.suffix.lower() in (".mp4", ".mov")),
                      key=lambda path: path.stat().st_mtime, reverse=True) if video_dir.is_dir() else []
local_video = None
if upload is None and local_videos:
    local_video = st.selectbox("Project video", local_videos, format_func=lambda path: path.name)
if upload is None and local_video is None:
    example_outputs.part3()
    st.stop()


@st.cache_data
def file_hash(path, mtime_ns, size):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def with_grid(frame):
    image = frame.copy()
    h, w = image.shape[:2]
    step = max(25, round(max(w, h) / 10 / 25) * 25)
    for x in range(step, w, step):
        cv2.line(image, (x, 0), (x, h - 1), (108, 146, 144), 1)
        cv2.putText(image, str(x), (x + 3, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    for y in range(step, h, step):
        cv2.line(image, (0, y), (w - 1, y), (108, 146, 144), 1)
        cv2.putText(image, str(y), (5, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return image


def length(value):
    return f"{value:.1f} cm · {value / 100:.3f} m"


def plane_panel(capture, count, kind, source_id):
    key = f"{source_id}_{kind}"
    state_key = f"{key}_result"
    reference, displayed = st.columns(2)
    start = reference.number_input("Reference frame index", min_value=0, max_value=count-1,
                                   value=0, step=1, key=f"{key}_start")
    target = displayed.number_input("Annotated frame index", min_value=start,
                                    max_value=count-1,
                                    value=start, step=1, key=f"{key}_target_{start}")
    frame = read_frame(capture, start)
    h, w = frame.shape[:2]
    st.image(with_grid(frame), channels="BGR", caption=f"Frame {start} · {w} × {h} pixels", width="stretch")
    ok, encoded = cv2.imencode(".png", frame)
    if ok:
        st.download_button("Download original-size frame", encoded.tobytes(), f"{kind}_{start}.png",
                           mime="image/png", key=f"{key}_download_{start}")
    left, right = st.columns(2)
    pixel_text = left.text_area("Reference pixels", placeholder="x, y (one matching corner per line)",
                                key=f"{key}_pixels_{start}")
    world_text = right.text_area("Matching plane coordinates (cm)", placeholder="u, v (same order)",
                                key=f"{key}_world_{start}")
    boundary_help = ("Four floor corners in perimeter order. Enter a length edge first."
                     if kind == "floor" else "Two points on the same vertical wall edge, floor and ceiling.")
    boundary_text = st.text_area("Boundary pixels", help=boundary_help,
                                 placeholder="x, y (one point per line)", key=f"{key}_boundary_{start}")
    with st.expander("Optional tracking region"):
        region_text = st.text_area("Coplanar tracking polygon pixels",
                                   placeholder="x, y (one vertex per line)",
                                   help="Leave blank to track inside the inlier reference corners.",
                                   key=f"{key}_region_{start}")
    signature = (start, target, pixel_text, world_text, boundary_text, region_text)
    if st.button(f"Confirm Points and measure {kind}" if kind == "floor" else "Measure wall",
                 key=f"{key}_button"):
        st.session_state.pop(state_key, None)
        try:
            result = measure_plane(capture, kind, start, target, parse_points(pixel_text),
                                   parse_points(world_text), parse_points(boundary_text),
                                   parse_points(region_text) if region_text.strip() else None)
            st.session_state[state_key] = (signature, result)
        except (ValueError, cv2.error) as exc:
            st.error(str(exc))
    saved = st.session_state.get(state_key)
    if not saved or saved[0] != signature:
        return None
    return render_measurement(saved[1], kind)


def render_measurement(result, kind):
    record, annotation = result
    target = record["display_frame"]
    if kind == "floor":
        for col, (label, value) in zip(st.columns(3), (
            ("Floor length", length(record["length_cm"])),
            ("Floor width", length(record["width_cm"])),
            ("Floor area", f"{record['area_cm2']:,.0f} cm² · {record['area_cm2']/10000:.3f} m²"),
        )):
            col.metric(label, value)
        if not record["rectangular"]:
            st.caption("The corners do not form a sufficiently rectangular footprint. "
                       "Length and width are opposite-edge averages. Volume is withheld.")
    else:
        st.metric("Wall height", length(record["height_cm"]))
    count_inliers = sum(record["reference_inliers"])
    st.caption(f"Plane fit: {count_inliers}/{len(record['reference_inliers'])} inliers, "
               f"reprojection RMS {record['reference_rms_px']:.2f} px. "
               "With exactly four reference points, this fit has no redundant point for verification.")
    if record["tracking"]:
        st.dataframe(record["tracking"], hide_index=True)
    st.image(annotation, channels="BGR", caption=f"{kind.title()} measurement · frame {target}", width="stretch")
    return record, annotation



def single_frame_panel(capture, count, source_id):
    st.subheader("Measure one frame")
    st.write("Choose a frame showing the paper and all four true floor corners. If any corner "
             "is hidden, choose another frame or use Advanced multi-frame tracking.")
    key = f"{source_id}_single_floor"
    if count > 1:
        index = st.slider("Frame", 0, count - 1, key=f"{key}_frame")
    else:
        index = 0
    frame = cached_frame(capture, source_id, index)
    h, w = frame.shape[:2]
    st.caption(f"Frame {index} of {count - 1} · {w} × {h} original pixels")
    width, height = st.columns(2)
    width_cm = width.number_input("Paper width (cm)", min_value=0.1, value=21.59, key=f"{key}_width")
    height_cm = height.number_input("Paper height (cm)", min_value=0.1, value=27.94, key=f"{key}_height")
    state = st.session_state.setdefault(f"{key}_points_{index}", dict(
        paper=[], boundary=[], paper_confirmed=None, result=None, epoch=0, last_event=None))
    name = st.radio("Points to select", ("Paper corners", "Floor boundary"), horizontal=True,
                    key=f"{key}_stage")
    group = "paper" if name == "Paper corners" else "boundary"
    ready = state["paper_confirmed"] == (width_cm, height_cm)
    st.write("Click upper-left, upper-right, lower-right, then lower-left on the sheet."
             if group == "paper" else
             "Click the four true floor-level corners in perimeter order. Start with a length edge.")
    if group == "boundary" and not ready:
        st.info("Confirm the paper corners on this frame first.")

    undo, reset, action = st.columns(3)
    did_undo = undo.button("Undo", key=f"{key}_undo", disabled=not state[group])
    did_reset = reset.button("Reset", key=f"{key}_reset", disabled=not state[group])
    if did_undo or did_reset:
        if did_reset:
            state[group].clear()
        else:
            if state[group]:
                state[group].pop()
        if group == "paper":
            state["paper_confirmed"] = None
        state.update(result=None, epoch=state["epoch"] + 1)
        st.rerun()

    if group == "paper":
        if action.button("Confirm paper corners", disabled=len(state["paper"]) != 4):
            try:
                paper_calibration(state["paper"], width_cm, height_cm)
                state.update(paper_confirmed=(width_cm, height_cm), result=None)
                st.success("Paper reference confirmed.")
                ready = True
            except (ValueError, cv2.error) as exc:
                st.error(str(exc))
    else:
        valid = False
        if ready and len(state["boundary"]) == 4:
            try:
                H, _, _ = paper_calibration(state["paper"], width_cm, height_cm)
                coords = map_points(np.array(state["paper"] + state["boundary"]), H)[4:]
                floor_dimensions(coords)
                valid = True
            except (ValueError, cv2.error) as exc:
                st.error(str(exc))
        if action.button("Calculate floor dimensions", disabled=not valid):
            try:
                record, annotation, _ = measure_registered_floor(
                    capture, index, state["paper"], width_cm, height_cm,
                    [(index, point) for point in state["boundary"]])
                state["result"] = (record, annotation)
            except (ValueError, cv2.error) as exc:
                st.error(str(exc))

    token = f"{key}_{index}_{group}_{state['epoch']}"
    groups = [dict(points=state[n], labels=[str(i+1) for i in range(len(state[n]))],
                   color=color, closed=len(state[n]) == 4)
              for n, color in (("paper", "#ffe184"), ("boundary", "#58deed"))]
    event = show_picker(frame, groups, len(state[group]) < 4 and (group == "paper" or ready),
                        token, f"{key}_picker")
    xy = click_pixel(event, token, frame.shape)
    if xy is not None and state["last_event"] != event["id"]:
        state["last_event"] = event["id"]
        if len(state[group]) < 4 and (group == "paper" or ready) and xy not in state[group]:
            state[group].append(xy)
            state["result"] = None
            if group == "paper":
                state["paper_confirmed"] = None
            st.rerun()
    st.caption(f"{len(state[group])}/4 selected · Yellow: paper · Cyan: floor boundary")
    if ready and state["result"] is not None:
        return render_measurement(state["result"], "floor")
    return None


def show_picker(frame, groups, enabled, token, key):
    h, w = frame.shape[:2]
    factor = min(1, 1280/max(h, w))
    preview = cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) if factor < 1 else frame
    _, jpeg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 91])
    return point_picker(preview="data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
                        width=w, height=h, groups=groups, enabled=enabled, token=token,
                        key=key, default=None)


def visual_floor_panel(capture, count, source_id):
    key = f"{source_id}_visual_floor"
    state = st.session_state.setdefault(key, {"paper": [], "boundary": [], "region": [],
                                              "confirmed_paper": None,
                                              "result": None, "epoch": 0, "last_event": None})
    state.setdefault("region_frame", None)
    state.setdefault("registration", None)
    st.subheader("Select floor points")
    widths = st.columns(2)
    width_cm = widths[0].number_input("Paper width (cm)", min_value=0.1, value=21.59, key=f"{key}_width")
    height_cm = widths[1].number_input("Paper height (cm)", min_value=0.1, value=27.94, key=f"{key}_height")
    stage = st.radio("Points to select", ("Paper corners", "Floor boundary", "Tracking region"),
                     horizontal=True, key=f"{key}_stage")
    group = {"Paper corners": "paper", "Floor boundary": "boundary", "Tracking region": "region"}[stage]
    start = state["paper"][0][0] if state["paper"] else None
    number_key = f"{key}_frame"
    slider_key = f"{key}_scrub"
    st.session_state.setdefault(number_key, 0)
    st.session_state.setdefault(slider_key, 0)

    def sync_frame(source, destination):
        st.session_state[destination] = st.session_state[source]

    if count > 1:
        slider, number = st.columns((3, 1))
        slider.slider("Scrub video", min_value=0, max_value=count - 1, key=slider_key,
                      on_change=sync_frame, args=(slider_key, number_key))
    else:
        number = st
    frame_index = number.number_input("Video frame number (0-based)", min_value=0,
                                      max_value=count - 1, step=1, key=number_key,
                                      on_change=sync_frame, args=(number_key, slider_key))
    frame = read_frame(capture, frame_index)
    h, w = frame.shape[:2]
    st.caption(f"Frame {frame_index} of {count - 1} · {w} × {h} original pixels")
    paper = state["confirmed_paper"]
    paper_ready = paper is not None and paper[2:] == (width_cm, height_cm)
    registration = state["registration"] if paper_ready else None
    if registration is not None and "version" not in registration.__dict__:
        # Upgrade an open session without discarding its confirmed paper or
        # native boundary clicks. Recheck masks before trusting old poses.
        previous = registration
        registration = FloorRegistration(previous.anchor, previous.keyframes[previous.anchor],
                                         paper=np.asarray(paper[1]))
        registration.version = FloorRegistration.version
        state["registration"] = registration
        state["result"] = None
        for index in sorted(previous.keyframes, key=lambda i: abs(i - previous.anchor)):
            if index != previous.anchor:
                try:
                    registration.add_keyframe(capture, index, previous.keyframes[index])
                except ValueError as exc:
                    st.caption(str(exc))
    if paper_ready:
        st.caption(f"Paper confirmed on frame {paper[0]}.")
    if group == "region" and state["region_frame"] != frame_index:
        state["region"] = []
        state["region_frame"] = frame_index
        state["epoch"] += 1

    def status_for(index):
        if not paper_ready:
            return UNCERTAIN, "Confirm the paper reference first."
        if index == paper[0]:
            return REGISTERED, "Paper reference frame."
        if registration is None:
            return UNCERTAIN, "Confirm a floorboard tracking region on the paper frame first."
        if index in registration.frames:
            status = registration.frames[index]
            return status.label, status.detail
        failure = registration.cached_failure(index)
        if failure:
            return failure.label, failure.detail
        return UNCERTAIN, "Select Register this frame to check the tracking chain."

    def register_frame(index):
        if paper_ready and index == paper[0]:
            return True
        if registration is not None:
            with st.spinner(f"Checking floorboard registration to frame {index}…"):
                return registration.resolve(capture, index).label == REGISTERED
        return False

    if group == "paper":
        st.write("In one frame, click the actual paper corners in numbered order 1 → 2 → 3 → 4. "
                 "Start at the upper-left corner of the sheet, then upper-right, lower-right and lower-left.")
        if start is not None and frame_index != start:
            st.info(f"Continue selecting paper corners on frame {start}, or reset to choose a different frame.")
    elif group == "boundary":
        st.write("Click the four floor-level balcony corners in perimeter order. Start with a length edge. "
                 "You can change frames between clicks. Only registered points are used.")
        if not paper_ready:
            st.info("Confirm the paper corners and dimensions first.")
    else:
        st.write("First confirm a four-corner region of bare floorboards on the paper frame. "
                 "To extend the chain, confirm a new floor region in a frame that overlaps a confirmed keyframe. "
                 "Exclude walls, doors, railings, furniture and other raised objects.")
        st.caption("For a disconnected segment, start again with a visible measured paper "
                   "reference. Measurements from disconnected references cannot be combined.")
    if group != "paper" and paper_ready:
        can_register = registration is not None and frame_index != paper[0]
        if st.button("Register this frame", key=f"{key}_register", disabled=not can_register):
            register_frame(frame_index)
        label, detail = status_for(frame_index)
        st.caption(f"Frame {frame_index} · {label} · {detail}")
        if registration is not None:
            st.caption("Confirmed tracking keyframes: " + ", ".join(map(str, sorted(registration.keyframes))))
    if state["boundary"]:
        st.table([{"Floor corner": i, "Frame": index, "Registration": status_for(index)[0]}
                  for i, (index, _) in enumerate(state["boundary"], 1)])

    buttons = st.columns(3)
    undo = buttons[0].button("Undo", key=f"{key}_undo", disabled=not state[group])
    reset = buttons[1].button("Reset", key=f"{key}_reset", disabled=not state[group])
    confirm = buttons[2].button("Confirm Points", key=f"{key}_confirm")

    def invalidate():
        if group != "region":
            state["result"] = None
        if group == "paper":
            state["confirmed_paper"] = None
            state["registration"] = None
            state["region"] = []

    if undo or reset:
        invalidate()
        if reset:
            state[group] = []
        else:
            if state[group]:
                state[group].pop()
        state["epoch"] += 1
        st.rerun()

    if confirm:
        try:
            if len(state[group]) != 4:
                raise ValueError(f"Select four {stage.lower()} before confirming.")
            if group == "paper":
                reference = [point for _, point in state["paper"]]
                paper_calibration(reference, width_cm, height_cm)
                previous_paper = state["confirmed_paper"]
                if previous_paper is None or previous_paper[:2] != (start, reference):
                    state["registration"] = None
                state["confirmed_paper"] = (start, reference, width_cm, height_cm)
                state["result"] = None
                st.success(f"Paper corners confirmed on frame {start}.")
            elif not paper_ready:
                raise ValueError("Confirm the paper corners with the current dimensions first.")
            elif group == "region":
                region = np.array([point for _, point in state["region"]], dtype=np.float32)
                if not cv2.isContourConvex(region) or cv2.contourArea(region) < 25:
                    raise ValueError("Click a convex region of textured floor in perimeter order.")
                if registration is None:
                    if frame_index != paper[0]:
                        raise ValueError(f"Confirm the first floorboard region on paper frame {paper[0]}.")
                    registration = FloorRegistration(paper[0], region, paper=np.asarray(paper[1]))
                    registration.version = FloorRegistration.version
                    state["registration"] = registration
                else:
                    with st.spinner(f"Checking overlap for keyframe {frame_index}…"):
                        status = registration.add_keyframe(capture, frame_index, region)
                    st.caption(status.detail)
                state["result"] = None
                st.success(f"Floorboard tracking region confirmed on frame {frame_index}.")
            else:
                state["result"] = None
                if any(index != paper[0] for index, _ in state["boundary"]) and registration is None:
                    raise ValueError("Confirm a floorboard tracking region before registering other frames.")
                with st.spinner("Checking selected floor frames and measuring…"):
                    record, annotated, transforms = measure_registered_floor(
                        capture, *paper, state["boundary"], registration=registration)
                state["result"] = (paper, record, annotated, transforms)
                st.success("Floor boundary confirmed.")
        except (ValueError, cv2.error) as exc:
            st.error(str(exc))

    paper = state["confirmed_paper"]
    paper_ready = paper is not None and paper[2:] == (width_cm, height_cm)
    registration = state["registration"] if paper_ready else None
    saved = state["result"] if paper_ready else None
    token = f"{source_id}_{group}_{frame_index}_{state['epoch']}"
    enabled = len(state[group]) < 4 and (
        (group == "paper" and (start is None or frame_index == start))
        or (group == "region" and paper_ready
            and (registration is not None or frame_index == paper[0]))
        or (group == "boundary" and paper_ready)
    )
    groups = []
    for name, color, prefix in (("paper", "#ffe184", ""), ("boundary", "#58deed", ""),
                                ("region", "#b99cff", "T")):
        chosen = [(f"{prefix}{number}", point) for number, (index, point) in
                  enumerate(state[name], 1) if index == frame_index]
        if saved and name in ("paper", "boundary") and frame_index in saved[3]:
            original = saved[1]["reference_pixels" if name == "paper" else "boundary_pixels"]
            try:
                mapped = map_points(original, saved[3][frame_index])
            except ValueError:
                # Some remote vertices may lie beyond this particular camera's
                # horizon. Keep the local observed points visible in that case.
                pass
            else:
                chosen = [(str(i), xy.tolist()) for i, xy in enumerate(mapped, 1)]
        if name == "region" and not chosen and registration is not None and frame_index in registration.keyframes:
            chosen = [(f"T{i}", point.tolist()) for i, point in
                      enumerate(registration.keyframes[frame_index], 1)]
        labels = [label for label, _ in chosen]
        connected = (name != "boundary" or all(int(b) == int(a) + 1
                                               for a, b in zip(labels, labels[1:])))
        groups.append(dict(points=[p for _, p in chosen], labels=labels,
                           color=color, connected=connected, closed=len(chosen) == 4))
    event = show_picker(frame, groups, enabled, token, f"{key}_picker")
    pixel = click_pixel(event, token, frame.shape)
    if pixel is not None and event["id"] != state["last_event"]:
        state["last_event"] = event["id"]
        if enabled and (frame_index, pixel) not in state[group]:
            if group == "boundary" and not register_frame(frame_index):
                label, detail = status_for(frame_index)
                st.error(f"Frame {frame_index} · {label}. {detail}")
            else:
                invalidate()
                state[group].append((frame_index, pixel))
                st.rerun()
    st.caption(f"{len(state[group])}/4 selected · Yellow: paper · Cyan: floor boundary · Purple: tracking region")
    if saved:
        st.caption(f"Combined measurement shown in paper frame {saved[1]['reference_frame']}. "
                   "Choose any selected boundary frame above to see the transferred overlays.")
        return render_measurement((saved[1], saved[2]), "floor")
    return None


def cached_frame(capture, source_id, index):
    """Keep recently viewed frames so a click does not trigger another slow 4K seek."""
    cache = st.session_state.setdefault("frame_cache", {})
    if (source_id, index) not in cache:
        while len(cache) >= 6:
            cache.pop(next(iter(cache)))
        cache[source_id, index] = read_frame(capture, index)
    return cache[source_id, index]


def views_floor_panel(capture, count, source_id):
    """Floor footprint from one or more frames that each show the measured reference."""
    key = f"{source_id}_views_floor"
    state = st.session_state.setdefault(key, dict(views={}, epoch=0, last_event=None))
    st.subheader("Measure from views that show the floor reference")
    st.write("Scrub to a frame that shows the whole floor reference and at least one room corner. "
             "Click the four reference corners, then the room corners visible in that frame. "
             "Repeat on other frames until all four room corners are covered. "
             "No tracking is used, so the frames do not have to be close together.")
    st.caption("Click the reference corners in the same physical order in every frame: start at the "
               "marked corner 1 and go around the same way. Number the room corners 1 → 4 around the "
               "perimeter, starting with a long wall. A corner clicked in two frames is averaged and "
               "its disagreement is reported.")
    sides = st.columns(2)
    width_cm = sides[0].number_input("Reference side R1 → R2 (cm)", min_value=0.1, value=21.59,
                                     key=f"{key}_width")
    height_cm = sides[1].number_input("Reference side R2 → R3 (cm)", min_value=0.1, value=27.94,
                                      key=f"{key}_height")
    if max(width_cm, height_cm) < 50:
        st.warning("A reference this small makes room-sized distances unreliable: a simulated 3 × 4 m "
                   "room with a letter sheet gave about 10% median error, against under 1% for a "
                   "1 m taped square. Use the largest floor rectangle you can mark and measure.")
    index = st.slider("Frame", 0, count - 1, key=f"{key}_frame") if count > 1 else 0
    frame = cached_frame(capture, source_id, index)
    h, w = frame.shape[:2]
    view = state["views"].setdefault(index, dict(reference=[], corners={}))
    targets = ("Reference corners", "Room corner 1", "Room corner 2", "Room corner 3", "Room corner 4")
    target = st.radio("Click target", targets, horizontal=True, key=f"{key}_target")
    corner = targets.index(target)

    undo, clear, clear_all = st.columns(3)
    changed = False
    if undo.button("Undo reference corner" if corner == 0 else f"Remove room corner {corner}",
                   key=f"{key}_undo",
                   disabled=not (view["reference"] if corner == 0 else corner in view["corners"])):
        # A fast second click can arrive after the list is already empty.
        if corner == 0 and view["reference"]:
            view["reference"].pop()
        elif corner != 0:
            view["corners"].pop(corner, None)
        changed = True
    if clear.button("Clear this frame", key=f"{key}_clear",
                    disabled=not (view["reference"] or view["corners"])):
        view.update(reference=[], corners={})
        changed = True
    if clear_all.button("Clear all frames", key=f"{key}_clear_all"):
        state["views"] = {}
        changed = True
    if changed:
        state["epoch"] += 1
        st.rerun()

    enabled = corner != 0 or len(view["reference"]) < 4
    token = f"{key}_{index}_{corner}_{state['epoch']}"
    groups = [dict(points=view["reference"], labels=[f"R{i+1}" for i in range(len(view["reference"]))],
                   color="#ffe184", closed=len(view["reference"]) == 4),
              dict(points=[view["corners"][n] for n in sorted(view["corners"])],
                   labels=[f"C{n}" for n in sorted(view["corners"])], color="#58deed", connected=False)]
    st.caption(f"Frame {index} of {count - 1} · {w} × {h} original pixels · "
               "Yellow R: floor reference · Cyan C: room corners")
    event = show_picker(frame, groups, enabled, token, f"{key}_picker")
    xy = click_pixel(event, token, frame.shape)
    if xy is not None and state["last_event"] != event["id"]:
        state["last_event"] = event["id"]
        if corner == 0:
            if len(view["reference"]) < 4 and xy not in view["reference"]:
                view["reference"].append(xy)
        else:
            view["corners"][corner] = xy
        st.rerun()

    state["views"] = {i: v for i, v in state["views"].items() if v["reference"] or v["corners"]}
    if not state["views"]:
        return None
    st.table([{"Frame": i, "Reference corners": f"{len(v['reference'])}/4",
               "Room corners": ", ".join(map(str, sorted(v["corners"]))) or "none"}
              for i, v in sorted(state["views"].items())])
    ready = {i: v for i, v in state["views"].items() if len(v["reference"]) == 4}
    waiting = [i for i, v in state["views"].items() if v["corners"] and len(v["reference"]) != 4]
    if waiting:
        st.info("Finish the four reference corners on frame " + ", ".join(map(str, waiting)) + ".")
    try:
        record = measure_floor_views(ready, width_cm, height_cm)
    except (ValueError, cv2.error) as exc:
        st.info(str(exc))
        return None
    for col, (label, value) in zip(st.columns(3), (
            ("Floor length", length(record["length_cm"])),
            ("Floor width", length(record["width_cm"])),
            ("Floor area", f"{record['area_cm2']/10000:.3f} m²"))):
        col.metric(label, value)
    if not record["rectangular"]:
        st.warning("The four corners do not form a rectangle (angles "
                   + ", ".join(f"{a:.0f}°" for a in record["corner_angles_deg"])
                   + "). Recheck the clicks and the reference order. Volume is withheld.")
    spread = record["cross_view_spread_cm"]
    if spread:
        st.caption("Agreement between frames: " + ", ".join(
            f"corner {k} within {v:.1f} cm" for k, v in spread.items())
            + ". This is an independent check, since each frame is calibrated separately.")
    else:
        st.caption("No corner was clicked in two frames, so there is no cross-frame check. "
                   "Click one shared corner in a second frame to get one.")
    # Only frames that contributed a room corner are part of the record.
    measured = [view["frame"] for view in record["views"]]
    shown = index if index in measured else min(measured, key=lambda i: abs(i - index))
    annotation = annotate_floor_view(cached_frame(capture, source_id, shown), record, shown)
    st.image(annotation, channels="BGR", width="stretch",
             caption=f"Combined footprint drawn back into frame {shown}. "
                     "The lines should follow the wall bases in every measured frame.")
    return record, annotation


def marked_height_panel(capture, count, source_id):
    """Ceiling height from two marks of known height on one vertical edge."""
    key = f"{source_id}_marked_height"
    state = st.session_state.setdefault(key, dict(frame=None, points=[], epoch=0, last_event=None))
    st.subheader("Height from a marked vertical edge")
    st.write("Put two tape marks at measured heights on one vertical edge, such as a room corner "
             "or a door frame that runs from floor to ceiling. In one frame that shows the whole "
             "edge, click the floor point, the lower mark, the upper mark and the ceiling point.")
    marks = st.columns(2)
    lower = marks[0].number_input("Lower mark height above floor (cm)", min_value=1.0, value=100.0,
                                  key=f"{key}_lower")
    upper = marks[1].number_input("Upper mark height above floor (cm)", min_value=2.0, value=200.0,
                                  key=f"{key}_upper")
    index = st.slider("Frame", 0, count - 1, key=f"{key}_frame") if count > 1 else 0
    if state["frame"] != index:
        state.update(frame=index, points=[], epoch=state["epoch"] + 1)
    frame = cached_frame(capture, source_id, index)
    undo, reset = st.columns(2)
    if undo.button("Undo", key=f"{key}_undo", disabled=not state["points"]):
        if state["points"]:
            state["points"].pop()
        state["epoch"] += 1
        st.rerun()
    if reset.button("Reset", key=f"{key}_reset", disabled=not state["points"]):
        state.update(points=[], epoch=state["epoch"] + 1)
        st.rerun()
    token = f"{key}_{index}_{state['epoch']}"
    names = ("F", "1", "2", "C")
    groups = [dict(points=state["points"], labels=list(names[:len(state["points"])]), color="#ff9d6c")]
    st.caption(f"{len(state['points'])}/4 selected · F: floor · 1, 2: marks · C: ceiling")
    event = show_picker(frame, groups, len(state["points"]) < 4, token, f"{key}_picker")
    xy = click_pixel(event, token, frame.shape)
    if xy is not None and state["last_event"] != event["id"]:
        state["last_event"] = event["id"]
        if len(state["points"]) < 4 and xy not in state["points"]:
            state["points"].append(xy)
            st.rerun()
    if len(state["points"]) != 4:
        return None
    try:
        record = height_from_marks(state["points"], (lower, upper))
    except (ValueError, np.linalg.LinAlgError) as exc:
        st.error(str(exc))
        return None
    record["frame"] = index
    st.metric("Room height", length(record["height_cm"]))
    st.caption(f"Clicks lie within {record['off_line_px']:.1f} px of one straight line. "
               "The height follows from the cross-ratio of the four collinear points.")
    annotation = frame.copy()
    points = np.rint(state["points"]).astype(int)
    scale = max(annotation.shape[:2]) / 1000
    cv2.line(annotation, tuple(points[0]), tuple(points[3]), (108, 157, 255), max(2, round(3*scale)), cv2.LINE_AA)
    for point, text in zip(points, ("0", f"{lower:g}", f"{upper:g}", f"{record['height_cm']:.1f} cm")):
        cv2.circle(annotation, tuple(point), round(6*scale), (108, 157, 255), -1, cv2.LINE_AA)
        for color, width in (((15, 15, 15), 5), ((255, 245, 230), 2)):
            cv2.putText(annotation, text, tuple(point + (round(12*scale), 0)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8*scale, color, max(1, round(width*scale)), cv2.LINE_AA)
    return record, annotation


if upload is not None:
    name = upload.name
    data = upload.getvalue()
    source_id = hashlib.sha256(data).hexdigest()
else:
    name, data = local_video.name, local_video
    info = local_video.stat()
    source_id = file_hash(local_video, info.st_mtime_ns, info.st_size)
try:
    with open_video(data, Path(name).suffix) as (capture, count):
        st.caption(f"{name} · {count} indexed frames")
        floor_tab, wall_tab = st.tabs(("Floor plan", "Wall height"))
        with floor_tab:
            entry = st.radio("Floor measurement", ("Reference in view", "Single frame",
                                                        "Advanced multi-frame tracking",
                                                        "Advanced numeric entry"), horizontal=True)
            if entry == "Reference in view":
                floor = views_floor_panel(capture, count, source_id)
            elif entry == "Single frame":
                floor = single_frame_panel(capture, count, source_id)
            elif entry == "Advanced multi-frame tracking":
                floor = visual_floor_panel(capture, count, source_id)
            else:
                floor = plane_panel(capture, count, "floor", source_id)
        with wall_tab:
            if st.radio("Height measurement", ("Marked vertical edge", "Advanced numeric entry"),
                        horizontal=True) == "Marked vertical edge":
                wall = marked_height_panel(capture, count, source_id)
            else:
                wall = plane_panel(capture, count, "wall", source_id)
except (ValueError, cv2.error, OSError) as exc:
    st.error(str(exc))
    example_outputs.part3()
    st.stop()

floor_record, wall_record = floor[0] if floor else None, wall[0] if wall else None
volume = volume_cm3(floor_record, wall_record)
if volume is not None:
    st.metric("Rectangular room volume", f"{volume:,.0f} cm³ · {volume/1_000_000:.3f} m³")
    st.caption("Volume assumes a level ceiling at the measured height.")
if (floor or wall) and st.button("Save measurement results"):
    try:
        now = datetime.now(timezone.utc)
        folder = RESULTS / f"{now:%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
        folder.mkdir(parents=True)
        record = dict(video_name=Path(name).name, video_sha256=source_id, floor=floor_record,
                      wall=wall_record, volume_cm3=volume)
        for result in (floor, wall):
            if result is not None and not cv2.imwrite(str(folder / f"{result[0]['plane']}_annotated.png"), result[1]):
                raise OSError("Could not write an annotated frame.")
        (folder / "measurements.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n",
                                                   encoding="utf-8")
        st.success(f"Saved to results/part3_final/{folder.name}")
    except (OSError, cv2.error) as exc:
        st.error(str(exc))

# Saved example outputs stay visible below the live demo.
example_outputs.part3()
