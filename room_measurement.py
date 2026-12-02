"""Part 3 geometry and plane tracking for room videos.

Holds the floor homography, the reference-in-view floor measurement, the
marked-edge height and the tracking functions. It is imported by
room_measurement_demo.py and is not run on its own. To use it, start the web app:

Run:    ./venv/bin/python -m streamlit run app.py
Tests:  ./venv/bin/python -m unittest -v test_room_measurement test_room_views
"""

from contextlib import contextmanager, nullcontext
from pathlib import Path
import tempfile

import cv2
import numpy as np


RESULTS = Path(__file__).resolve().parent / "results" / "part3_final"


@contextmanager
def open_video(data, suffix):
    """Decode uploaded video through OpenCV without keeping the upload on disk."""
    suffix = suffix.lower()
    if suffix not in (".mp4", ".mov"):
        raise ValueError("Choose an MP4 or MOV video.")
    local = isinstance(data, Path)
    folder = nullcontext(None) if local else tempfile.TemporaryDirectory(prefix="csc8830-room-")
    with folder as directory:
        if local:
            path = data
        else:
            path = Path(directory) / f"upload{suffix}"
            path.write_bytes(data)
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError("OpenCV could not open this video codec or container.")
            ok, frame = capture.read()
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if not ok or frame is None or count < 1:
                raise ValueError("The video has no readable, indexed frames.")
            yield capture, count
        finally:
            capture.release()


def read_frame(capture, index):
    if index < 0 or index >= int(capture.get(cv2.CAP_PROP_FRAME_COUNT)):
        raise ValueError("Frame index is outside the video.")
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok or frame is None:
        raise ValueError(f"Frame {index} cannot be decoded.")
    return frame


def parse_points(text):
    """Read one comma-separated coordinate pair per line."""
    try:
        points = np.array([tuple(float(value) for value in line.split(","))
                           for line in text.splitlines() if line.strip()], dtype=np.float64)
    except ValueError as exc:
        raise ValueError("Enter one x, y coordinate pair per line.") from exc
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Enter one finite x, y coordinate pair per line.")
    return points


def image_points(points, image_shape):
    points = np.asarray(points, dtype=np.float64)
    height, width = image_shape[:2]
    if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
            or np.any(points < 0) or np.any(points >= (width, height))):
        raise ValueError("Pixel coordinates must be finite and inside the selected frame.")
    return points


def map_points(points, matrix):
    xy = np.asarray(points, dtype=np.float64)
    homogeneous = np.column_stack((xy, np.ones(len(xy)))) @ matrix.T
    w = homogeneous[:, 2]
    scale = np.linalg.norm(matrix[2]) * np.linalg.norm(np.column_stack((xy, np.ones(len(xy)))), axis=1)
    if np.any(np.abs(w) <= 1e-10 * scale) or np.any(np.sign(w) != np.sign(w[0])):
        raise ValueError("Points reach or cross the plane's projective horizon.")
    projected = homogeneous[:, :2] / w[:, None]
    if not np.isfinite(projected).all():
        raise ValueError("Projection produced nonfinite coordinates.")
    return projected


def plane_homography(pixels, measured_cm):
    """Fit image-to-plane H using measured centimetres as the world coordinates."""
    pixels, measured_cm = (np.asarray(points, dtype=np.float64)
                           for points in (pixels, measured_cm))
    if (pixels.shape != measured_cm.shape or pixels.ndim != 2 or pixels.shape[1] != 2
            or len(pixels) < 4 or not np.isfinite(pixels).all()
            or not np.isfinite(measured_cm).all()):
        raise ValueError("Provide four or more matching pixel and measured reference points.")
    for points in (pixels, measured_cm):
        hull = cv2.convexHull(points.astype(np.float32))
        spread = np.ptp(points, axis=0)
        if len(np.unique(points, axis=0)) != len(points) or (
                cv2.contourArea(hull) <= 0.01 * max(float(spread.max() ** 2), 1e-12)):
            raise ValueError("Reference points must be distinct and spread across the plane.")
    # Fit centimetres -> pixels so the RANSAC cutoff has the same pixel units
    # for large and small physical references.
    inverse, mask = cv2.findHomography(measured_cm, pixels, cv2.RANSAC, 3.0)
    if inverse is None or mask is None or not np.isfinite(inverse).all():
        raise ValueError("Could not estimate a plane homography.")
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < 4 or inliers.mean() < 0.75 or np.linalg.matrix_rank(inverse) != 3:
        raise ValueError("The plane reference has too few consistent correspondences.")
    error = np.linalg.norm(map_points(measured_cm[inliers], inverse) - pixels[inliers], axis=1)
    return np.linalg.inv(inverse), inliers, float(np.sqrt(np.mean(error**2)))


def floor_dimensions(corners_cm):
    """Estimate a rectangular floor from four consecutive boundary corners."""
    if np.shape(corners_cm) != (4, 2):
        raise ValueError("Enter exactly four floor boundary corners in clockwise or counterclockwise order.")
    corners_cm = np.asarray(corners_cm, dtype=np.float64)
    if not np.isfinite(corners_cm).all():
        raise ValueError("Floor corners must be finite.")
    edges = np.roll(corners_cm, -1, axis=0) - corners_cm
    lengths = np.linalg.norm(edges, axis=1)
    if np.min(lengths) <= 1e-6 or not cv2.isContourConvex(corners_cm.astype(np.float32)):
        raise ValueError("Floor boundary must be a convex quadrilateral in perimeter order.")
    unit = edges / lengths[:, None]
    angles = np.degrees(np.arccos(np.clip(-np.sum(unit * np.roll(unit, 1, axis=0), axis=1), -1, 1)))
    length, width = map(float, (lengths[[0, 2]].mean(), lengths[[1, 3]].mean()))
    opposite = max(abs(lengths[0]-lengths[2])/length, abs(lengths[1]-lengths[3])/width)
    rectangular = bool(np.max(np.abs(angles-90)) <= 10 and opposite <= 0.12)
    area = float(abs(np.dot(corners_cm[:, 0], np.roll(corners_cm[:, 1], -1))
                     - np.dot(corners_cm[:, 1], np.roll(corners_cm[:, 0], -1))) / 2)
    return dict(length_cm=length, width_cm=width, area_cm2=area, rectangular=rectangular,
                edge_lengths_cm=lengths.tolist(), corner_angles_deg=angles.tolist())


def wall_height(points_cm):
    """Return vertical difference in the separately calibrated wall frame."""
    if np.shape(points_cm) != (2, 2):
        raise ValueError("Enter the lower and upper endpoints of one vertical wall edge.")
    points_cm = np.asarray(points_cm, dtype=np.float64)
    horizontal, vertical = np.abs(points_cm[1] - points_cm[0])
    if not np.isfinite([horizontal, vertical]).all() or vertical <= 1e-6 or horizontal > 0.08 * vertical:
        raise ValueError("Wall endpoints must follow the same vertical line in wall coordinates.")
    return float(vertical)


def tracking_view(gray, max_short_edge=720):
    """Return the tracking image and the native-to-working pixel transform."""
    height, width = gray.shape
    ratio = min(1.0, max_short_edge / min(height, width)) if max_short_edge else 1.0
    if ratio == 1:
        return gray, np.eye(3)
    work_width, work_height = round(width * ratio), round(height * ratio)
    sx, sy = work_width / width, work_height / height
    S = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])
    return cv2.resize(gray, (work_width, work_height), interpolation=cv2.INTER_AREA), S


def track_step(previous, current, polygon, *, exclude=None, diagnostics=None, max_short_edge=720):
    """Track at working resolution and validate refined matches in native pixels."""
    first, S = tracking_view(previous, max_short_edge)
    second, _ = tracking_view(current, max_short_edge)
    inverse = np.linalg.inv(S)
    work_polygon = map_points(polygon, S)
    mask = np.zeros(first.shape, np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(work_polygon).astype(np.int32)), 255)
    if exclude is not None:
        excluded = np.clip(np.rint(map_points(exclude, S)), -10**7, 10**7).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(excluded), 0)
    detected = cv2.goodFeaturesToTrack(first, 250, 0.015, 9, mask=mask)
    if diagnostics is not None:
        diagnostics["working_mask"] = mask
        diagnostics["working_shape"] = first.shape
    if detected is None or len(detected) < 8:
        raise ValueError("Too few visible features inside this plane.")
    if diagnostics is not None:
        diagnostics["detected"] = map_points(detected.reshape(-1, 2), inverse)
    next_points, status, _ = cv2.calcOpticalFlowPyrLK(first, second, detected, None)
    if next_points is None or status is None:
        raise ValueError("Optical flow did not return matching points.")
    if first.shape != previous.shape:
        candidates = status.ravel().astype(bool)
        if candidates.sum() < 8:
            raise ValueError("Too few coarse tracks to refine at native resolution.")
        points = map_points(detected[candidates].reshape(-1, 2), inverse).astype(np.float32).reshape(-1, 1, 2)
        seeds = map_points(next_points[candidates].reshape(-1, 2), inverse).astype(np.float32).reshape(-1, 1, 2)
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            previous, current, points, seeds, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, maxLevel=0, winSize=(61, 61))
        if next_points is None or status is None:
            raise ValueError("Native-resolution track refinement failed.")
        back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(
            current, previous, next_points, points.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, maxLevel=0, winSize=(61, 61))
    else:
        points = detected
        back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, next_points, None)
    if back is None or reverse_status is None:
        raise ValueError("Backward optical flow failed.")
    valid = (status.ravel() == 1) & (reverse_status.ravel() == 1)
    valid &= np.linalg.norm((back - points).reshape(-1, 2), axis=1) <= 1.5
    end = next_points.reshape(-1, 2)
    valid &= ((end >= 0) & (end < (current.shape[1], current.shape[0]))).all(axis=1)
    start, end = points.reshape(-1, 2)[valid], end[valid]
    if diagnostics is not None:
        diagnostics.update(start=start, end=end)
    if len(start) < 8:
        raise ValueError("Too few forward/backward-consistent tracks.")
    matrix, inlier_mask = cv2.findHomography(start, end, cv2.RANSAC, 3.0)
    if matrix is None or inlier_mask is None:
        raise ValueError("RANSAC could not match this plane.")
    inliers = inlier_mask.ravel().astype(bool)
    if diagnostics is not None:
        diagnostics["inliers"] = inliers
    if inliers.sum() < 8 or inliers.mean() < 0.65:
        raise ValueError("Plane tracking failed the RANSAC inlier check.")
    area = cv2.contourArea(cv2.convexHull(start[inliers].astype(np.float32)))
    coverage = area * S[0, 0] * S[1, 1] / max(cv2.countNonZero(mask), 1)
    if coverage < 0.10:
        raise ValueError("Inlier features are clustered in one part of the plane.")
    projected = map_points(polygon, matrix)
    before_area = cv2.contourArea(cv2.convexHull(polygon.astype(np.float32)))
    after_area = cv2.contourArea(cv2.convexHull(projected.astype(np.float32)))
    corners = cv2.convexHull(polygon.astype(np.float32)).reshape(-1, 2)
    projected_corners = map_points(corners, matrix).astype(np.float32)
    if (not cv2.isContourConvex(projected_corners)
            or cv2.contourArea(corners, oriented=True) * cv2.contourArea(projected_corners, oriented=True) <= 0):
        raise ValueError("The plane transform reverses or folds its outline.")
    if not 0.45 <= after_area / before_area <= 2.2:
        raise ValueError("The estimated plane changes size abruptly between frames.")
    residual = np.linalg.norm(map_points(start[inliers], matrix) - end[inliers], axis=1)
    rms = float(np.sqrt(np.mean(residual**2)))
    if rms > 1.75:
        raise ValueError(f"Tracking reprojection RMS is too high ({rms:.2f} px).")
    return matrix, dict(inliers=int(inliers.sum()), matches=len(start), rms_px=rms,
                        working_width=first.shape[1], working_height=first.shape[0], inlier_ratio=float(inliers.mean()), coverage=float(coverage))


def track_plane(capture, start, target, polygon, *, allow_backward=False):
    if target < start and not allow_backward:
        raise ValueError("Use a later frame than the reference.")
    step = 1 if target >= start else -1
    frame = read_frame(capture, start)
    previous = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    polygon = image_points(polygon, frame.shape)
    if len(polygon) < 3 or cv2.contourArea(cv2.convexHull(polygon.astype(np.float32))) < 25:
        raise ValueError("Tracking region must cover a visible portion of the selected plane.")
    total = np.eye(3)
    stats = []
    for index in range(start + step, target + step, step):
        if step == 1:
            ok, frame = capture.read()
        else:
            frame = read_frame(capture, index)
            ok = True
        if not ok or frame is None or frame.shape[:2] != previous.shape:
            raise ValueError(f"Cannot track into frame {index}.")
        current = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        try:
            transform, quality = track_step(previous, current, polygon)
            polygon = map_points(polygon, transform)
            total = transform @ total
        except ValueError as exc:
            raise ValueError(f"Tracking stopped at frame {index}. {exc}") from exc
        stats.append(dict(frame=index, **quality))
        previous = current
    return total, stats


def measure_plane(capture, kind, start, target, references, coordinates_cm, boundary, region=None):
    if kind not in ("floor", "wall"):
        raise ValueError("Select floor or wall.")
    source = read_frame(capture, start)
    references = image_points(references, source.shape)
    boundary = image_points(boundary, source.shape)
    H, inliers, fit_rms = plane_homography(references, coordinates_cm)
    # Include reference points in the projection to detect horizon crossings
    # between the reference and the room boundary.
    absolute = map_points(np.vstack((references[inliers], boundary)), H)[-len(boundary):]
    if kind == "floor":
        metrics = floor_dimensions(absolute)
    else:
        metrics = {"height_cm": wall_height(absolute)}
    tracking_region = references[inliers] if region is None else image_points(region, source.shape)
    transform, quality = track_plane(capture, start, target, tracking_region)
    destination = read_frame(capture, target)
    tracked = map_points(np.vstack((references, boundary)), transform)
    image_points(tracked[len(references):], destination.shape)
    projected_refs, projected_boundary = np.split(tracked, [len(references)])
    record = dict(plane=kind, reference_frame=start, display_frame=target,
                  reference_pixels=references.tolist(), reference_coordinates_cm=np.asarray(coordinates_cm).tolist(),
                  reference_inliers=inliers.tolist(), reference_rms_px=fit_rms,
                  boundary_pixels=boundary.tolist(), boundary_coordinates_cm=absolute.tolist(),
                  displayed_reference_pixels=projected_refs.tolist(),
                  displayed_boundary_pixels=projected_boundary.tolist(), tracking=quality,
                  image_to_plane_cm=(H @ np.linalg.inv(transform)).tolist(), **metrics)
    return record, annotate_plane(destination, record)


def annotate_plane(frame, record):
    image = frame.copy()
    references = np.rint(record["displayed_reference_pixels"]).astype(int)
    boundary = np.clip(np.rint(record["displayed_boundary_pixels"]), -10**7, 10**7).astype(int)
    for index, (point, good) in enumerate(zip(references, record["reference_inliers"]), 1):
        color = (50, 215, 255) if good else (60, 70, 255)
        cv2.circle(image, tuple(point), 7, color, 2, cv2.LINE_AA)
        cv2.putText(image, f"R{index}", tuple(point + (8, -8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 2, cv2.LINE_AA)

    if len(references) >= 4:
        hull = cv2.convexHull(references)
        cv2.polylines(image, [hull], True, (50, 215, 255), 2, cv2.LINE_AA)
    floor = record["plane"] == "floor"
    labels = record["edge_lengths_cm"] if floor else [record["height_cm"]]
    for a, b, length in zip(boundary, np.roll(boundary, -1, axis=0), labels):
        visible, start, end = cv2.clipLine((0, 0, image.shape[1], image.shape[0]), tuple(a), tuple(b))
        if not visible:
            continue
        cv2.line(image, start, end, (255, 220, 60), 3, cv2.LINE_AA)
        middle = np.clip((np.array(start)+end)//2, (4, 22), (max(4, image.shape[1]-145), image.shape[0]-5))
        text = f"{length:.1f} cm / {length/100:.3f} m"
        for color, width in (((15, 15, 15), 5), ((255, 245, 230), 1)):
            cv2.putText(image, text, tuple(middle), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, color, width, cv2.LINE_AA)
    return image


def volume_cm3(floor, wall):
    """Only a rectangular footprint with a separately measured height gives volume."""
    if floor and wall and floor["rectangular"]:
        return float(floor["area_cm2"] * wall["height_cm"])
    return None


def paper_calibration(pixels, width_cm, height_cm):
    """Use the actual sheet corners in top-left, top-right, bottom-right, bottom-left order."""
    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.shape != (4, 2) or not cv2.isContourConvex(pixels.astype(np.float32)):
        raise ValueError("Select four paper corners in perimeter order without crossing edges.")
    if not np.isfinite([width_cm, height_cm]).all() or min(width_cm, height_cm) <= 0:
        raise ValueError("Enter positive paper dimensions.")
    coordinates = np.array([[0, 0], [width_cm, 0], [width_cm, height_cm], [0, height_cm]])
    H, inliers, error = plane_homography(pixels, coordinates)
    if not inliers.all():
        raise ValueError("Could not confirm all four paper corners.")
    return H, coordinates, error


def measure_registered_floor(capture, paper_frame, paper, width_cm, height_cm, selections,
                             region=None, registration=None):
    """Register boundary clicks to the confirmed paper frame before measuring."""
    if len(selections) != 4:
        raise ValueError("Select four visible balcony floor corners in perimeter order.")
    source = read_frame(capture, paper_frame)
    paper = image_points(paper, source.shape)
    H, coordinates, error = paper_calibration(paper, width_cm, height_cm)
    region = paper if region is None else image_points(region, source.shape)
    if registration is None:
        from floor_registration import FloorRegistration

        registration = FloorRegistration(paper_frame, region)
    transforms = {paper_frame: np.eye(3)}
    tracking, physical = [], []
    for frame_index, point in selections:
        frame = read_frame(capture, frame_index)
        point = image_points([point], frame.shape)
        if frame_index not in transforms:
            status = registration.resolve(capture, frame_index)
            if status.label != "Registered":
                raise ValueError(f"Could not register frame {frame_index} to paper frame "
                                 f"{paper_frame}. {status.label}. {status.detail}")
            transforms[frame_index] = status.transform
            tracking.extend(dict(destination=frame_index, **step)
                            for step in registration.history(frame_index))
        image_to_floor = H @ np.linalg.inv(transforms[frame_index])
        support = registration.frames[frame_index].region
        physical.append(map_points(np.vstack((support, point)), image_to_floor)[-1])
    physical = np.asarray(physical)
    # Keep the metric calculation in its plane chart; the paper view is
    # only used for the combined annotation.
    registered = map_points(np.vstack((coordinates, physical)), np.linalg.inv(H))[4:]
    dimensions = floor_dimensions(physical)
    record = dict(plane="floor", reference_frame=paper_frame, display_frame=paper_frame,
                  reference_pixels=paper.tolist(), reference_coordinates_cm=coordinates.tolist(),
                  reference_inliers=[True]*4, reference_rms_px=error,
                  boundary_pixels=registered.tolist(), boundary_coordinates_cm=physical.tolist(),
                  displayed_reference_pixels=paper.tolist(), displayed_boundary_pixels=registered.tolist(),
                  selected_boundary_frames=[frame for frame, _ in selections],
                  selected_boundary_pixels=[list(point) for _, point in selections],
                  tracking=tracking,
                  floor_tracking_keyframes={index: polygon.tolist() for index, polygon
                                            in registration.keyframes.items()} if tracking else {},
                  image_to_plane_cm=H.tolist(), **dimensions)
    return record, annotate_plane(source, record), transforms


def click_pixel(event, token, shape):
    """Reject stale component events and validate native pixel coordinates."""
    if not isinstance(event, dict) or event.get("token") != token or not isinstance(event.get("id"), str):
        return None
    xy = [event.get("x"), event.get("y")]
    if any(not isinstance(value, int) or isinstance(value, bool) for value in xy):
        return None
    if not (0 <= xy[0] < shape[1] and 0 <= xy[1] < shape[0]):
        return None
    return xy


# --- Tracking-free measurement: the floor reference is visible in every view ---

def measure_floor_views(views, width_cm, height_cm):
    """Combine room corners clicked in several frames that each show the reference.

    ``views`` maps a frame index to ``dict(reference=[4 pixels], corners={1..4: pixel})``.
    Every view gets its own image-to-floor homography from the same physical
    rectangle, so all corners land in one centimetre frame and no interframe
    tracking is needed. The reference corners must be clicked in the same
    physical order in each view. A corner clicked in two or more views is
    averaged, and the spread between views is an independent consistency check.
    """
    estimates, used = {}, {}
    for frame, view in sorted(views.items()):
        if not view["corners"]:
            continue
        try:
            H, coordinates, error = paper_calibration(view["reference"], width_cm, height_cm)
            labels = sorted(view["corners"])
            pixels = np.array([view["corners"][label] for label in labels], dtype=np.float64)
            # Mapping with the reference detects a corner beyond the horizon.
            mapped = map_points(np.vstack((view["reference"], pixels)), H)[4:]
        except ValueError as exc:
            raise ValueError(f"Frame {frame}: {exc}") from exc
        used[frame] = dict(image_to_plane_cm=H, reference_rms_px=error)
        for label, point in zip(labels, mapped):
            estimates.setdefault(int(label), []).append((frame, point))
    missing = [label for label in (1, 2, 3, 4) if label not in estimates]
    if missing:
        raise ValueError("Room corners still needed: " + ", ".join(map(str, missing)) + ".")
    corners = np.array([np.mean([point for _, point in estimates[label]], axis=0)
                        for label in (1, 2, 3, 4)])
    spread = {label: float(max(np.linalg.norm(point - corners[label-1])
                               for _, point in estimates[label]))
              for label in (1, 2, 3, 4) if len(estimates[label]) > 1}
    try:
        dimensions = floor_dimensions(corners)
    except ValueError as exc:
        hint = (" Check that the reference corners were clicked in the same physical order in every view."
                if len(used) > 1 else "")
        raise ValueError(f"{exc}{hint}") from exc
    record = dict(
        plane="floor", method="reference visible in every view",
        reference_size_cm=[float(width_cm), float(height_cm)],
        boundary_coordinates_cm=corners.tolist(),
        views=[dict(frame=int(frame), reference_pixels=np.asarray(views[frame]["reference"]).tolist(),
                    reference_rms_px=info["reference_rms_px"],
                    corner_pixels={str(k): list(map(float, v)) for k, v in sorted(views[frame]["corners"].items())},
                    corner_coordinates_cm={str(label): point.tolist() for label in sorted(estimates)
                                           for f, point in estimates[label] if f == frame},
                    image_to_plane_cm=info["image_to_plane_cm"].tolist())
               for frame, info in used.items()],
        cross_view_spread_cm={str(k): v for k, v in spread.items()},
        **dimensions)
    return record


def annotate_floor_view(frame, record, index):
    """Draw the combined footprint back into one of the measured views."""
    view = next(v for v in record["views"] if v["frame"] == index)
    image = frame.copy()
    reference = np.rint(view["reference_pixels"]).astype(np.int32)
    cv2.polylines(image, [reference], True, (50, 215, 255), 2, cv2.LINE_AA)
    to_image = np.linalg.inv(np.asarray(view["image_to_plane_cm"]))
    corners = np.asarray(record["boundary_coordinates_cm"])
    h, w = image.shape[:2]
    # Sign of the homogeneous depth for floor points that this view can see.
    visible = (to_image @ [*np.asarray(record["reference_size_cm"]) / 2, 1.])[2]
    scale = max(h, w) / 1000
    for a, b, length in zip(corners, np.roll(corners, -1, axis=0), record["edge_lengths_cm"]):
        # Sample each edge so the part in front of the camera is still drawn
        # when one end lies behind it.
        samples = a + np.linspace(0, 1, 60)[:, None] * (b - a)
        homogeneous = np.column_stack((samples, np.ones(len(samples)))) @ to_image.T
        front = homogeneous[:, 2] * np.sign(visible) > 1e-6 * abs(visible)
        pixels = homogeneous[front, :2] / homogeneous[front, 2:]
        pixels = pixels[(np.abs(pixels) < 20 * max(h, w)).all(axis=1)]
        if len(pixels) < 2:
            continue
        cv2.polylines(image, [np.rint(pixels).astype(np.int32)], False, (255, 220, 60),
                      max(2, round(3 * scale)), cv2.LINE_AA)
        inside = pixels[((pixels >= 0) & (pixels < (w, h))).all(axis=1)]
        if len(inside):
            middle = np.clip(inside[len(inside)//2], (4, 30), (max(4, w - 260*scale), h - 8)).astype(int)
            for color, width in (((15, 15, 15), 5), ((255, 245, 230), 2)):
                cv2.putText(image, f"{length:.1f} cm", tuple(int(v) for v in middle), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8 * scale, color, max(1, round(width * scale)), cv2.LINE_AA)
    return image


def height_from_marks(pixels, heights_cm):
    """Ceiling height along one vertical edge from three marks of known height.

    ``pixels`` holds four clicks on the same wall edge: the floor point, two
    marks at ``heights_cm`` above the floor, and the ceiling point. Collinear
    points keep their cross-ratio under perspective, so three known heights
    fix the 1D projective map h = (a s + b) / (c s + 1) from position s along
    the image line to height, and the fourth click gives the ceiling.
    """
    pixels = np.asarray(pixels, dtype=np.float64)
    known = np.array([0.0, *heights_cm], dtype=np.float64)
    if pixels.shape != (4, 2) or known.shape != (3,) or not np.isfinite(pixels).all():
        raise ValueError("Click the floor point, the two marks and the ceiling point on one wall edge.")
    if not np.isfinite(known).all() or not 0 < known[1] < known[2]:
        raise ValueError("Mark heights must be positive, with the second mark above the first.")
    centre = pixels.mean(axis=0)
    _, _, axes = np.linalg.svd(pixels - centre)
    s = (pixels - centre) @ axes[0]
    off_line = float(np.max(np.abs((pixels - centre) @ axes[1])))
    if s[3] < s[0]:
        s = -s
    if not np.all(np.diff(s) > 1.0):
        raise ValueError("Click the points in order from floor to ceiling, at least a pixel apart.")
    if off_line > 0.02 * (s[3] - s[0]) + 2:
        raise ValueError(f"The four clicks are not on one straight edge ({off_line:.1f} px off the line).")
    # h (c s + 1) = a s + b  ->  a s + b - c s h = h
    system = np.column_stack((s[:3], np.ones(3), -s[:3] * known))
    a, b, c = np.linalg.solve(system, known)
    denominator = c * s + 1
    if np.any(denominator <= 1e-9):
        raise ValueError("The ceiling click lies beyond the vanishing point of this edge.")
    height = float((a * s[3] + b) / denominator[3])
    if not np.isfinite(height) or height <= known[2]:
        raise ValueError("The ceiling point must be above the upper mark.")
    return dict(plane="wall", method="cross-ratio on a marked vertical edge", height_cm=height,
                mark_heights_cm=known[1:].tolist(), edge_pixels=pixels.tolist(), off_line_px=off_line)
