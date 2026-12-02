"""Cached floor homographies, with overlap checks at confirmed keyframes.

Part 3 helper module for the multi-frame tracking mode. It is imported by
room_measurement_demo.py and is not run on its own. To use it, start the web app:

Run:    ./venv/bin/python -m streamlit run app.py
Tests:  ./venv/bin/python -m unittest -v test_floor_registration
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from floor_overlap import floor_features, normalized_transform, overlap_transform, visible_polygon
from room_measurement import image_points, map_points, read_frame, track_step

REGISTERED = "Registered"
UNCERTAIN = "Registration uncertain"
FAILED = "Registration failed"


@dataclass
class FrameRegistration:
    label: str
    detail: str
    transform: np.ndarray | None = None
    region: np.ndarray | None = None
    quality: dict | None = None
    parent: int | None = None
    paper_mask: np.ndarray | None = None


class FloorRegistration:
    version = 2

    def __init__(self, anchor, region, *, paper=None):
        self.anchor = anchor
        self.paper = paper
        self.keyframes = {anchor: np.asarray(region, dtype=np.float64)}
        self.frames = {anchor: FrameRegistration(REGISTERED, "Paper reference frame.", np.eye(3),
                                                 self.keyframes[anchor], paper_mask=paper)}
        self.failures = {}
        self.features = {}

    def cached_failure(self, target):
        candidates = [(abs(target - index), status) for (index, direction), status in self.failures.items()
                      if (target - index) * direction > 0]
        return min(candidates, key=lambda entry: entry[0])[1] if candidates else None

    def _features(self, capture, index):
        if index not in self.features:
            frame = cv2.cvtColor(read_frame(capture, index), cv2.COLOR_BGR2GRAY)
            self.features[index] = floor_features(frame, self.keyframes[index], self.frames[index].paper_mask)
        return self.features[index]

    def add_keyframe(self, capture, index, region):
        gray = cv2.cvtColor(read_frame(capture, index), cv2.COLOR_BGR2GRAY)
        region = image_points(region, gray.shape)
        polygon = region.astype(np.float32)
        if len(region) != 4 or not cv2.isContourConvex(polygon) or cv2.contourArea(polygon) < 25:
            raise ValueError("Select four corners around a convex region of visible floor.")

        sequential = self.resolve(capture, index)
        direct = []
        explanations = []
        paper_mask = sequential.paper_mask if sequential.label == REGISTERED else None
        # Choose only confirmed keyframes with a path toward the paper; a
        # downstream keyframe would create a cycle when replacing this node.
        def depends_on(candidate):
            while candidate is not None:
                if candidate == index:
                    return True
                candidate = self.frames[candidate].parent
            return False

        sources = sorted((i for i in self.keyframes if i in self.frames
                          and abs(i - self.anchor) < abs(index - self.anchor)
                          and not depends_on(i)), key=lambda i: abs(i - index))
        if index != self.anchor:
            try:
                target_features = floor_features(gray, region, paper_mask)
            except ValueError as exc:
                sources = []
                explanations.append(str(exc))
            for source in sources[:4]:
                try:
                    original = None
                    if min(gray.shape) > 720:
                        source_gray = cv2.cvtColor(read_frame(capture, source), cv2.COLOR_BGR2GRAY)
                        original = (source_gray, gray)
                    local, quality, independent_a, independent_b = overlap_transform(
                        self._features(capture, source), target_features, native_images=original)
                    # Verify the new region has a coherent inverse chart,
                    # even where it extends past the overlap support.
                    map_points(np.vstack((independent_b, region)), np.linalg.inv(local))
                    before = self.frames[source]
                    total, condition = normalized_transform(local @ before.transform, gray.shape)
                    quality.update(frame=index, source_frame=source, normalized_condition=condition)
                    if sequential.label == REGISTERED:
                        indirect = sequential.transform @ np.linalg.inv(before.transform)
                        try:
                            predicted = map_points(independent_a, indirect)
                            quality["indirect_check_rms_px"] = float(np.sqrt(np.mean(
                                np.linalg.norm(predicted - independent_b, axis=1)**2)))
                        except ValueError:
                            quality["indirect_check_rms_px"] = None
                    direct.append((source, total, quality))
                except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                    explanations.append(f"{source} → {index}: {exc}")

        if direct:
            source, total, quality = min(direct, key=lambda item: item[2]["rms_px"])
            status = FrameRegistration(
                REGISTERED, f"Direct keyframe {source} → {index}, "
                f"{quality['independent_inliers']}/{quality['independent_matches']} independent "
                f"matches, {quality['rms_px']:.2f} px RMS.",
                total, region, quality, source, paper_mask)
        elif sequential.label == REGISTERED:
            status = sequential
            status.region = region
        else:
            failure = explanations[0] if explanations else "No earlier overlapping floor keyframe."
            raise ValueError(f"Frame {index} could not be tied to the calibrated floor. "
                             f"{sequential.detail} Direct overlap: {failure}")

        self.keyframes[index] = region
        self.features.pop(index, None)
        self.frames[index] = status
        # Preserve raw selections and the route to this keyframe. Refreshed
        # masks and improved transforms invalidate their dependent frames.
        children = {}
        for i, frame in self.frames.items():
            children.setdefault(frame.parent, []).append(i)
        affected, pending = {index}, [index]
        while pending:
            child = pending.pop()
            for i in children.get(child, ()):
                if i not in affected:
                    affected.add(i)
                    pending.append(i)
        for i in affected - {index}:
            self.frames.pop(i)
            self.features.pop(i, None)
        self.failures = {edge: value for edge, value in self.failures.items() if edge[0] not in affected}
        return status

    def resolve(self, capture, target):
        if target in self.frames:
            return self.frames[target]
        # Prefer the closest cached node on either side whose forward link
        # has not already failed. Direct keyframes can leave an untracked gap.
        candidates = sorted(self.frames, key=lambda i: abs(i - target))
        for index in candidates:
            direction = 1 if target > index else -1
            if not any(step == direction and 0 <= (i-index)*direction < (target-index)*direction
                       for i, step in self.failures):
                break
        else:
            return self.cached_failure(target) or FrameRegistration(FAILED, "No registered floor path.")
        try:
            previous = cv2.cvtColor(read_frame(capture, index), cv2.COLOR_BGR2GRAY)
        except (ValueError, cv2.error) as exc:
            return FrameRegistration(FAILED, f"Frame {index}: {exc}")
        while index != target:
            neighbor = index + direction
            prior = self.frames[index]
            try:
                if direction == 1:
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        raise ValueError("Frame could not be decoded.")
                else:
                    frame = read_frame(capture, neighbor)
                current = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if previous.shape != current.shape:
                    raise ValueError("Frame size changed inside the tracking chain.")
                local, quality = track_step(previous, current, prior.region, exclude=prior.paper_mask)
                moved = visible_polygon(prior.region, local, current.shape, prior.region.mean(axis=0))
                if moved is None or cv2.contourArea(moved.astype(np.float32)) < 64:
                    raise ValueError("The supported floor region leaves the image.")
                weak = (quality["inliers"] < 12 or quality["inlier_ratio"] < .72
                        or quality["rms_px"] > 1.15 or quality["coverage"] < .15)
                streak = (prior.quality or {}).get("weak_links", 0)
                quality.update(frame=neighbor, source_frame=index, weak_links=streak+1 if weak else 0,
                               method="adjacent")
                if quality["weak_links"] >= 3:
                    result = FrameRegistration(UNCERTAIN, f"Frames {index} → {neighbor}: "
                                               f"three low-support links. Last reliable frame: {index}.")
                    self.failures[index, direction] = result
                    return result
                total, condition = normalized_transform(local @ prior.transform, current.shape)
                quality["normalized_condition"] = condition
                # Verify the currently supported plane, rather than extrapolating
                # the original paper or anchor mask into a distant view.
                map_points(moved, np.linalg.inv(total))
                paper_mask = (visible_polygon(prior.paper_mask, local, current.shape, prior.region.mean(axis=0))
                              if prior.paper_mask is not None else None)
                self.frames[neighbor] = FrameRegistration(
                    REGISTERED, f"{quality['inliers']}/{quality['matches']} inliers, "
                    f"{quality['rms_px']:.2f} px RMS on frames {index} → {neighbor}.",
                    total, self.keyframes.get(neighbor, moved), quality, index, paper_mask)
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                result = FrameRegistration(FAILED, f"Frames {index} → {neighbor}. {exc} "
                                           f"Last reliable frame: {index}. "
                                           "Confirm an overlapping floor keyframe.")
                self.failures[index, direction] = result
                return result
            previous = current
            index = neighbor
        return self.frames[target]

    def history(self, target):
        history = []
        while target != self.anchor:
            status = self.frames[target]
            history.append(status.quality)
            target = status.parent
        return history[::-1]
