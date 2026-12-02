"""Spatial support and independently checked floor-only keyframe matching.

Part 3 helper module for the multi-frame tracking mode. It is imported by
floor_registration.py and is not run on its own. To use it, start the web app:

Run:    ./venv/bin/python -m streamlit run app.py
"""

import cv2
import numpy as np

from room_measurement import map_points, tracking_view


def normalized_transform(matrix, shape):
    """Scale the matrix and report its condition in centered image units."""
    h, w = shape[:2]
    scale = float(max(h, w))
    coordinates = np.array([[scale, 0, w / 2], [0, scale, h / 2], [0, 0, 1.]])
    scaled = np.linalg.solve(coordinates, matrix @ coordinates)
    magnitude = np.linalg.norm(scaled)
    if not np.isfinite(magnitude) or magnitude == 0:
        raise ValueError("Composed homography is nonfinite or zero.")
    condition = float(np.linalg.cond(scaled))
    if not np.isfinite(condition) or condition > 1e5:
        raise ValueError(f"Normalized homography is ill-conditioned ({condition:.2g}).")
    return matrix / magnitude, condition


def visible_polygon(points, matrix, shape, front_point):
    """Clip a projected polygon to the view before dividing by homogeneous w."""
    h, w = shape[:2]
    points = np.asarray(points, dtype=float)
    transformed = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    front = np.dot(matrix[2], [*front_point, 1.])
    if abs(front) < 1e-12:
        return None
    transformed *= np.sign(front)
    # Ordered clipping is used for masks only. Measured points are never clipped.
    for coefficients, minimum in (([0, 0, 1], abs(front)*1e-7), ([1, 0, 0], 0),
                                  ([-1, 0, w-1], 0), ([0, 1, 0], 0),
                                  ([0, -1, h-1], 0)):
        if not len(transformed):
            return None
        ratios = transformed @ coefficients - minimum
        output = []
        for a, b, da, db in zip(np.roll(transformed, 1, axis=0), transformed,
                                 np.roll(ratios, 1), ratios):
            if (da >= 0) != (db >= 0):
                output.append(a + da/(da-db) * (b-a))
            if db >= 0:
                output.append(b)
        transformed = np.asarray(output)
    if len(transformed) < 3:
        return None
    return transformed[:, :2] / transformed[:, 2, None]


def floor_features(gray, polygon, excluded=None):
    gray, S = tracking_view(gray)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(map_points(polygon, S)).astype(np.int32)), 255)
    if excluded is not None:
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(map_points(excluded, S)).astype(np.int32)), 0)
    # Improve descriptor repeatability where sun and shadow move over boards.
    balanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    keypoints, descriptors = cv2.SIFT_create(nfeatures=1600, contrastThreshold=0.025).detectAndCompute(
        balanced, mask)
    if descriptors is None or len(descriptors) < 18:
        raise ValueError("Too few distinctive floorboard features in the keyframe region.")
    return map_points([point.pt for point in keypoints], np.linalg.inv(S)), descriptors


def overlap_transform(before, after, *, native_images=None):
    points_a, descriptor_a = before
    points_b, descriptor_b = after
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def ratio_matches(a, b):
        return {best.queryIdx: best.trainIdx for best, other in matcher.knnMatch(a, b, k=2)
                if best.distance < 0.73 * other.distance}

    outward, inward = ratio_matches(descriptor_a, descriptor_b), ratio_matches(descriptor_b, descriptor_a)
    # A SIFT point can yield multiple orientations. Keep at most one
    # match per small location so one dot cannot appear in both splits.
    pairs, cells_a, cells_b = [], set(), set()
    for i, j in outward.items():
        cell_a = tuple(np.rint(points_a[i] / 3).astype(int))
        cell_b = tuple(np.rint(points_b[j] / 3).astype(int))
        if inward.get(j) == i and cell_a not in cells_a and cell_b not in cells_b:
            pairs.append((i, j))
            cells_a.add(cell_a)
            cells_b.add(cell_b)
    if len(pairs) < 18:
        raise ValueError(f"Only {len(pairs)} mutual floorboard matches; need at least 18.")
    pairs = np.array(pairs)[np.random.default_rng(8830).permutation(len(pairs))]
    a, b = points_a[pairs[:, 0]], points_b[pairs[:, 1]]
    if native_images is not None:
        left, right = native_images
        a, b = a.astype(np.float32).reshape(-1, 1, 2), b.astype(np.float32).reshape(-1, 1, 2)
        refined, forward, _ = cv2.calcOpticalFlowPyrLK(
            left, right, a, b.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            maxLevel=0, winSize=(61, 61))
        if refined is None or forward is None:
            raise ValueError("Native-resolution keyframe matches could not be refined.")
        inverse, backward, _ = cv2.calcOpticalFlowPyrLK(
            right, left, refined, a.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            maxLevel=0, winSize=(61, 61))
        if inverse is None or backward is None:
            raise ValueError("Reverse native-resolution keyframe refinement failed.")
        stable = forward.ravel().astype(bool) & backward.ravel().astype(bool)
        stable &= np.linalg.norm((inverse-a).reshape(-1, 2), axis=1) <= 1.5
        a, b = a.reshape(-1, 2)[stable], refined.reshape(-1, 2)[stable]
        if len(a) < 18:
            raise ValueError("Too few keyframe matches passed native forward/backward refinement.")
    cut = int(len(a)*0.7)
    fit = []
    for x, y in ((a, b), (b, a)):
        H, mask = cv2.findHomography(x[:cut], y[:cut], cv2.RANSAC, 2.5)
        if H is None or mask is None or int(mask.sum()) < max(8, int(np.ceil(cut*0.65))):
            raise ValueError("Overlapping floorboards failed the keyframe RANSAC check.")
        fit.append((H, mask.ravel().astype(bool)))
    (forward, inliers), (backward, _) = fit
    errors = np.maximum(np.linalg.norm(map_points(a[cut:], forward)-b[cut:], axis=1),
                        np.linalg.norm(map_points(b[cut:], backward)-a[cut:], axis=1))
    checked = errors <= 2.5
    if checked.sum() < max(5, int(np.ceil(len(checked)*0.65))) or np.sqrt(np.mean(errors[checked]**2)) > 1.8:
        raise ValueError("Independent forward/backward floorboard matches did not agree.")
    support_a = np.vstack((a[:cut][inliers], a[cut:][checked]))
    support_b = np.vstack((b[:cut][inliers], b[cut:][checked]))
    for support in (support_a, support_b):
        hull = cv2.convexHull(support.astype(np.float32))
        if cv2.contourArea(hull) < 700 or np.min(np.ptp(support, axis=0)) < 28:
            raise ValueError("Keyframe matches are clustered in a small floor patch.")
    hull = cv2.convexHull(support_a.astype(np.float32)).reshape(-1, 2)
    moved = map_points(hull, forward).astype(np.float32)
    old_area, new_area = cv2.contourArea(hull, oriented=True), cv2.contourArea(moved, oriented=True)
    if not cv2.isContourConvex(moved) or not 0.15 <= new_area/old_area <= 6:
        raise ValueError("Keyframe homography distorts the supported floor region.")
    closure = map_points(map_points(support_a, forward), backward) - support_a
    if np.percentile(np.linalg.norm(closure, axis=1), 90) > 3:
        raise ValueError("Forward/backward keyframe transforms disagree over the floor patch.")
    return forward, dict(method="direct keyframe", inliers=int(inliers.sum()), matches=cut,
                         rms_px=float(np.sqrt(np.mean(errors[checked]**2))),
                         independent_inliers=int(checked.sum()), independent_matches=len(checked)), a[cut:][checked], b[cut:][checked]
