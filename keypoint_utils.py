"""
SAM2 Ultra V2 - Keypoint Utilities

This module contains all keypoint processing functions for SAM2 Ultra V2 nodes:
- Upper body cut position calculation (based on hip keypoints)
- Upper body keypoint parsing (body + face + hands)
- Keypoint filtering by cut line
- Bbox-region keypoint extraction

Author: dz
Date: 2025-11-13
"""

import json
import numpy as np

# Handle imports - support both relative and absolute import
try:
    from ..imagefunc import log
except ImportError:
    try:
        from .imagefunc import log
    except ImportError:
        from imagefunc import log

from .config import UPPER_BODY_INDICES, RIGHT_HIP_IDX, LEFT_HIP_IDX, KEY_FACE_INDICES


# ============================================================================
# Upper Body Processing
# ============================================================================

def compute_upper_body_cut_position(openpose_data, image_height, image_width, hip_margin, confidence_threshold=0.3):
    """
    Calculate upper body cut position based on hip keypoints.

    Args:
        openpose_data: POSE_KEYPOINT dict/list or JSON string
        image_height: Image height in pixels
        image_width: Image width in pixels
        hip_margin: Downward expansion ratio (relative to image height)
        confidence_threshold: Minimum confidence for hip keypoints

    Returns:
        cut_y: Cut position y-coordinate (integer)
        hip_points: [(x, y, confidence, label), ...] list of hip points (for visualization)
    """
    try:
        # Parse JSON string if needed
        if isinstance(openpose_data, str):
            openpose_data = json.loads(openpose_data)

        # Note: Removed automatic list[0] extraction - caller should pass the correct dict for each image
        # This allows proper batch processing where each image gets its corresponding keypoints

        # Get canvas dimensions from data if not provided
        if image_width <= 0:
            image_width = openpose_data.get('canvas_width', 512)
        if image_height <= 0:
            image_height = openpose_data.get('canvas_height', 512)

        hip_points = []
        hip_y_values = []

        people = openpose_data.get('people', [])
        if len(people) == 0:
            log(f"compute_upper_body_cut_position: No people detected, using default cut position (65% of height)", message_type='warning')
            default_cut_y = int(image_height * 0.65)
            return default_cut_y, []

        # Process first person (assume single person in image)
        person = people[0]
        pose_kpts = person.get('pose_keypoints_2d', [])

        if not pose_kpts:
            log(f"compute_upper_body_cut_position: No pose keypoints, using default cut position", message_type='warning')
            default_cut_y = int(image_height * 0.65)
            return default_cut_y, []

        # Extract right hip
        right_hip_idx = RIGHT_HIP_IDX * 3
        if right_hip_idx + 2 < len(pose_kpts):
            x, y, conf = pose_kpts[right_hip_idx], pose_kpts[right_hip_idx+1], pose_kpts[right_hip_idx+2]
            if x > 0 and y > 0 and conf >= confidence_threshold:
                px = int(x * image_width)
                py = int(y * image_height)
                hip_points.append((px, py, conf, 'right_hip'))
                hip_y_values.append(py)

        # Extract left hip
        left_hip_idx = LEFT_HIP_IDX * 3
        if left_hip_idx + 2 < len(pose_kpts):
            x, y, conf = pose_kpts[left_hip_idx], pose_kpts[left_hip_idx+1], pose_kpts[left_hip_idx+2]
            if x > 0 and y > 0 and conf >= confidence_threshold:
                px = int(x * image_width)
                py = int(y * image_height)
                hip_points.append((px, py, conf, 'left_hip'))
                hip_y_values.append(py)

        # Compute cut position
        if len(hip_y_values) == 0:
            # No valid hip points, use default
            log(f"compute_upper_body_cut_position: No valid hip keypoints (confidence < {confidence_threshold}), using default", message_type='warning')
            cut_y = int(image_height * 0.65)
        elif len(hip_y_values) == 1:
            # Only one hip detected
            cut_y = hip_y_values[0]
        else:
            # Both hips detected, use higher position (smaller y value) to be conservative
            cut_y = min(hip_y_values)

        # Add margin (expand downward)
        margin_pixels = int(image_height * hip_margin)
        cut_y = cut_y + margin_pixels

        # Clamp to valid range
        cut_y = max(50, min(cut_y, image_height - 10))  # At least 50px, at most height-10

        log(f"compute_upper_body_cut_position: Detected {len(hip_points)} hip point(s), cut_y={cut_y} (margin={margin_pixels}px)")

        return cut_y, hip_points

    except Exception as e:
        log(f"Error computing cut position: {e}", message_type='error')
        default_cut_y = int(image_height * 0.65)
        return default_cut_y, []


def filter_keypoints_by_cut(point_coords, point_labels, cut_y):
    """
    Filter out keypoints below the cut line.

    Args:
        point_coords: numpy array of shape (N, 2) with (x, y) coordinates
        point_labels: numpy array of shape (N,) with labels
        cut_y: Cut line y-coordinate

    Returns:
        filtered_coords: numpy array
        filtered_labels: numpy array
    """
    if point_coords is None or len(point_coords) == 0:
        return None, None

    # Find points above cut line (y < cut_y)
    valid_mask = point_coords[:, 1] < cut_y

    filtered_coords = point_coords[valid_mask]
    filtered_labels = point_labels[valid_mask]

    if len(filtered_coords) == 0:
        log(f"filter_keypoints_by_cut: All {len(point_coords)} keypoints filtered out (below cut_y={cut_y})", message_type='warning')
        # Return original points anyway
        return point_coords, point_labels

    log(f"filter_keypoints_by_cut: Kept {len(filtered_coords)}/{len(point_coords)} keypoints above cut_y={cut_y}")
    return filtered_coords, filtered_labels


def parse_upper_body_keypoints(openpose_data, canvas_width, canvas_height,
                                keypoint_types=['upper_body', 'face'],
                                confidence_threshold=0.5):
    """
    Parse OpenPose keypoints for upper body segmentation.

    Supports multiple keypoint types:
    - upper_body: 14 body keypoints (shoulders, neck, hips, etc.)
    - face: All 70 face keypoints
    - hand_left: 21 left hand keypoints
    - hand_right: 21 right hand keypoints

    Args:
        openpose_data: POSE_KEYPOINT dict/list or JSON string
        canvas_width: Image width in pixels
        canvas_height: Image height in pixels
        keypoint_types: List of keypoint types to extract
        confidence_threshold: Minimum confidence for keypoints

    Returns:
        point_coords: numpy array of shape (N, 2) with (x, y) coordinates
        point_labels: numpy array of shape (N,) with labels (all 1s for positive)
    """
    try:
        if isinstance(openpose_data, str):
            openpose_data = json.loads(openpose_data)

        # Note: Removed automatic list[0] extraction - caller should pass the correct dict for each image
        # This allows proper batch processing where each image gets its corresponding keypoints

        points = []

        if canvas_width <= 0:
            canvas_width = openpose_data.get('canvas_width', 512)
        if canvas_height <= 0:
            canvas_height = openpose_data.get('canvas_height', 512)

        people = openpose_data.get('people', [])
        for person in people:
            # Extract upper body keypoints
            if 'upper_body' in keypoint_types and 'pose_keypoints_2d' in person:
                pose_kpts = person['pose_keypoints_2d']
                if pose_kpts:
                    for keypoint_idx in UPPER_BODY_INDICES:
                        i = keypoint_idx * 3
                        if i + 2 < len(pose_kpts):
                            x, y, conf = pose_kpts[i], pose_kpts[i+1], pose_kpts[i+2]
                            if x > 0 and y > 0 and conf >= confidence_threshold:
                                px = int(x * canvas_width)
                                py = int(y * canvas_height)
                                points.append([px, py])

            # Extract face keypoints
            if 'face' in keypoint_types and 'face_keypoints_2d' in person:
                face_kpts = person['face_keypoints_2d']
                if face_kpts:
                    for i in range(0, len(face_kpts), 3):
                        x, y, conf = face_kpts[i], face_kpts[i+1], face_kpts[i+2]
                        if x > 0 and y > 0 and conf >= confidence_threshold:
                            px = int(x * canvas_width)
                            py = int(y * canvas_height)
                            points.append([px, py])

            # Extract left hand keypoints
            if 'hand_left' in keypoint_types and 'hand_left_keypoints_2d' in person:
                hand_kpts = person['hand_left_keypoints_2d']
                if hand_kpts:
                    for i in range(0, len(hand_kpts), 3):
                        x, y, conf = hand_kpts[i], hand_kpts[i+1], hand_kpts[i+2]
                        if x > 0 and y > 0 and conf >= confidence_threshold:
                            px = int(x * canvas_width)
                            py = int(y * canvas_height)
                            points.append([px, py])

            # Extract right hand keypoints
            if 'hand_right' in keypoint_types and 'hand_right_keypoints_2d' in person:
                hand_kpts = person['hand_right_keypoints_2d']
                if hand_kpts:
                    for i in range(0, len(hand_kpts), 3):
                        x, y, conf = hand_kpts[i], hand_kpts[i+1], hand_kpts[i+2]
                        if x > 0 and y > 0 and conf >= confidence_threshold:
                            px = int(x * canvas_width)
                            py = int(y * canvas_height)
                            points.append([px, py])

        if len(points) == 0:
            return None, None

        point_coords = np.array(points, dtype=np.float32)
        point_labels = np.ones(len(points), dtype=np.int32)

        return point_coords, point_labels

    except Exception as e:
        log(f"Error parsing upper body keypoints: {e}", message_type='error')
        return None, None


# ============================================================================
# Bbox Region Processing
# ============================================================================

def extract_keypoints_in_bbox(openpose_data, bbox, canvas_width, canvas_height,
                               keypoint_types=['face'],
                               confidence_threshold=0.5):
    """
    Extract positive keypoints within a specific bbox region.

    Used by SAM2 Ultra Crop node to extract keypoints for dual-prompt inference.
    - For face: extracts 14 optimized points covering jawline contour, eyebrows, and core features
    - For hands: extracts all 21 points per hand

    Args:
        openpose_data: POSE_KEYPOINT dict/list or JSON string
        bbox: [x1, y1, x2, y2] in pixel coordinates
        canvas_width: Image width
        canvas_height: Image height
        keypoint_types: List of keypoint types to extract (face, hand_left, hand_right)
        confidence_threshold: Minimum confidence for keypoints

    Returns:
        point_coords: numpy array of shape (N, 2) with (x, y) coordinates (positive points only)
        point_labels: numpy array of shape (N,) with labels (all 1s for positive)
    """
    try:
        if isinstance(openpose_data, str):
            openpose_data = json.loads(openpose_data)

        # Note: Removed automatic list[0] extraction - caller should pass the correct dict for each image
        # This allows proper batch processing where each image gets its corresponding keypoints

        if canvas_width <= 0:
            canvas_width = openpose_data.get('canvas_width', 512)
        if canvas_height <= 0:
            canvas_height = openpose_data.get('canvas_height', 512)

        x1, y1, x2, y2 = bbox
        points = []

        people = openpose_data.get('people', [])
        for person in people:
            # Extract face keypoints (optimized 14 key points with contour coverage)
            if 'face' in keypoint_types and 'face_keypoints_2d' in person:
                face_kpts = person['face_keypoints_2d']
                if face_kpts:
                    for keypoint_idx in KEY_FACE_INDICES:
                        i = keypoint_idx * 3
                        if i + 2 < len(face_kpts):
                            x, y, conf = face_kpts[i], face_kpts[i+1], face_kpts[i+2]
                            if x > 0 and y > 0 and conf >= confidence_threshold:
                                px = int(x * canvas_width)
                                py = int(y * canvas_height)
                                # Check if point is within bbox
                                if x1 <= px <= x2 and y1 <= py <= y2:
                                    points.append([px, py])

            # Extract left hand keypoints (all 21 points for hands)
            if 'hand_left' in keypoint_types and 'hand_left_keypoints_2d' in person:
                hand_kpts = person['hand_left_keypoints_2d']
                if hand_kpts:
                    for i in range(0, len(hand_kpts), 3):
                        x, y, conf = hand_kpts[i], hand_kpts[i+1], hand_kpts[i+2]
                        if x > 0 and y > 0 and conf >= confidence_threshold:
                            px = int(x * canvas_width)
                            py = int(y * canvas_height)
                            if x1 <= px <= x2 and y1 <= py <= y2:
                                points.append([px, py])

            # Extract right hand keypoints (all 21 points for hands)
            if 'hand_right' in keypoint_types and 'hand_right_keypoints_2d' in person:
                hand_kpts = person['hand_right_keypoints_2d']
                if hand_kpts:
                    for i in range(0, len(hand_kpts), 3):
                        x, y, conf = hand_kpts[i], hand_kpts[i+1], hand_kpts[i+2]
                        if x > 0 and y > 0 and conf >= confidence_threshold:
                            px = int(x * canvas_width)
                            py = int(y * canvas_height)
                            if x1 <= px <= x2 and y1 <= py <= y2:
                                points.append([px, py])

        # Return positive points only
        if len(points) == 0:
            return None, None

        point_coords = np.array(points, dtype=np.float32)
        point_labels = np.ones(len(points), dtype=np.int32)

        return point_coords, point_labels

    except Exception as e:
        log(f"Error extracting keypoints in bbox: {e}", message_type='error')
        return None, None
