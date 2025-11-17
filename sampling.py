"""
SAM2 Ultra V2 - Negative Point Sampling

This module contains negative point sampling logic for SAM2 dual-prompt inference.

The key innovation is ring-region sampling:
- Sample negative points in the annular region between bbox and expanded crop region
- Helps SAM2 distinguish between foreground (inside bbox) and background (outside bbox)
- Particularly useful for head segmentation to avoid hair-only or skin-only results

Author: dz
Date: 2025-11-13
"""

import numpy as np

# Handle imports - support both relative and absolute import
try:
    from ..imagefunc import log
except ImportError:
    try:
        from .imagefunc import log
    except ImportError:
        from imagefunc import log


def sample_negative_points_ring(bbox, expanded_bbox, positive_points, count=4, margin_ratio=0.1,
                                 image_width=None, image_height=None):
    """
    Sample negative points in the ring region between bbox and expanded_bbox.

    FIXED SAMPLING STRATEGY:
    1. Calculate gaps on all 4 edges between bbox and crop region
    2. Use the MAXIMUM gap as the baseline distance
    3. margin_ratio (0.0-1.0) determines position in this gap:
       - 0.0 = right at bbox edge (closest to foreground)
       - 1.0 = at crop edge (farthest from foreground)
       - 0.3 = 30% of the way from bbox to crop edge
    4. Sample points uniformly around bbox at this distance
    5. STRICT CONSTRAINTS:
       - Negative points MUST be outside bbox
       - Negative points MUST be inside image boundaries
       - Points violating either constraint are discarded

    This helps SAM2 understand:
    - Positive region (inside bbox): foreground (e.g., head with hair + skin)
    - Negative region (ring): background to exclude

    Args:
        bbox: [x1, y1, x2, y2] inner bbox in original image coordinates
        expanded_bbox: [x1, y1, x2, y2] outer bbox (crop region) in original image coordinates
        positive_points: numpy array of shape (N, 2) with positive keypoints (unused)
        count: Number of negative points to attempt sampling
        margin_ratio: Position ratio in the ring region (0.0=bbox edge, 1.0=crop edge)
        image_width: Image width in pixels (required for boundary checking)
        image_height: Image height in pixels (required for boundary checking)

    Returns:
        negative_points: numpy array of shape (M, 2) where M <= count
                        (some points may be discarded if outside image)
    """
    try:
        # Parse bbox coordinates
        bbox_x1, bbox_y1, bbox_x2, bbox_y2 = bbox
        bbox_cx = (bbox_x1 + bbox_x2) / 2
        bbox_cy = (bbox_y1 + bbox_y2) / 2
        bbox_rx = (bbox_x2 - bbox_x1) / 2
        bbox_ry = (bbox_y2 - bbox_y1) / 2

        # Parse crop coordinates
        crop_x1, crop_y1, crop_x2, crop_y2 = expanded_bbox

        # Calculate gaps on all 4 edges
        gap_left = bbox_x1 - crop_x1
        gap_right = crop_x2 - bbox_x2
        gap_top = bbox_y1 - crop_y1
        gap_bottom = crop_y2 - bbox_y2

        # Use maximum gap as baseline
        max_gap = max(gap_left, gap_right, gap_top, gap_bottom)

        # If max_gap <= 0, crop region is smaller than bbox (invalid), fallback
        if max_gap <= 0:
            log(f"sample_negative_points_ring: Invalid crop region (max_gap={max_gap:.1f}), "
                f"crop should be larger than bbox", message_type='warning')
            return np.array([], dtype=np.float32).reshape(0, 2)

        # Calculate sampling distance from bbox edge based on margin_ratio
        # margin_ratio = 0.0 -> right at bbox edge
        # margin_ratio = 1.0 -> at max_gap distance (near crop edge)
        negative_distance = max_gap * margin_ratio

        # Sample radius (expand bbox by negative_distance)
        sample_rx = bbox_rx + negative_distance
        sample_ry = bbox_ry + negative_distance

        # Sample negative points
        neg_points = []

        for i in range(count):
            # Uniform angular distribution
            angle = 2 * np.pi * i / count

            # Sample point on ellipse around bbox center
            px = bbox_cx + sample_rx * np.cos(angle)
            py = bbox_cy + sample_ry * np.sin(angle)

            # Constraint 1: Point must be OUTSIDE bbox (strict)
            point_outside_bbox = (px < bbox_x1 or px > bbox_x2 or py < bbox_y1 or py > bbox_y2)

            # Constraint 2: Point must be INSIDE image (if dimensions provided)
            if image_width is not None and image_height is not None:
                point_inside_image = (0 <= px < image_width and 0 <= py < image_height)
            else:
                # If no image dimensions, assume infinite bounds (not recommended)
                point_inside_image = True

            # Only add point if both constraints satisfied
            if point_outside_bbox and point_inside_image:
                neg_points.append([px, py])
            else:
                # Log why point was discarded
                if not point_outside_bbox:
                    log(f"sample_negative_points_ring: Discarded point {i} (inside bbox): "
                        f"({px:.1f}, {py:.1f})", message_type='debug')
                elif not point_inside_image:
                    log(f"sample_negative_points_ring: Discarded point {i} (outside image): "
                        f"({px:.1f}, {py:.1f})", message_type='debug')

        # Log summary
        log(f"sample_negative_points_ring: Sampled {len(neg_points)}/{count} valid negative points "
            f"(max_gap={max_gap:.1f}px, margin_ratio={margin_ratio:.2f}, distance={negative_distance:.1f}px)")

        if len(neg_points) == 0:
            log(f"sample_negative_points_ring: WARNING - No valid negative points sampled!",
                message_type='warning')
            return np.array([], dtype=np.float32).reshape(0, 2)

        return np.array(neg_points, dtype=np.float32)

    except Exception as e:
        log(f"Error sampling negative points: {e}", message_type='error')
        # Return empty array on error (safer than returning potentially invalid points)
        return np.array([], dtype=np.float32).reshape(0, 2)
