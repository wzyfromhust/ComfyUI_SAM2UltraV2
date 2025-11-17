"""
SAM2 Ultra V2 - Configuration and Constants

This module contains all constant definitions and configuration mappings
used across SAM2 Ultra V2 nodes.

Author: dz
Date: 2025-11-13
"""

# ============================================================================
# Keypoint Indices
# ============================================================================

# OpenPose upper body keypoint indices (14 key points)
# 0-7: face landmarks, 8/11: hips, 14-17: shoulders and neck
UPPER_BODY_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 14, 15, 16, 17]

# Hip keypoint indices for upper body cut position calculation
RIGHT_HIP_IDX = 8
LEFT_HIP_IDX = 11

# Key face keypoint indices (optimized 14 points with contour coverage)
# Based on OpenPose 70-point face landmark layout:
# - Points 0-16: Jawline contour (left ear to right ear)
# - Points 17-26: Eyebrows (left + right)
# - Points 27-35: Nose
# - Points 36-47: Eyes
# - Points 48-67: Mouth
#
# Optimized selection (14 points):
# Jawline contour (5 points): 0, 4, 8, 12, 16
#   0: left jaw angle (left cheek boundary)
#   4: left jaw mid-point
#   8: chin center
#   12: right jaw mid-point
#   16: right jaw angle (right cheek boundary)
# Eyebrow boundaries (4 points): 17, 21, 22, 26
#   17: left eyebrow inner corner (forehead reference)
#   21: left eyebrow outer corner
#   22: right eyebrow inner corner
#   26: right eyebrow outer corner (forehead reference)
# Core features (5 points): 27, 30, 33, 36, 45
#   27: nose bridge top
#   30: nose tip
#   33: philtrum (between nose and upper lip)
#   36: right eye outer corner
#   45: left eye outer corner
KEY_FACE_INDICES = [0, 4, 8, 12, 16, 17, 21, 22, 26, 27, 30, 33, 36, 45]


# ============================================================================
# SAM2 Model Configuration
# ============================================================================

# Available SAM2 models
SAM2_MODEL_LIST = [
    'sam2_hiera_base_plus.safetensors',
    'sam2_hiera_large.safetensors',
    'sam2_hiera_small.safetensors',
    'sam2_hiera_tiny.safetensors',
    'sam2.1_hiera_base_plus.safetensors',
    'sam2.1_hiera_large.safetensors',
    'sam2.1_hiera_small.safetensors',
    'sam2.1_hiera_tiny.safetensors',
]

# Model name to config file mapping
MODEL_CONFIG_MAPPING = {
    'sam2_hiera_base_plus.safetensors': 'sam2_hiera_b+.yaml',
    'sam2_hiera_large.safetensors': 'sam2_hiera_l.yaml',
    'sam2_hiera_small.safetensors': 'sam2_hiera_s.yaml',
    'sam2_hiera_tiny.safetensors': 'sam2_hiera_t.yaml',
    'sam2.1_hiera_base_plus.safetensors': 'sam2.1_hiera_b+.yaml',
    'sam2.1_hiera_large.safetensors': 'sam2.1_hiera_l.yaml',
    'sam2.1_hiera_small.safetensors': 'sam2.1_hiera_s.yaml',
    'sam2.1_hiera_tiny.safetensors': 'sam2.1_hiera_t.yaml',
}


# ============================================================================
# Default Parameters
# ============================================================================

# Keypoint processing
DEFAULT_CONFIDENCE_THRESHOLD = 0.3
DEFAULT_HIP_MARGIN = 0.05

# Negative point sampling
DEFAULT_NEGATIVE_MARGIN = 0.1
DEFAULT_NEGATIVE_SAMPLE_COUNT = 4

# Detail processing
DEFAULT_DETAIL_ERODE = 6
DEFAULT_DETAIL_DILATE = 6
DEFAULT_BLACK_POINT = 0.01
DEFAULT_WHITE_POINT = 0.99

# Crop
DEFAULT_CROP_FACTOR = 1.5


# ============================================================================
# UI Options
# ============================================================================

# Detail processing methods
DETAIL_METHOD_LIST = ['VITMatte', 'VITMatte(local)', 'PyMatting', 'GuidedFilter']

# Bbox selection modes
BBOX_SELECT_LIST = ['all', 'first', 'by_index']

# Keypoint types
KEYPOINT_TYPES = ['upper_body', 'face', 'hand_left', 'hand_right']


# ============================================================================
# Keypoint Type Mapping (for UI display)
# ============================================================================

def get_keypoint_type_mapping():
    """
    Returns mapping from UI selection string to list of keypoint type names.
    Used by nodes to parse keypoint_types parameter.
    """
    return {
        'upper_body': ['upper_body'],
        'face': ['face'],
        'hand_left': ['hand_left'],
        'hand_right': ['hand_right'],
        'upper_body+face': ['upper_body', 'face'],
        'upper_body+hands': ['upper_body', 'hand_left', 'hand_right'],
        'face+hands': ['face', 'hand_left', 'hand_right'],
        'all': ['upper_body', 'face', 'hand_left', 'hand_right'],
    }
