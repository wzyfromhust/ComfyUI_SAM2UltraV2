"""
ComfyUI SAM2 Ultra V2 - Independent Custom Node Package

A fully modular and independent implementation of SAM2 Ultra with:
- High-performance model loading and reuse
- Dual-prompt support (bbox + keypoints)
- Negative point sampling for improved segmentation
- Upper body segmentation with hip-based cutting
- Bbox-based crop segmentation

Author: dz
Date: 2025-11-13
Version: 2.0.0
"""

from .nodes.load_model import LoadSAM2UltraModelV2
from .nodes.upper_body import SAM2UltraUpperBodyV2
from .nodes.crop import SAM2UltraCropV2
from .nodes.mask_filter import MaskKeepLargestNRegions

# Node registration for ComfyUI
NODE_CLASS_MAPPINGS = {
    "SAM2UltraV2: LoadModel": LoadSAM2UltraModelV2,
    "SAM2UltraV2: UpperBody": SAM2UltraUpperBodyV2,
    "SAM2UltraV2: Crop": SAM2UltraCropV2,
    "SAM2UltraV2: MaskKeepLargestN": MaskKeepLargestNRegions,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SAM2UltraV2: LoadModel": "SAM2 Ultra V2: Load Model",
    "SAM2UltraV2: UpperBody": "SAM2 Ultra V2: Upper Body",
    "SAM2UltraV2: Crop": "SAM2 Ultra V2: Crop",
    "SAM2UltraV2: MaskKeepLargestN": "SAM2 Ultra V2: Mask Keep Largest N Regions",
}

__version__ = "2.0.0"
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', '__version__']
