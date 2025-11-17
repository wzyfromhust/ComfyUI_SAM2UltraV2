"""
SAM2 Ultra V2 - Mask Filter Node

Keep largest N connected regions from a mask.

Author: dz
Date: 2025-11-13
"""

import torch
import numpy as np
import cv2


class MaskKeepLargestNRegions:
    """
    Filter mask to keep only the largest N connected regions.

    This node analyzes connected components in a mask and keeps only
    the N largest regions by area, removing all smaller regions.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "n": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 100,
                    "step": 1,
                    "display": "number"
                }),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("filtered_mask",)
    FUNCTION = "filter_mask"
    CATEGORY = "SAM2UltraV2"

    def filter_mask(self, mask, n):
        """
        Keep only the largest N connected regions in the mask.

        Args:
            mask: Input mask tensor (shape: [B, H, W] or [H, W])
            n: Number of largest regions to keep

        Returns:
            Filtered mask tensor with only N largest regions
        """
        # Handle batch dimension
        if len(mask.shape) == 2:
            mask = mask.unsqueeze(0)

        batch_size = mask.shape[0]
        filtered_masks = []

        for i in range(batch_size):
            # Convert to numpy uint8 format for OpenCV
            mask_np = mask[i].cpu().numpy()
            mask_uint8 = (mask_np * 255).astype(np.uint8)

            # Find connected components with statistics
            # Returns: num_labels, labels, stats, centroids
            # stats columns: [x, y, width, height, area]
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                mask_uint8, connectivity=8
            )

            # stats[0] is the background, so we skip it
            # Get areas for all components (excluding background at index 0)
            if num_labels <= 1:
                # No foreground components, return empty mask
                filtered_masks.append(torch.zeros_like(mask[i]))
                continue

            # Get areas excluding background (index 0)
            areas = stats[1:, cv2.CC_STAT_AREA]

            # Get indices of largest N regions (sorted by area, descending)
            # Add 1 to indices because we excluded background
            num_regions_to_keep = min(n, len(areas))
            largest_indices = np.argsort(areas)[::-1][:num_regions_to_keep] + 1

            # Create new mask with only the largest N regions
            filtered_mask = np.zeros_like(mask_uint8)
            for idx in largest_indices:
                filtered_mask[labels == idx] = 255

            # Convert back to torch tensor [0, 1] range
            filtered_mask_tensor = torch.from_numpy(filtered_mask.astype(np.float32) / 255.0)
            filtered_masks.append(filtered_mask_tensor)

        # Stack batch
        result = torch.stack(filtered_masks)

        return (result,)
