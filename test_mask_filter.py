"""
Test script for MaskKeepLargestNRegions node
"""

import torch
import numpy as np
from nodes.mask_filter import MaskKeepLargestNRegions


def create_test_mask():
    """Create a test mask with multiple regions of different sizes"""
    mask = np.zeros((512, 512), dtype=np.float32)

    # Region 1: Large circle (area ~7854)
    cv2 = __import__('cv2')
    cv2.circle(mask, (128, 128), 50, 1.0, -1)

    # Region 2: Medium circle (area ~3142)
    cv2.circle(mask, (384, 128), 32, 1.0, -1)

    # Region 3: Small circle (area ~314)
    cv2.circle(mask, (128, 384), 10, 1.0, -1)

    # Region 4: Tiny circle (area ~78)
    cv2.circle(mask, (384, 384), 5, 1.0, -1)

    # Region 5: Another medium circle (area ~1963)
    cv2.circle(mask, (256, 256), 25, 1.0, -1)

    return torch.from_numpy(mask)


def test_keep_largest_n():
    """Test keeping different numbers of largest regions"""
    print("Testing MaskKeepLargestNRegions node...\n")

    node = MaskKeepLargestNRegions()
    test_mask = create_test_mask()

    # Count original regions
    mask_np = test_mask.cpu().numpy()
    mask_uint8 = (mask_np * 255).astype(np.uint8)
    cv2 = __import__('cv2')
    num_labels_orig, _, stats_orig, _ = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
    print(f"Original mask: {num_labels_orig - 1} regions")

    if num_labels_orig > 1:
        areas = stats_orig[1:, cv2.CC_STAT_AREA]
        print(f"Region areas: {sorted(areas, reverse=True)}")

    # Test keeping different numbers of regions
    for n in [1, 2, 3, 5, 10]:
        result = node.filter_mask(test_mask, n)
        filtered_mask = result[0]

        # Count filtered regions
        filtered_np = filtered_mask.cpu().numpy()
        if len(filtered_np.shape) == 3:
            filtered_np = filtered_np[0]
        filtered_uint8 = (filtered_np * 255).astype(np.uint8)
        num_labels_filtered, _, stats_filtered, _ = cv2.connectedComponentsWithStats(
            filtered_uint8, connectivity=8
        )

        actual_kept = num_labels_filtered - 1
        print(f"\nKeep N={n}: Got {actual_kept} regions")

        if num_labels_filtered > 1:
            filtered_areas = stats_filtered[1:, cv2.CC_STAT_AREA]
            print(f"  Kept region areas: {sorted(filtered_areas, reverse=True)}")

    print("\n✓ Test completed successfully!")


if __name__ == "__main__":
    test_keep_largest_n()
