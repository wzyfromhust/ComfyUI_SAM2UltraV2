#!/usr/bin/env python3
"""
独立测试负样本采样逻辑（不依赖 ComfyUI）

复制 sample_negative_points_ring 函数进行测试
"""

import numpy as np


def sample_negative_points_ring_test(bbox, expanded_bbox, count=4, margin_ratio=0.1,
                                      image_width=None, image_height=None):
    """
    测试版本的负样本采样函数（简化log输出）
    """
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

    if max_gap <= 0:
        return np.array([], dtype=np.float32).reshape(0, 2), []

    # Calculate sampling distance
    negative_distance = max_gap * margin_ratio

    # Sample radius
    sample_rx = bbox_rx + negative_distance
    sample_ry = bbox_ry + negative_distance

    # Sample negative points
    neg_points = []
    discarded_reasons = []

    for i in range(count):
        # Uniform angular distribution
        angle = 2 * np.pi * i / count

        # Sample point on ellipse
        px = bbox_cx + sample_rx * np.cos(angle)
        py = bbox_cy + sample_ry * np.sin(angle)

        # Constraint 1: Point must be OUTSIDE bbox
        point_outside_bbox = (px < bbox_x1 or px > bbox_x2 or py < bbox_y1 or py > bbox_y2)

        # Constraint 2: Point must be INSIDE image
        if image_width is not None and image_height is not None:
            point_inside_image = (0 <= px < image_width and 0 <= py < image_height)
        else:
            point_inside_image = True

        # Only add point if both constraints satisfied
        if point_outside_bbox and point_inside_image:
            neg_points.append([px, py])
        else:
            if not point_outside_bbox:
                discarded_reasons.append(f"Point {i} inside bbox: ({px:.1f}, {py:.1f})")
            elif not point_inside_image:
                discarded_reasons.append(f"Point {i} outside image: ({px:.1f}, {py:.1f})")

    return np.array(neg_points, dtype=np.float32), discarded_reasons


def test_count_parameter():
    """测试 count 参数是否生效"""
    print("=" * 60)
    print("测试 1: count 参数影响")
    print("=" * 60)

    bbox = [100, 100, 200, 200]
    expanded_bbox = [50, 50, 250, 250]
    image_width = 512
    image_height = 512
    margin_ratio = 0.3

    test_counts = [4, 6, 8, 10, 12, 16]

    print(f"Bbox: {bbox} (100x100)")
    print(f"Expanded: {expanded_bbox} (200x200)")
    print(f"Image: {image_width}x{image_height}")
    print(f"Margin ratio: {margin_ratio}")
    print()

    for count in test_counts:
        neg_points, discarded = sample_negative_points_ring_test(
            bbox=bbox,
            expanded_bbox=expanded_bbox,
            count=count,
            margin_ratio=margin_ratio,
            image_width=image_width,
            image_height=image_height
        )

        actual_count = len(neg_points)
        success_rate = (actual_count / count) * 100

        status = "✅" if actual_count == count else "⚠️ "
        print(f"{status} 设置 count={count:2d} -> 实际采样 {actual_count:2d} ({success_rate:5.1f}%)")

        if len(discarded) > 0:
            print(f"     丢弃原因: {discarded[0]}")

    print()


def test_margin_ratio_impact():
    """测试 margin_ratio 对采样的影响"""
    print("=" * 60)
    print("测试 2: margin_ratio 对采样成功率的影响")
    print("=" * 60)

    bbox = [100, 100, 200, 200]
    expanded_bbox = [50, 50, 250, 250]
    image_width = 512
    image_height = 512
    count = 8

    test_margins = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]

    print(f"固定 count={count}")
    print()

    for margin_ratio in test_margins:
        neg_points, discarded = sample_negative_points_ring_test(
            bbox=bbox,
            expanded_bbox=expanded_bbox,
            count=count,
            margin_ratio=margin_ratio,
            image_width=image_width,
            image_height=image_height
        )

        actual_count = len(neg_points)
        success_rate = (actual_count / count) * 100

        status = "✅" if actual_count == count else "⚠️ "
        print(f"{status} margin_ratio={margin_ratio:.1f} -> {actual_count}/{count} ({success_rate:5.1f}%)")

        if margin_ratio == 0.0 and actual_count < count:
            print(f"     问题: margin_ratio=0.0 时，点在bbox边缘，容易被判定为bbox内")
        if len(discarded) > 0 and actual_count < count:
            print(f"     丢弃: {len(discarded)}个点 - {discarded[0]}")

    print()


def test_bbox_near_edge():
    """测试 bbox 靠近图像边缘的情况"""
    print("=" * 60)
    print("测试 3: Bbox 靠近图像边缘")
    print("=" * 60)

    image_width = 512
    image_height = 512
    count = 8
    margin_ratio = 0.3

    test_cases = [
        ("中心位置", [200, 200, 300, 300], [150, 150, 350, 350]),
        ("右下角", [450, 450, 500, 500], [400, 400, 550, 550]),
        ("左上角", [10, 10, 60, 60], [-10, -10, 110, 110]),
        ("右边界", [450, 200, 500, 300], [400, 150, 550, 350]),
    ]

    for name, bbox, expanded_bbox in test_cases:
        neg_points, discarded = sample_negative_points_ring_test(
            bbox=bbox,
            expanded_bbox=expanded_bbox,
            count=count,
            margin_ratio=margin_ratio,
            image_width=image_width,
            image_height=image_height
        )

        actual_count = len(neg_points)
        success_rate = (actual_count / count) * 100

        status = "✅" if actual_count == count else "⚠️ "
        print(f"{status} {name:10s}: {actual_count}/{count} ({success_rate:5.1f}%)")

        if actual_count < count:
            outside_image = sum(1 for reason in discarded if "outside image" in reason)
            inside_bbox = sum(1 for reason in discarded if "inside bbox" in reason)
            print(f"     丢弃: 超出图像{outside_image}个, bbox内{inside_bbox}个")

    print()


def test_crop_factor_impact():
    """测试 crop_factor 对采样的影响"""
    print("=" * 60)
    print("测试 4: crop_factor 对采样成功率的影响")
    print("=" * 60)

    bbox = [200, 200, 300, 300]  # 100x100 bbox
    image_width = 512
    image_height = 512
    count = 8
    margin_ratio = 0.3

    # 不同的 crop_factor
    test_factors = [1.05, 1.2, 1.5, 2.0, 3.0]

    print(f"Bbox: {bbox} (100x100)")
    print(f"固定 count={count}, margin_ratio={margin_ratio}")
    print()

    for crop_factor in test_factors:
        # 计算扩展的 bbox
        bbox_width = bbox[2] - bbox[0]
        bbox_height = bbox[3] - bbox[1]
        expand_w = int(bbox_width * (crop_factor - 1) / 2)
        expand_h = int(bbox_height * (crop_factor - 1) / 2)

        expanded_bbox = [
            bbox[0] - expand_w,
            bbox[1] - expand_h,
            bbox[2] + expand_w,
            bbox[3] + expand_h
        ]

        # 计算 ring 宽度
        ring_width = expand_w

        neg_points, discarded = sample_negative_points_ring_test(
            bbox=bbox,
            expanded_bbox=expanded_bbox,
            count=count,
            margin_ratio=margin_ratio,
            image_width=image_width,
            image_height=image_height
        )

        actual_count = len(neg_points)
        success_rate = (actual_count / count) * 100

        status = "✅" if actual_count == count else "⚠️ "
        print(f"{status} crop_factor={crop_factor:.2f} (ring宽度{ring_width:3d}px) -> {actual_count}/{count} ({success_rate:5.1f}%)")

        if actual_count < count and crop_factor < 1.3:
            print(f"     问题: crop_factor太小，ring区域太窄")

    print()


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("负样本采样参数测试（独立版本）")
    print("=" * 60 + "\n")

    test_count_parameter()
    test_margin_ratio_impact()
    test_bbox_near_edge()
    test_crop_factor_impact()

    print("=" * 60)
    print("🎯 测试总结")
    print("=" * 60)
    print()
    print("结论:")
    print("  1. ✅ count 参数是有效的，会尝试采样指定数量的点")
    print("  2. ⚠️  实际采样数量可能少于 count 的原因:")
    print("     - 采样点落在 bbox 内部（椭圆采样导致）")
    print("     - 采样点超出图像边界（bbox靠近边缘时）")
    print("     - margin_ratio=0.0 时，点在bbox边缘上")
    print()
    print("影响因素:")
    print("  - margin_ratio: 推荐 0.1-0.3")
    print("  - crop_factor: 推荐 >= 1.3 (需要足够的ring区域)")
    print("  - bbox位置: 靠近边缘时会丢弃更多点")
    print()
    print("如果实际采样点数总是少于设置:")
    print("  1. 检查 crop_factor 是否足够大 (>= 1.3)")
    print("  2. 增加 margin_ratio 到 0.2-0.3")
    print("  3. 适当增加 count 数值（如8 -> 12）来补偿")
    print()


if __name__ == "__main__":
    main()
