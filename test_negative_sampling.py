#!/usr/bin/env python3
"""
测试负样本采样是否受 negative_sample_count 参数影响

验证内容：
1. 设置不同的 count 参数（4, 8, 12）
2. 检查实际采样的点数
3. 分析被丢弃的点的原因
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from sampling import sample_negative_points_ring


def test_count_parameter():
    """测试 count 参数是否生效"""
    print("=" * 60)
    print("测试 1: count 参数影响")
    print("=" * 60)

    # 定义测试场景
    bbox = [100, 100, 200, 200]  # 100x100 bbox
    expanded_bbox = [50, 50, 250, 250]  # 200x200 crop region
    image_width = 512
    image_height = 512
    margin_ratio = 0.1

    test_counts = [4, 8, 12, 16]

    print(f"Bbox: {bbox}")
    print(f"Expanded bbox: {expanded_bbox}")
    print(f"Image size: {image_width} x {image_height}")
    print(f"Margin ratio: {margin_ratio}")
    print()

    for count in test_counts:
        neg_points = sample_negative_points_ring(
            bbox=bbox,
            expanded_bbox=expanded_bbox,
            positive_points=None,
            count=count,
            margin_ratio=margin_ratio,
            image_width=image_width,
            image_height=image_height
        )

        actual_count = len(neg_points)
        success_rate = (actual_count / count) * 100 if count > 0 else 0

        print(f"设置 count={count:2d} -> 实际采样 {actual_count:2d} 个点 (成功率: {success_rate:5.1f}%)")

        if actual_count != count:
            print(f"  ⚠️  丢弃了 {count - actual_count} 个点")
        else:
            print(f"  ✅ 全部采样成功")

    print()


def test_bbox_size_impact():
    """测试 bbox 大小对采样成功率的影响"""
    print("=" * 60)
    print("测试 2: Bbox 大小对采样成功率的影响")
    print("=" * 60)

    image_width = 512
    image_height = 512
    count = 8
    margin_ratio = 0.1

    # 测试不同大小的 bbox
    test_cases = [
        # (bbox_size, crop_factor)
        (50, 2.0),   # 小 bbox，大 crop
        (100, 1.5),  # 中等 bbox，中等 crop
        (200, 1.2),  # 大 bbox，小 crop
        (300, 1.1),  # 很大 bbox，很小 crop
    ]

    for bbox_size, crop_factor in test_cases:
        # 中心化的 bbox
        center = image_width // 2
        half_size = bbox_size // 2
        bbox = [center - half_size, center - half_size, center + half_size, center + half_size]

        # 扩展的 crop region
        expand = int(bbox_size * (crop_factor - 1) / 2)
        expanded_bbox = [
            bbox[0] - expand,
            bbox[1] - expand,
            bbox[2] + expand,
            bbox[3] + expand
        ]

        neg_points = sample_negative_points_ring(
            bbox=bbox,
            expanded_bbox=expanded_bbox,
            positive_points=None,
            count=count,
            margin_ratio=margin_ratio,
            image_width=image_width,
            image_height=image_height
        )

        actual_count = len(neg_points)
        success_rate = (actual_count / count) * 100

        print(f"Bbox {bbox_size}x{bbox_size}, crop_factor={crop_factor:.1f}:")
        print(f"  实际采样: {actual_count}/{count} ({success_rate:5.1f}%)")

        if actual_count < count:
            print(f"  ⚠️  可能原因: bbox太大或crop区域太小，导致采样点落在bbox内")

    print()


def test_margin_ratio_impact():
    """测试 margin_ratio 对采样成功率的影响"""
    print("=" * 60)
    print("测试 3: Margin Ratio 对采样成功率的影响")
    print("=" * 60)

    bbox = [100, 100, 200, 200]
    expanded_bbox = [50, 50, 250, 250]
    image_width = 512
    image_height = 512
    count = 8

    test_margins = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]

    for margin_ratio in test_margins:
        neg_points = sample_negative_points_ring(
            bbox=bbox,
            expanded_bbox=expanded_bbox,
            positive_points=None,
            count=count,
            margin_ratio=margin_ratio,
            image_width=image_width,
            image_height=image_height
        )

        actual_count = len(neg_points)
        success_rate = (actual_count / count) * 100

        print(f"Margin ratio={margin_ratio:.1f}:")
        print(f"  实际采样: {actual_count}/{count} ({success_rate:5.1f}%)")

        if margin_ratio == 0.0 and actual_count < count:
            print(f"  ⚠️  margin_ratio=0.0 时，采样点在bbox边缘，容易被判定为在bbox内")
        elif margin_ratio == 1.0 and actual_count < count:
            print(f"  ⚠️  margin_ratio=1.0 时，采样点在crop边缘，可能超出图像范围")

    print()


def test_visualize_sampling():
    """可视化采样点分布（文本输出）"""
    print("=" * 60)
    print("测试 4: 采样点分布可视化（简化版）")
    print("=" * 60)

    bbox = [100, 100, 200, 200]
    expanded_bbox = [50, 50, 250, 250]
    image_width = 512
    image_height = 512

    print(f"Bbox: {bbox}")
    print(f"Crop: {expanded_bbox}")
    print()

    for count in [4, 8]:
        neg_points = sample_negative_points_ring(
            bbox=bbox,
            expanded_bbox=expanded_bbox,
            positive_points=None,
            count=count,
            margin_ratio=0.3,
            image_width=image_width,
            image_height=image_height
        )

        print(f"Count={count}, 实际采样={len(neg_points)}:")

        if len(neg_points) > 0:
            for i, point in enumerate(neg_points):
                px, py = point
                # 判断点的位置
                in_bbox = (bbox[0] <= px <= bbox[2] and bbox[1] <= py <= bbox[3])
                in_crop = (expanded_bbox[0] <= px <= expanded_bbox[2] and expanded_bbox[1] <= py <= expanded_bbox[3])

                status = "✅" if (not in_bbox and in_crop) else "❌"
                print(f"  Point {i}: ({px:6.1f}, {py:6.1f}) {status}")

        print()


def test_edge_case():
    """测试边界情况"""
    print("=" * 60)
    print("测试 5: 边界情况")
    print("=" * 60)

    # 情况1: Bbox 接近图像边缘
    print("情况1: Bbox 接近图像边缘")
    bbox = [450, 450, 500, 500]  # 右下角
    expanded_bbox = [400, 400, 550, 550]  # 扩展会超出图像
    image_width = 512
    image_height = 512

    neg_points = sample_negative_points_ring(
        bbox=bbox,
        expanded_bbox=expanded_bbox,
        positive_points=None,
        count=8,
        margin_ratio=0.5,
        image_width=image_width,
        image_height=image_height
    )

    print(f"  设置 count=8, 实际采样={len(neg_points)}")
    print(f"  原因: 部分采样点会超出图像边界 (512x512)")
    print()

    # 情况2: Crop 区域几乎等于 bbox
    print("情况2: Crop 区域几乎等于 Bbox (crop_factor=1.05)")
    bbox = [100, 100, 200, 200]
    expanded_bbox = [95, 95, 205, 205]  # 只扩展5像素
    image_width = 512
    image_height = 512

    neg_points = sample_negative_points_ring(
        bbox=bbox,
        expanded_bbox=expanded_bbox,
        positive_points=None,
        count=8,
        margin_ratio=0.5,
        image_width=image_width,
        image_height=image_height
    )

    print(f"  设置 count=8, 实际采样={len(neg_points)}")
    print(f"  原因: Ring 区域太窄，采样点容易落在 bbox 内")
    print()


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("负样本采样参数测试")
    print("=" * 60 + "\n")

    test_count_parameter()
    test_bbox_size_impact()
    test_margin_ratio_impact()
    test_visualize_sampling()
    test_edge_case()

    print("=" * 60)
    print("测试总结")
    print("=" * 60)
    print()
    print("结论:")
    print("  1. count 参数是有效的，函数确实会尝试采样指定数量的点")
    print("  2. 实际采样数量可能少于 count，原因:")
    print("     - 采样点落在 bbox 内部（被过滤）")
    print("     - 采样点超出图像边界（被过滤）")
    print("  3. 影响因素:")
    print("     - Bbox 大小")
    print("     - Crop factor (扩展倍数)")
    print("     - Margin ratio (采样位置)")
    print("     - 图像尺寸")
    print()
    print("建议:")
    print("  - 使用中等的 margin_ratio (0.1-0.3)")
    print("  - 确保 crop_factor >= 1.3 (留出足够的 ring 区域)")
    print("  - 如果需要更多负样本点，可以增加 count 到 12-16")
    print()


if __name__ == "__main__":
    main()
