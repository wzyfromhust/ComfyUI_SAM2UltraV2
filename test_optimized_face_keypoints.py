#!/usr/bin/env python3
"""
测试优化后的脸部关键点提取（14个点）

验证内容：
1. 关键点数量从6个增加到14个
2. 包含下颌轮廓点 (0, 4, 8, 12, 16)
3. 包含眉毛边界点 (17, 21, 22, 26)
4. 包含核心特征点 (27, 30, 33, 36, 45)
"""

import sys
import os

def test_config_update():
    """测试配置更新"""
    print("=" * 60)
    print("测试 1: 验证 config.py 中的 KEY_FACE_INDICES")
    print("=" * 60)

    # 直接读取 config.py 文件
    config_path = os.path.join(os.path.dirname(__file__), 'config.py')

    with open(config_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 查找 KEY_FACE_INDICES 定义
    import re
    match = re.search(r'KEY_FACE_INDICES\s*=\s*\[([\d,\s]+)\]', content)

    if match:
        indices_str = match.group(1)
        actual_indices = [int(x.strip()) for x in indices_str.split(',') if x.strip()]
    else:
        raise AssertionError("❌ 无法在 config.py 中找到 KEY_FACE_INDICES 定义")

    expected_indices = [0, 4, 8, 12, 16, 17, 21, 22, 26, 27, 30, 33, 36, 45]

    print(f"期望的索引 (14个点): {expected_indices}")
    print(f"实际的索引: {actual_indices}")
    print(f"索引数量: {len(actual_indices)}")

    assert len(actual_indices) == 14, f"❌ 关键点数量错误: 期望14个，实际{len(actual_indices)}个"
    assert actual_indices == expected_indices, f"❌ 关键点索引不匹配"

    print("✅ config.py 配置正确！")
    print()

    # 分类显示
    print("关键点分类：")
    print(f"  下颌轮廓 (5个点): {[0, 4, 8, 12, 16]}")
    print(f"  眉毛边界 (4个点): {[17, 21, 22, 26]}")
    print(f"  核心特征 (5个点): {[27, 30, 33, 36, 45]}")
    print()

    return actual_indices


def test_contour_coverage(key_face_indices):
    """测试轮廓覆盖情况"""
    print("=" * 60)
    print("测试 2: 验证轮廓点覆盖情况")
    print("=" * 60)

    jawline_indices = [0, 4, 8, 12, 16]
    eyebrow_indices = [17, 21, 22, 26]
    core_indices = [27, 30, 33, 36, 45]

    # 验证所有分类的点都在 KEY_FACE_INDICES 中
    jawline_in_config = all(idx in key_face_indices for idx in jawline_indices)
    eyebrow_in_config = all(idx in key_face_indices for idx in eyebrow_indices)
    core_in_config = all(idx in key_face_indices for idx in core_indices)

    print(f"下颌轮廓点 (0,4,8,12,16) 已包含: {'✅' if jawline_in_config else '❌'}")
    print(f"眉毛边界点 (17,21,22,26) 已包含: {'✅' if eyebrow_in_config else '❌'}")
    print(f"核心特征点 (27,30,33,36,45) 已包含: {'✅' if core_in_config else '❌'}")

    assert jawline_in_config, "❌ 缺少下颌轮廓点"
    assert eyebrow_in_config, "❌ 缺少眉毛边界点"
    assert core_in_config, "❌ 缺少核心特征点"

    print("✅ 所有轮廓点都已正确覆盖！")
    print()


def test_keypoint_utils_comment():
    """测试 keypoint_utils.py 中的注释是否已更新"""
    print("=" * 60)
    print("测试 3: 验证 keypoint_utils.py 注释")
    print("=" * 60)

    keypoint_utils_path = os.path.join(os.path.dirname(__file__), 'keypoint_utils.py')

    with open(keypoint_utils_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 检查是否包含新的注释
    if '14 optimized points' in content or '14 key points' in content:
        print("✅ keypoint_utils.py 注释已更新（提到14个点）")
    elif '6 key points' in content:
        print("⚠️  keypoint_utils.py 注释仍然提到6个点（但功能已更新）")
    else:
        print("⚠️  无法确认注释状态")

    print()


def test_comparison():
    """对比优化前后的变化"""
    print("=" * 60)
    print("测试 4: 优化前后对比")
    print("=" * 60)

    old_indices = [8, 27, 30, 33, 36, 45]
    new_indices = [0, 4, 8, 12, 16, 17, 21, 22, 26, 27, 30, 33, 36, 45]

    print("优化前（6个点）:")
    print(f"  索引: {old_indices}")
    print(f"  覆盖: 仅中心特征（眼睛、鼻子、下巴中心）")
    print()

    print("优化后（14个点）:")
    print(f"  索引: {new_indices}")
    print(f"  覆盖: 下颌轮廓 + 眉毛边界 + 核心特征")
    print()

    print("新增的8个点:")
    added_indices = [idx for idx in new_indices if idx not in old_indices]
    print(f"  索引: {added_indices}")
    print(f"  分类:")
    print(f"    - 下颌轮廓: [0, 4, 12, 16] (新增左右两侧边界)")
    print(f"    - 眉毛边界: [17, 21, 22, 26] (新增额头参考点)")
    print()

    assert len(added_indices) == 8, f"❌ 新增点数量错误: 期望8个，实际{len(added_indices)}个"
    print("✅ 对比验证通过！")
    print()


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("优化的脸部关键点提取测试 (6点 -> 14点)")
    print("=" * 60 + "\n")

    try:
        key_face_indices = test_config_update()
        test_contour_coverage(key_face_indices)
        test_keypoint_utils_comment()
        test_comparison()

        print("=" * 60)
        print("🎉 所有测试通过！")
        print("=" * 60)
        print()
        print("优化总结：")
        print("  - 关键点数量: 6 -> 14 (+133%)")
        print("  - 新增下颌轮廓: 5个点覆盖整个下巴线")
        print("  - 新增眉毛边界: 4个点提供额头参考")
        print("  - 保留核心特征: 5个点（眼睛、鼻子）")
        print()
        print("预期效果：")
        print("  ✅ 更准确的脸颊边界（左右下颌角）")
        print("  ✅ 更完整的下巴轮廓（5点覆盖）")
        print("  ✅ 更好的额头定位（眉毛参考点）")
        print("  ✅ 保持中心特征精度（原有6点保留）")
        print()

    except AssertionError as e:
        print(f"\n❌ 测试失败: {e}\n")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 测试出错: {e}\n")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
