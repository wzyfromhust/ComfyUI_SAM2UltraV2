# Batch Keypoints Fix - 修复说明

## 问题描述

在使用 `Load Image Batch From Dir (Inspire)` 节点加载整个文件夹的图像时，所有 keypoints 相关节点存在严重的 batch 处理问题：

- **现象**: Batch 中的所有图像都使用第 1 张图的 keypoints
- **影响**: 第 2-N 张图像的分割结果完全错误
- **根本原因**: 代码在两个层面存在问题
  1. `keypoint_utils.py` 函数强制提取 `list[0]`
  2. 节点调用时未按 `index` 索引 `pose_keypoint`

## 数据流分析

### Load Image Batch From Dir (Inspire)
```python
输出: IMAGE tensor, shape = [N, H, W, C]
示例: 5张图 -> torch.Size([5, 512, 512, 3])
```

### DWPose Preprocessor
```python
输出: POSE_KEYPOINT list, length = N
示例: 5张图 -> [dict_0, dict_1, dict_2, dict_3, dict_4]
```

### 问题代码 (修复前)
```python
# keypoint_utils.py - 强制取第一个元素
if isinstance(openpose_data, list):
    openpose_data = openpose_data[0]  # ❌ 丢弃其他 keypoints

# upper_body.py / crop.py - 未按 index 索引
for index in range(len(image)):
    compute_upper_body_cut_position(
        pose_keypoint,  # ❌ 应该是 pose_keypoint[index]
        ...
    )
```

## 修复内容

### 1. keypoint_utils.py (3个函数)

**修改的函数**:
- `compute_upper_body_cut_position()` (Line 48-55)
- `parse_upper_body_keypoints()` (Line 183-189)
- `extract_keypoints_in_bbox()` (Line 284-290)

**修改内容**: 移除强制提取 `list[0]` 的逻辑
```python
# 修改前:
if isinstance(openpose_data, list):
    openpose_data = openpose_data[0] if len(openpose_data) > 0 else {}

# 修改后:
# (移除这两行，由调用方传递正确的 dict)
```

### 2. nodes/upper_body.py

**修改位置 1**: 添加 batch 兼容性处理 (Line 95-108)
```python
# Normalize pose_keypoint to list format for batch processing
if isinstance(pose_keypoint, dict):
    # Single image mode: convert dict to list
    pose_keypoint = [pose_keypoint]
elif not isinstance(pose_keypoint, list):
    raise TypeError(f"pose_keypoint must be dict or list")

# Validate batch size match
if len(pose_keypoint) != len(image):
    raise ValueError(f"Batch size mismatch")
```

**修改位置 2**: 按 index 索引 keypoints (Line 149-160)
```python
# 修改前:
cut_y, hip_points = compute_upper_body_cut_position(
    pose_keypoint,  # ❌
    ...
)

# 修改后:
cut_y, hip_points = compute_upper_body_cut_position(
    pose_keypoint[index],  # ✓
    ...
)
```

### 3. nodes/crop.py

**修改位置 1**: 添加 batch 兼容性处理 (Line 103-117)
```python
# Normalize pose_keypoint to list format for batch processing (if provided)
if pose_keypoint is not None:
    if isinstance(pose_keypoint, dict):
        pose_keypoint = [pose_keypoint]
    elif not isinstance(pose_keypoint, list):
        raise TypeError(f"pose_keypoint must be dict or list")

    # Validate batch size match
    if len(pose_keypoint) != len(image):
        raise ValueError(f"Batch size mismatch")
```

**修改位置 2**: 按 index 索引 keypoints (Line 256-263)
```python
# 修改前:
point_coords, point_labels = extract_keypoints_in_bbox(
    pose_keypoint,  # ❌
    ...
)

# 修改后:
point_coords, point_labels = extract_keypoints_in_bbox(
    pose_keypoint[index],  # ✓
    ...
)
```

## 兼容性

修复后的代码完全向后兼容：

### 单图模式 (原有功能)
```python
输入: IMAGE [1, 512, 512, 3], POSE_KEYPOINT dict
处理: 自动转换 dict -> [dict]
结果: ✓ 正常工作
```

### Batch 模式 (新修复功能)
```python
输入: IMAGE [5, 512, 512, 3], POSE_KEYPOINT [dict_0, ..., dict_4]
处理: 每张图使用对应的 keypoint
结果: ✓ 每张图正确分割
```

### 错误检测
```python
情况: Batch 数量不匹配 (5 images, 3 keypoints)
结果: ✓ 抛出清晰的错误信息
```

## 测试验证

运行测试脚本:
```bash
python3 test_batch_keypoints.py
```

所有测试通过 ✓:
- 单图模式兼容性 ✓
- Batch 模式正确性 ✓
- 错误检测机制 ✓

## 受影响的节点

| 节点 | 修复状态 | 说明 |
|------|---------|------|
| SAM2UltraV2: UpperBody | ✅ 已修复 | Hip-based cutting + keypoint extraction |
| SAM2UltraV2: Crop | ✅ 已修复 | Face/hand keypoint extraction + dual-prompt |

## 使用建议

### Batch 工作流示例
```
Load Image Batch From Dir (Inspire)
  ↓ IMAGE [5, H, W, C]
DWPose Preprocessor
  ↓ POSE_KEYPOINT [dict_0, dict_1, dict_2, dict_3, dict_4]
SAM2 Ultra V2: Upper Body / Crop
  ↓ 每张图使用对应的 keypoint
  ✓ 正确的分割结果
```

### 注意事项
1. 确保 IMAGE 和 POSE_KEYPOINT 的 batch 大小一致
2. 如果 batch 大小不匹配，节点会抛出明确的错误
3. 单图和 batch 模式都可以正常使用

## 修复日期

2025-11-17

## 修复人员

Claude (Anthropic)

---

**问题已彻底解决！** 🎉
