# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ComfyUI_SAM2UltraV2 is a custom node package for ComfyUI that implements SAM2 (Segment Anything Model 2) with advanced features:
- High-performance model loading with 50-80% faster repeated inference
- Dual-prompt support combining bbox and keypoint prompts
- Ring-region negative point sampling for improved segmentation
- Upper body segmentation with hip-based intelligent cutting
- Fully modular architecture with separated concerns

This is an **independent custom node package** with no dependencies on other ComfyUI custom nodes.

## Architecture

### Core Components

1. **Model Loading Pipeline** (`model_loader.py`)
   - Loads SAM2 models from `.safetensors` files
   - Constructs complete model architecture from YAML configs
   - Supports three predictor types: `SAM2ImagePredictor`, `SAM2VideoPredictor`, `SAM2AutomaticMaskGenerator`
   - Auto-downloads models from HuggingFace (`Kijai/sam2-safetensors`) to `ComfyUI/models/sam2/`

2. **Keypoint Processing** (`keypoint_utils.py`)
   - Parses OpenPose keypoint data (body, face, hands)
   - Computes upper body cut position based on hip keypoints (indices 8 and 11)
   - Filters keypoints by region (cut line or bbox)
   - **Critical**: Functions expect a single dict per image, not lists - batch processing is handled at the node level

3. **Negative Point Sampling** (`sampling.py`)
   - Ring-region sampling between bbox and expanded crop
   - Helps SAM2 distinguish foreground (inside bbox) from background (ring region)
   - `margin_ratio` controls position in ring: 0.0=bbox edge, 1.0=crop edge

4. **Node Implementation** (`nodes/`)
   - `load_model.py`: SAM2 model loader node - returns reusable `SAM2MODEL` dict
   - `upper_body.py`: Upper body segmentation with hip-based cutting
   - `crop.py`: Bbox-based segmentation with dual-prompt support
   - `mask_filter.py`: Keep largest N mask regions

### Data Flow

```
User Workflow:
  Load Model Node → SAM2MODEL dict → Upper Body / Crop Nodes → RGBA + Mask

SAM2MODEL dict structure:
  {
    'model': predictor (SAM2ImagePredictor/SAM2VideoPredictor),
    'dtype': torch dtype,
    'device': 'cuda'/'cpu',
    'segmentor': 'single_image'/'video',
    'model_name': str,
    'version': '2.0'/'2.1'
  }
```

### Batch Processing Architecture

**CRITICAL**: Batch processing uses a hybrid approach:

1. **Node Level** (`nodes/upper_body.py`, `nodes/crop.py`)
   - Iterates over batch: `for index in range(len(image))`
   - Normalizes `pose_keypoint` to list format (handles both dict and list inputs)
   - Validates batch size matches between images and keypoints
   - Passes `pose_keypoint[index]` (single dict) to utility functions

2. **Utility Function Level** (`keypoint_utils.py`)
   - Functions expect a **single dict** per call, not lists
   - No automatic `list[0]` extraction (removed in batch fix)
   - This separation allows proper batch processing where each image gets its corresponding keypoints

**Common Pitfall**: Never add back `if isinstance(openpose_data, list): openpose_data = openpose_data[0]` to utility functions - this was the root cause of the batch processing bug.

## Configuration (`config.py`)

All constants and mappings are centralized:
- `UPPER_BODY_INDICES`: 14 body keypoints for upper body segmentation
- `KEY_FACE_INDICES`: 6 key face points (reduced from 70 to avoid noise)
- `SAM2_MODEL_LIST`: Available model files
- `MODEL_CONFIG_MAPPING`: Maps model files to YAML configs
- Default parameters for all processing steps

## Key Technical Details

### Model Precision Handling

SAM 2.1 models require special handling:
```python
# In load_model.py:59-78
if precision != 'fp32' and "2.1" in model:
    model = f"{base_name}-fp16.{extension}"
```

### Import Fallback Pattern

All modules use defensive imports to support both relative and absolute paths:
```python
try:
    from ..imagefunc import log  # Relative
except ImportError:
    from imagefunc import log    # Absolute
```

### Keypoint Confidence Thresholds

- Upper body cut position: `0.3` (loose, allows fallback to defaults)
- Keypoint parsing: `0.5` (standard OpenPose threshold)

### Negative Sampling Strategy

The ring-region sampler in `sampling.py`:
1. Calculates gaps on all 4 edges between bbox and crop
2. Uses **maximum gap** as baseline distance
3. Samples points uniformly around bbox at `max_gap * margin_ratio` distance
4. Strict constraints: points must be outside bbox AND inside image boundaries
5. Points violating constraints are discarded (logged at debug level)

## Development Commands

### Running Tests

```bash
# Test batch keypoint processing
python3 test_batch_keypoints.py

# Test mask filter utilities
python3 test_mask_filter.py
```

### Installing Dependencies

```bash
pip install -r requirements.txt
```

Requirements:
- PyTorch 1.13+ (CUDA support recommended)
- torchvision, numpy, pillow, opencv-python
- huggingface-hub, transformers (for model downloads)

### Adding to ComfyUI

```bash
cd ComfyUI/custom_nodes/
git clone <repo_url> ComfyUI_SAM2UltraV2
cd ComfyUI_SAM2UltraV2
pip install -r requirements.txt
# Restart ComfyUI
```

## Common Issues & Solutions

### Batch Processing

- **Issue**: All images in batch get same segmentation result
- **Cause**: Not indexing `pose_keypoint` by batch index
- **Solution**: Always pass `pose_keypoint[index]` to utility functions, never `pose_keypoint`
- **Reference**: See `BATCH_KEYPOINTS_FIX.md` for detailed fix documentation

### Model Download Failures

- Models auto-download from HuggingFace on first use
- Download location: `ComfyUI/models/sam2/`
- If download fails, check internet connection and HuggingFace API access

### TF32 Acceleration

- Automatically enabled on Ampere+ GPUs (compute capability >= 8.0)
- See `load_model.py:82-86`

## File Organization

```
ComfyUI_SAM2UltraV2/
├── __init__.py              # Node registration (NODE_CLASS_MAPPINGS)
├── config.py                # All constants and configuration
├── model_loader.py          # SAM2 model construction and loading
├── keypoint_utils.py        # OpenPose keypoint processing
├── sampling.py              # Negative point sampling
├── imagefunc.py             # Image utilities (log, tensor ops)
├── blendmodes.py            # Blend mode utilities
├── nodes/
│   ├── load_model.py        # Load Model node
│   ├── upper_body.py        # Upper Body segmentation node
│   ├── crop.py              # Crop segmentation node
│   └── mask_filter.py       # Mask filter utilities
├── sam2/                    # SAM2 model architecture (from Meta)
│   ├── modeling/            # Model components
│   ├── sam2_configs/        # YAML config files
│   └── *.py                 # Predictors and generators
└── test_*.py                # Test files

```

## Important Constraints

1. **No Breaking Changes to Batch Processing**: The batch processing fix is critical - do not modify the index-based keypoint passing pattern
2. **Maintain Backward Compatibility**: Single image mode (dict input) must continue to work
3. **No New Dependencies**: Keep the package independent from other custom nodes
4. **Config Centralization**: Add new constants to `config.py`, not scattered in node files
5. **Import Resilience**: Use the try/except import pattern for all cross-module imports

## Version History

- **v2.0.0** (2025-11-13): Initial modular release with negative sampling
- **v2.0.1** (2025-11-17): Fixed batch processing for keypoint nodes
