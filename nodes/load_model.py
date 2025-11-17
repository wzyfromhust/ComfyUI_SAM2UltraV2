"""
SAM2 Ultra V2 - Load Model Node

This node loads the SAM2 model once and returns a reusable SAM2MODEL object.
Use this with SAM2 Ultra V2 Upper Body and Crop nodes for optimal performance.

Author: dz
Date: 2025-11-13
"""

import os
import torch
import folder_paths

# Handle imports - support both relative and absolute import
try:
    from ...imagefunc import log
except ImportError:
    try:
        from ..imagefunc import log
    except ImportError:
        from imagefunc import log

from ..model_loader import load_sam2_model
from ..config import SAM2_MODEL_LIST, MODEL_CONFIG_MAPPING


class LoadSAM2UltraModelV2:
    """
    Model loader node for SAM2 Ultra V2 nodes.

    This node loads the SAM2 model once and returns a reusable SAM2MODEL object.
    Use this with SAM2UltraUpperBodyV2 and SAM2UltraCropV2 for optimal performance.
    """

    def __init__(self):
        self.NODE_NAME = 'SAM2 Ultra V2: Load Model'

    @classmethod
    def INPUT_TYPES(cls):
        model_precision_list = ['fp16', 'bf16', 'fp32']
        device_list = ['cuda', 'cpu']
        segmentor_list = ['single_image', 'video']

        return {
            "required": {
                "model": (SAM2_MODEL_LIST,),
                "precision": (model_precision_list, {"default": "fp16"}),
                "device": (device_list, {"default": "cuda"}),
                "segmentor": (segmentor_list, {"default": "single_image"}),
            }
        }

    RETURN_TYPES = ("SAM2MODEL",)
    RETURN_NAMES = ("sam2_model",)
    FUNCTION = "load_model"
    CATEGORY = "😺dzNodes/SAM2UltraV2"

    def load_model(self, model, precision, device, segmentor):
        """
        Load SAM2 model and return SAM2MODEL dict.

        Args:
            model: Model filename (e.g., 'sam2_hiera_base_plus.safetensors')
            precision: Model precision ('fp16', 'bf16', 'fp32')
            device: Device to load model on ('cuda', 'cpu')
            segmentor: Segmentor type ('single_image', 'video')

        Returns:
            sam2_model: SAM2MODEL dict with model and metadata
        """
        # Load model path and config
        sam2_path = os.path.join(folder_paths.models_dir, "sam2")

        # SAM 2.1 models: convert to fp16 version if not fp32
        if precision != 'fp32' and "2.1" in model:
            base_name, extension = model.rsplit('.', 1)
            model = f"{base_name}-fp16.{extension}"

        model_path = os.path.join(sam2_path, model)

        # Enable TF32 on Ampere+ GPUs for faster matmul
        if device == "cuda":
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

        # Convert precision string to torch dtype
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]

        # Download model if not exists
        if not os.path.exists(model_path):
            log(f"{self.NODE_NAME}: Downloading SAM2 model to: {model_path}")
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id="Kijai/sam2-safetensors",
                allow_patterns=[f"*{model}*"],
                local_dir=sam2_path,
                local_dir_use_symlinks=False
            )

        # Determine config file path
        # Use MODEL_CONFIG_MAPPING from config.py
        config_filename = MODEL_CONFIG_MAPPING.get(model.replace('-fp16', ''))
        if config_filename is None:
            raise ValueError(f"Unknown model: {model}")

        # Config files are in sam2/sam2_configs/ directory (relative to parent py directory)
        model_cfg_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "sam2", "sam2_configs", config_filename
        )

        log(f"{self.NODE_NAME}: Using model config: {model_cfg_path}")

        # Load model using model_loader module
        loaded_model = load_sam2_model(model_path, model_cfg_path, segmentor, dtype, device)

        # Determine version
        version = "2.1" if "2.1" in model else "2.0"

        # Return SAM2MODEL dict (compatible with ComfyUI-segment-anything-2 format)
        sam2_model = {
            'model': loaded_model,
            'dtype': dtype,
            'device': device,
            'segmentor': segmentor,
            'model_name': model,
            'version': version
        }

        log(f"{self.NODE_NAME}: Model loaded successfully ({model}, {segmentor}, {precision})")
        return (sam2_model,)
