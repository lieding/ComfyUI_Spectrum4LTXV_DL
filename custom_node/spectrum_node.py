import sys
import os
import torch

# Add parent dir to path so we can import src
#sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from .utils import set_method, set_w, set_lam, set_m
from .comfy_patches import patch_comfy_model

class ApplySpectrumPatch:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "w": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "lam": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 10.0, "step": 0.01}),
                "m": ("INT", {"default": 4, "min": 1, "max": 10, "step": 1}),
                "window_size": ("INT", {"default": 2, "min": 1, "max": 10, "step": 1}),
                "flex_window": ("FLOAT", {"default": 0.75, "min": 0.1, "max": 10.0, "step": 0.05}),
                "warmup_steps": ("INT", {"default": 0, "min": 0, "max": 10, "step": 1}),
            }
        }
    
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply_patch"
    CATEGORY = "Spectrum"

    def apply_patch(self, model, w, lam, m, window_size, flex_window, warmup_steps):
        # We clone the model to avoid mutating the original
        model_clone = model.clone()
        
        # Apply the Spectrum configurations
        set_method('spectrum')
        set_w(w)
        set_lam(lam)
        set_m(m)
        
        # Patch the underlying diffusion model
        patch_comfy_model(model_clone, window_size, flex_window, warmup_steps)
        
        return (model_clone,)
