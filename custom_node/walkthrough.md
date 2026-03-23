# ComfyUI Spectrum Integration - Code Walkthrough

This document outlines the implementation of the Spectrum Diffusion Acceleration method as a ComfyUI native Custom Node.

## What Was Accomplished

1. **Created ComfyUI Custom Node**
   - Constructed the node folder `/custom_node/` within the `Spectrum` repository.
   - Built `__init__.py` to provide the node manifest and bindings for ComfyUI.
   - Developed `spectrum_node.py` housing `ApplySpectrumPatch`, which exposes the visual node inputs (w, lam, m, window_size, flex_window) and returns a dynamically patched ComfyUI `MODEL`.

2. **Implemented Dynamic `HookedModuleList` Patching**
   - ComfyUI handles diffusion loops via a `ModelPatcher` and inner structures like `comfy.ldm.modules.diffusionmodules.mmdit.LTXVideoModel`. We wanted to natively integrate Chebyshev polynomial forecasting without overriding their entire implementation file (which could cause breakage on ComfyUI updates).
   - We authored `comfy_patches.py` introducing `SpectrumBlocksListWrapper` extending `nn.ModuleList`.
   - **How it works:**
     - When ComfyUI iterates over the Transformer blocks (`for block in self.joint_blocks:`), our `__iter__` method intercepts this call.
     - We calculate the algorithmic state checking `actual_forward` rules (evaluating Chebyshev window scheduling).
     - If `actual_forward` is `False`, we dynamically yield a single `CacheFakeBlock` that ignores the regular execution logic and returns the mathematical forecast via `step_taylor_formula`.
     - If `actual_forward` is `True`, we yield the genuine ComfyUI Transformer blocks natively, but implicitly wrap the final block in a `RecordBlock` that updates the Chebyshev solver tracking metrics using `step_derivative_approximation`.

3. **Step Tracking Hook**
   - Since Diffusion Models are stateless across timesteps in ComfyUI, we attached `set_model_unet_function_wrapper` on the main ModelPatcher. This wraps the overarching mathematical execution block and safely increments Spectrum's `current["step"]` tracker once per global sampling step.

## Usage in ComfyUI

The node is structurally complete inside `/Users/lieding/Documents/comfyui projects/Spectrum/custom_node`. To install it in ComfyUI:
1. Copy or Symlink the `Spectrum` directory into `ComfyUI/custom_nodes/`.
2. Open a workflow for LTX-Video.
3. Add the Node: **Spectrum > Apply Spectrum Acceleration**.
4. Drop it instantly over the `MODEL` pipeline before the `KSampler`.

The acceleration acts dynamically on the internal blocks matching native Wan/Hunyuan/LTX-Video behavior seen in the script-based Diffusers version.
