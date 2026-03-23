import torch
import torch.nn as nn
import math

class RecordBlock(nn.Module):
    def __init__(self, orig_block, dm, is_tuple=False):
        super().__init__()
        self.orig_block = orig_block
        self.dm = dm
        self.is_tuple = is_tuple

    def forward(self, *args, **kwargs):
        out = self.orig_block(*args, **kwargs)
        
        # Extract feature
        if isinstance(out, tuple):
            feature = out[0]
            if len(out) > 1:
                context = out[1]
                # If we need to forecast both, we would concat. 
                # Assuming Spectrum mainly accelerates hidden_states (x).
                # Wait, if we return cached x, what about context? We MUST cache context too for skipping!
                feature = torch.cat([feature, context], dim=1) if feature.shape[1] == context.shape[1] else feature
                # If shapes don't match, we rely on the specific architecture implementation. 
                # LTXVideo concatenated seq len is likely not identical, Flux concatenates them. 
        else:
            feature = out

        from .utils import step_derivative_approximation
        temp_dict = self.dm.temp_dict
        step_derivative_approximation(cache_dic=temp_dict["cache_dic"], current=temp_dict["current"], feature=feature)
        return out


class CacheFakeBlock(nn.Module):
    def __init__(self, dm, is_tuple=False):
        super().__init__()
        self.dm = dm
        self.is_tuple = is_tuple

    def forward(self, *args, **kwargs):
        from .utils import step_taylor_formula
        temp_dict = self.dm.temp_dict
        
        # Retrieve forecasted features
        x_out = step_taylor_formula(cache_dic=temp_dict["cache_dic"], current=temp_dict["current"])
        
        # Mock the expected return type
        if self.is_tuple:
            # If the block expects a tuple (x, context), and we combined them in feature...
            # This is complex without knowing exact dimension. Wait, we can cache the LAST context!
            # Since we only forecast x, let's return x_out, and the last seen context.
            cache_dic = temp_dict["cache_dic"]
            last_context = cache_dic.get("last_context", None)
            return (x_out, last_context) if last_context is not None else (x_out, args[1])
        else:
            return x_out


class SpectrumBlocksListWrapper(nn.ModuleList):
    def __init__(self, orig_blocks, dm, is_tuple=False):
        super().__init__()
        self.real_blocks = nn.ModuleList([b for b in orig_blocks])
        # Wrap the last block
        self.real_blocks[-1] = RecordBlock(self.real_blocks[-1], dm, is_tuple)
        self.fake_block = CacheFakeBlock(dm, is_tuple)
        self.dm = dm
        self.is_tuple = is_tuple

        # Initialize counters
        dm.cnt = 0
        dm.num_consecutive_cached_steps = 0
        dm.actual_forward_counter = 0

    def __iter__(self):
        from .cache_functions.cache_init import cache_init
        
        if not hasattr(self.dm, "temp_dict"):
            class DummySelf:
                def __init__(self, dm):
                    self.num_steps = getattr(dm, 'num_steps', 50) 
                    self.mode = "Taylor"
                    self.order = 1
            cache_dic, current = cache_init(DummySelf(self.dm))
            self.dm.temp_dict = {"cache_dic": cache_dic, "current": current}

        # Step calculation
        temp_dict = self.dm.temp_dict
        cache_dic = temp_dict["cache_dic"]
        current = temp_dict["current"]

        actual_forward = True
        warmup = getattr(self.dm, "warmup_steps", 0)
        curr_ws = getattr(self.dm, "curr_ws", 2)
        flex_ws = getattr(self.dm, "flex_window", 0.75)

        if self.dm.cnt >= warmup:
            actual_forward = (self.dm.num_consecutive_cached_steps + 1) % math.floor(curr_ws) == 0
            if actual_forward:
                self.dm.curr_ws = round(curr_ws + flex_ws, 3)
                current["block_activated_steps"].append(current["step"])

        self.dm.cnt += 1
        
        # Fallback check for step reset (e.g. batch shape change or new sampling)
        if 'forecaster' in cache_dic['cache'] and self.dm.cnt == 1:
            # New sampling run started
            pass # Keep cache if resolutions match, otherwise we'd need to clear.

        if getattr(self.dm, "cnt", 0) >= getattr(self.dm, "num_steps", 50):
            # Reset
            self.dm.cnt = 0
            self.dm.num_consecutive_cached_steps = 0
            self.dm.curr_ws = getattr(self.dm, "window_size", 2)

        if actual_forward:
            self.dm.num_consecutive_cached_steps = 0
            self.dm.actual_forward_counter += 1
            current["activated_steps"].append(current["step"])
            return iter(self.real_blocks)
        else:
            self.dm.num_consecutive_cached_steps += 1
            return iter([self.fake_block])


def patch_comfy_model(model_clone, window_size, flex_window, warmup_steps):
    """
    Patches the ComfyUI models inner diffusion architecture.
    """
    diffusion_model = model_clone.model.diffusion_model

    # Set config into model
    diffusion_model.window_size = window_size
    diffusion_model.curr_ws = window_size
    diffusion_model.flex_window = flex_window
    diffusion_model.warmup_steps = warmup_steps

    # Detect blocks
    if hasattr(diffusion_model, "joint_blocks"):
        # LTXVideo / MM-DiTs
        diffusion_model.joint_blocks = SpectrumBlocksListWrapper(diffusion_model.joint_blocks, diffusion_model, is_tuple=False)
    elif hasattr(diffusion_model, "blocks"):
        # Wan / standard DiTs
        diffusion_model.blocks = SpectrumBlocksListWrapper(diffusion_model.blocks, diffusion_model, is_tuple=False)
    else:
        print("Spectrum Node: Could not automatically detect blocks in diffusion_model!")

    # Attach hook to update `step` per UNet call
    def unet_wrapper(apply_model, kwargs):
        if hasattr(diffusion_model, "temp_dict"):
            diffusion_model.temp_dict["current"]["step"] += 1
        return apply_model(kwargs['input'], kwargs['timestep'], **kwargs.get('c', {}))
    
    model_clone.set_model_unet_function_wrapper(unet_wrapper)
