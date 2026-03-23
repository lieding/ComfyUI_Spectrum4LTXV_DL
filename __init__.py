from custom_node.spectrum_node import ApplySpectrumPatch

NODE_CLASS_MAPPINGS = {
    "ApplySpectrumPatch": ApplySpectrumPatch
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ApplySpectrumPatch": "Apply Spectrum Acceleration"
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
