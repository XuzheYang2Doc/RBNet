"""Jetson Nano family helpers for preloaded tensors and telemetry."""

import re

import torch


def nano_forward(module, tensor, *, mixed_precision=True):
    """Run a module already in evaluation mode on the input CUDA device."""
    if module.training:
        raise ValueError("Switch the module to evaluation mode before inference")
    if not tensor.is_cuda:
        raise ValueError("A CUDA tensor is required")
    with torch.cuda.device(tensor.device), torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.float16, enabled=mixed_precision):
            return module(tensor)


def telemetry(line):
    """Extract numeric fields from a tegrastats line, discarding raw text."""
    def field(pattern):
        match = re.search(pattern, line, flags=re.IGNORECASE)
        return float(match.group(1)) if match else None

    # First power reading is instantaneous. The second is a running average.
    power = field(r"(?:VDD_IN|POM_5V_IN) +([0-9]+)(?:mW|[/])")
    return {
        "input_watts": None if power is None else power * 0.001,
        "gpu_percent": field(r"GR3D_FREQ +([0-9]+)%"),
        "gpu_celsius": field(r"GPU(?:@| +)(-?[0-9]+(?:[.][0-9]+)?)C"),
        "ram_used_mb": field(r"RAM +([0-9]+)[/]"),
        "ram_total_mb": field(r"RAM +[0-9]+[/]([0-9]+)MB"),
    }
