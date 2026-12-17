"""Wall-clock latency for a single in-memory operation."""

from time import perf_counter_ns

import numpy as np
import torch


def measure(operation, *, device, warmup=5, repeats=30):
    """Time one completed call per sample, excluding warm-up and setup."""
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose a CPU or CUDA device")
    if warmup < 0 or repeats < 1:
        raise ValueError("Use nonnegative warmup and at least one timed call")

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    elapsed = []
    with torch.inference_mode():
        for _ in range(warmup):
            operation()
        for _ in range(repeats):
            synchronize()
            start = perf_counter_ns()
            result = operation()
            synchronize()
            elapsed.append((perf_counter_ns() - start) * 1e-6)
            del result

    return {
        "samples_ms": elapsed,
        "mean_ms": float(np.mean(elapsed)),
        "median_ms": float(np.median(elapsed)),
        "p95_ms": float(np.percentile(elapsed, 95)),
    }
