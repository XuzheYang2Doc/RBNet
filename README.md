# RBNet method examples

These examples cover attention, feature visualization, GWAS summaries and
device timing. They use synthetic inputs and illustrate individual methods.
They do not reproduce the full experiments or their reported results.

## Region selection

The routing example follows the bi-level attention idea of Zhu et al.
(BiFormer, CVPR 2023). It averages tokens within each region, ranks regions
by similarity, then attends to tokens in the selected regions. The function
shows one attention head. It assumes the input has already been grouped
into regions and omits learned projections and positional encoding.

## Adaptive coordinate excitation

The module pools along each spatial axis and combines two directional gates.
It adds the resulting map to the input, refines local features and uses four
independent projections to estimate channel weights. A residual connection
preserves the input. The directional and channel operations draw on coordinate
attention (Hou et al., CVPR 2021) and squeeze-and-excitation (Hu et al., CVPR 2018).

## Try the concepts in memory

The example uses PyTorch, NumPy and Matplotlib.

```python
import torch
import matplotlib.pyplot as plt
from attention import AdaptiveCoordinateExcitation, routed_attention
from visualization import plot_response

tokens = torch.randn(1, 6, 4, 8)
context, selected = routed_attention(tokens, tokens, tokens, neighbors=2)
assert context.shape == tokens.shape
assert selected.shape == (1, 6, 2)

module = AdaptiveCoordinateExcitation(8).eval()
with torch.no_grad():
    output = module(torch.randn(1, 8, 12, 18))

figure, axis = plt.subplots()
image = plot_response(output[0].numpy(), axis)
figure.colorbar(image, ax=axis)
plt.show()
```

The heatmap shows the mean absolute response across channels, scaled within
one feature map. A constant response maps to zero. Color indicates relative
activation strength and carries no class probability interpretation.

## GWAS summary analysis in R

Use one trait per call. Supply aligned vectors of chromosome numbers,
positions and marginal P values. Optional multilocus LOD scores must refer
to the same rows. Use a missing value for a marker without a score.
The default retention rule is LOD at least 3. The plot uses rings to mark
retained points, independently of their height. The quantile plot uses all
marginal tests. These functions process results after model fitting.

The plotting function uses ggplot2. The following values are synthetic.

```r
stats <- gwas_summary(
  chromosome = c(1, 1, 2, 2, 2), position = c(1, 4, 2, 5, 8),
  p_value = c(0.5, 0.02, 0.7, 0.3, 0.001), lod = c(NA, 3, NA, NA, 4)
)
plots <- gwas_plots(stats)
print(plots$manhattan)
print(plots$qq)
```

## Jetson Orin Nano and latency

The Nano example uses an evaluation module and a tensor already on the same
CUDA device. Mixed precision uses FP16 where supported. The telemetry helper
accepts one tegrastats line and returns numeric readings. Unavailable fields
are returned as None. Total board input power includes more than the GPU.

The timer excludes warm-up calls and synchronizes the selected CUDA device
before and after each measured call. It reports wall-clock milliseconds per
call, including dispatch and completion, with mean, median and 95th percentile.
Only work inside the callable is measured. The example measures a single
module with a resident input, so it excludes transfers and preprocessing.

```python
from latency import measure
from nano import nano_forward, telemetry

print(telemetry("GR3D_FREQ 30% gpu@44C VDD_IN 4200mW"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
block = AdaptiveCoordinateExcitation(8).eval().to(device)
sample = torch.randn(1, 8, 12, 18, device=device)

def operation():
    if sample.is_cuda:
        return nano_forward(block, sample)
    return block(sample)

report = measure(operation, device=device)
print(report["median_ms"])
```
