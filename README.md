# RBNet

RBNet estimates rice blast severity from leaf images.

## Files

| File | Purpose |
| --- | --- |
| [main_module.py](main_module.py) | `routed_attention` selects regions for token attention. `AdaptiveCoordinateExcitation` combines row, column, and channel information to refine feature maps. |
| [visualization.py](visualization.py) | `plot_response` maps the mean absolute activation across channels to a heatmap scaled from 0 to 1. |
| [figures.ipynb](figures.ipynb) | Compares model predictions and human ratings with reference severity values. |
| [gwas.R](gwas.R) | `gwas_summary` and `gwas_plots` generate Manhattan and Q-Q plots for one trait. Rings mark variants with LOD scores of at least 3 by default. |
| [latency.py](latency.py) | `measure` reports mean, median, and 95th-percentile latency in milliseconds on CPU or CUDA after warm-up. |
| [nano.py](nano.py) | `nano_forward` runs CUDA inference with optional FP16 on Jetson. `telemetry` extracts power, GPU utilization, temperature, and RAM usage from a `tegrastats` line. |

## Severity plots

Open [figures.ipynb](figures.ipynb) in Jupyter. Set `file_path` in the desired
cell to an Excel workbook with one image per row on the first worksheet.
Use percentages for severity and match the column names exactly.
Leave the output paths blank to display plots without saving them.

| Cell | Plot | Required columns |
| --- | --- | --- |
| 1 | RBNet vs. reference | `JSON`, `model` |
| 2 | Six segmentation models vs. reference | `True value`, `Deeplabv3+`, `PSPNet`, `Segformer`, `Swin-Transformer`, `Unet`, `UperNet` |
| 3 | Severity distributions | Cell 2 columns plus `RBNet` |
| 4 and 5 | Group means and individual ratings | `JSON` and nine rating columns |
| 6 | Rating bias and error by viewing time | `Image_ID`, `TRUE`, and nine timed rating columns |
| 7 | Ratings and RBNet estimates by severity group | Cell 4 columns plus `model` |

- **Ratings** use each group prefix (`normal_`, `STU_`, `expert_`) with each rater ID (`A`, `B`, `C`), as in `normal_A`.
- **Timed ratings** use each rater ID with each time suffix (`_3s`, `_8s`, `_15s`), as in `A_3s`.

In cells 1, 2, and 5, MAE is the mean absolute vertical distance from the
fitted regression line. In cell 6, MAE is the mean absolute difference
between ratings and reference values.

## Dependencies

- Python modules use PyTorch, NumPy, and Matplotlib.
- The notebook uses Jupyter, pandas, NumPy, Matplotlib, seaborn, scikit-learn, and openpyxl for Excel input.
- GWAS plots use R and ggplot2.

## References

The attention modules draw on BiFormer (Zhu et al., 2023), coordinate attention
(Hou et al., 2021), and squeeze-and-excitation networks (Hu et al., 2018).

## License

[Apache License 2.0](LICENSE)
