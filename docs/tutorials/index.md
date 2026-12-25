# Tutorials

Executed Jupyter notebooks. The outputs come from a real run made by
`docs/tutorials/build_notebooks.py`, which regenerates and re-executes them.

| Notebook | Topic | Extras needed |
|---|---|---|
| `01_tabular_quickstart.ipynb` | stress test, envelope decision, atlas, confirmation, replay | none |
| `02_model_comparison.ipynb` | paired comparison of two models on identical perturbed samples | none |
| `03_vision_torch.ipynb` | PyTorch CNN on images: blur and sensor noise | `robustera[torch]` |

Runnable scripts are in `examples/`: `quickstart.py`, `custom_operator.py`, and the CLI
configs in `examples/configs/`.
