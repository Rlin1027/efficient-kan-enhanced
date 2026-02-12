# efficient-kan-enhanced

**Analysis, visualization, and training utilities for Kolmogorov-Arnold Networks (KAN).**

Enhanced version of [efficient-kan](https://github.com/Blealtan/efficient-kan) (4.5k stars).

## Features

| Feature | Original | efficient-kan-enhanced |
|---------|----------|----------------------|
| Efficient KAN implementation | ✅ | ✅ |
| Model analysis & parameter counting | ❌ | ✅ |
| Spline statistics & diagnostics | ❌ | ✅ |
| Activation function visualization | ❌ | ✅ |
| ASCII chart fallback (no matplotlib needed) | ❌ | ✅ |
| Network structure diagram | ❌ | ✅ |
| Configurable training loop | ❌ | ✅ |
| Early stopping & LR scheduling | ❌ | ✅ |
| Grid update strategies | ❌ | ✅ |
| Training history & metrics | ❌ | ✅ |

## Installation

```bash
pip install -e .

# With visualization support
pip install matplotlib
```

## Quick Start

### Model Analysis

```python
from efficient_kan import KAN
from efficient_kan_utils import model_summary, count_parameters, spline_statistics

model = KAN([28*28, 64, 10])

# Formatted summary
print(model_summary(model))

# Parameter breakdown
params = count_parameters(model)
print(f"Total: {params['total']}, Trainable: {params['trainable']}")

# Spline diagnostics
stats = spline_statistics(model)
for layer_stat in stats['per_layer']:
    print(f"Layer {layer_stat['layer_idx']}: active_ratio={layer_stat['active_ratio']:.2f}")
```

### Visualize Learned Activations

```python
from efficient_kan_utils import plot_activations, ascii_activations, format_summary_table

# ASCII (zero dependencies)
print(ascii_activations(model.layers[0]))

# Architecture table
print(format_summary_table(model))

# Matplotlib (if installed)
plot_activations(model.layers[0], save_path="activations.png")
```

### Training with KANTrainer

```python
from efficient_kan_utils import KANTrainer, TrainingConfig
import torch.nn as nn

model = KAN([28*28, 64, 10])
config = TrainingConfig(
    lr=1e-3,
    epochs=10,
    reg_weight=1e-5,
    grid_update_freq=5,          # Update grid every 5 epochs
    scheduler_gamma=0.8,         # Exponential LR decay
    early_stopping_patience=3,   # Stop if val loss doesn't improve for 3 epochs
)

trainer = KANTrainer(model, config)
history = trainer.train(
    train_loader,
    val_loader,
    criterion=nn.CrossEntropyLoss(),
)

print(history.summary())
print(f"Best val accuracy: {history.best_val_accuracy:.4f}")
```

## Running Tests

```bash
pip install pytest torch
pytest tests/ -v
```

## Architecture

```
src/efficient_kan/              # Original KAN implementation (UNTOUCHED)
  __init__.py
  kan.py                         # KANLinear + KAN classes (286 lines)

src/efficient_kan_utils/         # Enhancement package
  __init__.py                    # Package exports
  analysis.py                    # Model summary, parameter counting, spline statistics
  visualization.py               # Activation plots, ASCII charts, network diagrams
  trainer.py                     # KANTrainer, TrainingConfig, TrainingHistory

examples/
  mnist.py                       # Original MNIST example

tests/
  test_analysis.py               # 19 tests
  test_visualization.py          # 18 tests
  test_trainer.py                # 23 tests
```

## What is KAN?

Kolmogorov-Arnold Networks replace fixed activation functions at nodes (like ReLU in MLPs) with **learnable activation functions on edges**. Each edge learns a univariate function represented as a B-spline. This can lead to better interpretability and sometimes better accuracy with fewer parameters.

Key concepts:
- **B-splines**: Piecewise polynomial basis functions on a grid
- **Grid size**: Number of intervals in the spline grid (more = more expressive)
- **Grid update**: Adapt grid points to data distribution for better representation
- **Regularization**: L1 on spline weights encourages sparsity/interpretability

## Credits

- Original [efficient-kan](https://github.com/Blealtan/efficient-kan) by [Blealtan](https://github.com/Blealtan) (MIT License)
- Enhanced by [Rlin1027](https://github.com/Rlin1027)

## License

MIT — Same as the original.
