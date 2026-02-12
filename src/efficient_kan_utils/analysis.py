"""Model analysis tools for KAN networks."""
import torch
import math
from typing import Dict, List, Optional, Union


def count_parameters(model) -> Dict[str, int]:
    """Count parameters in a KAN model.

    Returns dict with:
        - total: total parameter count
        - trainable: trainable parameter count
        - base_weights: total base weight parameters
        - spline_weights: total spline weight parameters
        - spline_scalers: total spline scaler parameters (0 if disabled)
        - per_layer: list of dicts with per-layer breakdown
    """
    total = 0
    trainable = 0
    base_weights = 0
    spline_weights = 0
    spline_scalers = 0
    per_layer = []

    # Handle both KAN (has .layers) and KANLinear (single layer)
    layers = model.layers if hasattr(model, 'layers') else [model]

    for idx, layer in enumerate(layers):
        layer_total = 0
        layer_trainable = 0
        layer_base = 0
        layer_spline = 0
        layer_scaler = 0

        # Count base weights
        if hasattr(layer, 'base_weight'):
            base_params = layer.base_weight.numel()
            layer_base += base_params
            layer_total += base_params
            if layer.base_weight.requires_grad:
                layer_trainable += base_params

        # Count spline weights
        if hasattr(layer, 'spline_weight'):
            spline_params = layer.spline_weight.numel()
            layer_spline += spline_params
            layer_total += spline_params
            if layer.spline_weight.requires_grad:
                layer_trainable += spline_params

        # Count spline scalers (if enabled)
        if hasattr(layer, 'spline_scaler') and layer.spline_scaler is not None:
            scaler_params = layer.spline_scaler.numel()
            layer_scaler += scaler_params
            layer_total += scaler_params
            if layer.spline_scaler.requires_grad:
                layer_trainable += scaler_params

        base_weights += layer_base
        spline_weights += layer_spline
        spline_scalers += layer_scaler
        total += layer_total
        trainable += layer_trainable

        per_layer.append({
            'layer_idx': idx,
            'total': layer_total,
            'trainable': layer_trainable,
            'base_weights': layer_base,
            'spline_weights': layer_spline,
            'spline_scalers': layer_scaler,
        })

    return {
        'total': total,
        'trainable': trainable,
        'base_weights': base_weights,
        'spline_weights': spline_weights,
        'spline_scalers': spline_scalers,
        'per_layer': per_layer,
    }


def layer_summary(layer) -> Dict:
    """Analyze a single KANLinear layer.

    Returns dict with:
        - in_features, out_features, grid_size, spline_order
        - num_parameters: total params in this layer
        - base_weight_shape, spline_weight_shape
        - has_scaler: bool
        - activation_functions: in_features * out_features (number of learned activations)
        - grid_range: (min, max) of current grid
        - spline_weight_stats: dict with mean, std, min, max, l1_norm of spline weights
    """
    summary = {
        'in_features': layer.in_features,
        'out_features': layer.out_features,
        'grid_size': layer.grid_size,
        'spline_order': layer.spline_order,
    }

    # Count parameters
    num_params = layer.base_weight.numel() + layer.spline_weight.numel()
    if hasattr(layer, 'spline_scaler') and layer.spline_scaler is not None:
        num_params += layer.spline_scaler.numel()
    summary['num_parameters'] = num_params

    # Shapes
    summary['base_weight_shape'] = tuple(layer.base_weight.shape)
    summary['spline_weight_shape'] = tuple(layer.spline_weight.shape)

    # Has scaler
    summary['has_scaler'] = hasattr(layer, 'spline_scaler') and layer.spline_scaler is not None

    # Number of activation functions
    summary['activation_functions'] = layer.in_features * layer.out_features

    # Grid range
    grid = layer.grid
    summary['grid_range'] = (float(grid.min().item()), float(grid.max().item()))

    # Spline weight statistics
    spline_w = layer.spline_weight.data
    summary['spline_weight_stats'] = {
        'mean': float(spline_w.mean().item()),
        'std': float(spline_w.std().item()),
        'min': float(spline_w.min().item()),
        'max': float(spline_w.max().item()),
        'l1_norm': float(spline_w.abs().sum().item()),
    }

    return summary


def spline_statistics(model) -> Dict:
    """Compute statistics about the learned spline functions.

    Returns dict with:
        - total_activation_functions: total number of learned activation fns
        - per_layer: list of dicts with:
            - layer_idx
            - weight_magnitude_mean: average absolute spline weight
            - weight_magnitude_std: std of absolute spline weight
            - active_ratio: fraction of spline weights above threshold (1e-3)
            - entropy: approximate entropy of weight distribution (how spread out)
    """
    layers = model.layers if hasattr(model, 'layers') else [model]

    total_activations = sum(layer.in_features * layer.out_features for layer in layers)

    per_layer = []
    for idx, layer in enumerate(layers):
        spline_w = layer.spline_weight.data
        abs_weights = spline_w.abs()

        # Mean and std of absolute values
        weight_mag_mean = float(abs_weights.mean().item())
        weight_mag_std = float(abs_weights.std().item())

        # Active ratio (fraction above threshold)
        threshold = 1e-3
        active_ratio = float((abs_weights > threshold).float().mean().item())

        # Entropy calculation (normalize weights to probability distribution)
        # Add small epsilon to avoid log(0)
        eps = 1e-10
        weights_flat = abs_weights.flatten()
        probs = weights_flat / (weights_flat.sum() + eps)
        entropy = float(-(probs * torch.log(probs + eps)).sum().item())

        per_layer.append({
            'layer_idx': idx,
            'weight_magnitude_mean': weight_mag_mean,
            'weight_magnitude_std': weight_mag_std,
            'active_ratio': active_ratio,
            'entropy': entropy,
        })

    return {
        'total_activation_functions': total_activations,
        'per_layer': per_layer,
    }


def model_summary(model, input_size: Optional[tuple] = None) -> str:
    """Generate a formatted model summary string (similar to torchsummary).

    Example output:
    ═══════════════════════════════════════════════════════════
    KAN Model Summary
    ═══════════════════════════════════════════════════════════
    Layer 0: KANLinear(2 → 5, grid=5, order=3)
      Parameters: 170 (base: 10, spline: 40, scaler: 10)
      Activations: 10 learned functions
      Spline weights: mean=0.023, std=0.145
    ───────────────────────────────────────────────────────────
    Layer 1: KANLinear(5 → 1, grid=5, order=3)
      Parameters: 45 (base: 5, spline: 40, scaler: 5)
      Activations: 5 learned functions
      Spline weights: mean=0.034, std=0.089
    ═══════════════════════════════════════════════════════════
    Total parameters: 215 (215 trainable)
    Total activation functions: 15
    ═══════════════════════════════════════════════════════════
    """
    layers = model.layers if hasattr(model, 'layers') else [model]

    lines = []
    separator = "═" * 63
    thin_separator = "─" * 63

    lines.append(separator)
    lines.append("KAN Model Summary")
    lines.append(separator)

    param_counts = count_parameters(model)

    for idx, layer in enumerate(layers):
        layer_info = layer_summary(layer)
        layer_params = param_counts['per_layer'][idx]

        # Layer header
        lines.append(f"Layer {idx}: KANLinear({layer_info['in_features']} → {layer_info['out_features']}, "
                    f"grid={layer_info['grid_size']}, order={layer_info['spline_order']})")

        # Parameters breakdown
        lines.append(f"  Parameters: {layer_params['total']} "
                    f"(base: {layer_params['base_weights']}, "
                    f"spline: {layer_params['spline_weights']}, "
                    f"scaler: {layer_params['spline_scalers']})")

        # Activation functions
        lines.append(f"  Activations: {layer_info['activation_functions']} learned functions")

        # Spline weight stats
        stats = layer_info['spline_weight_stats']
        lines.append(f"  Spline weights: mean={stats['mean']:.3f}, std={stats['std']:.3f}")

        # Add separator between layers
        if idx < len(layers) - 1:
            lines.append(thin_separator)

    lines.append(separator)
    lines.append(f"Total parameters: {param_counts['total']} ({param_counts['trainable']} trainable)")

    # Total activation functions
    total_acts = sum(layer.in_features * layer.out_features for layer in layers)
    lines.append(f"Total activation functions: {total_acts}")
    lines.append(separator)

    return "\n".join(lines)
