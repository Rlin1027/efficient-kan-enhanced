"""Visualization utilities for KAN networks.

This module provides tools to visualize learned activation functions and network structure.
Matplotlib is optional - all functions provide ASCII fallbacks.
"""

import torch
from typing import List, Optional, Dict, Tuple


def evaluate_activations(layer, n_points: int = 100, x_range: Tuple[float, float] = (-1, 1)) -> Dict:
    """Evaluate all learned activation functions in a KANLinear layer.

    For each (in_feature_i, out_feature_j) pair, computes the activation function
    by evaluating: base_activation(x) * base_weight[j,i] + B_spline(x) * scaled_spline_weight[j,i,:]

    Args:
        layer: KANLinear instance
        n_points: number of evaluation points
        x_range: range to evaluate over

    Returns:
        dict with:
            - x: tensor of shape (n_points,) - evaluation points
            - activations: tensor of shape (out_features, in_features, n_points)
            - base_contributions: tensor (out_features, in_features, n_points)
            - spline_contributions: tensor (out_features, in_features, n_points)
    """
    with torch.no_grad():
        x = torch.linspace(x_range[0], x_range[1], n_points)
        # Create batch of identical values for each input feature
        x_batch = x.unsqueeze(1).expand(-1, layer.in_features)  # (n_points, in_features)
        bases = layer.b_splines(x_batch)  # (n_points, in_features, grid_size+spline_order)

        # Base contribution for each (out, in) pair
        base_act = layer.base_activation(x)  # (n_points,)
        # base_weight is (out_features, in_features)
        base_contrib = base_act.unsqueeze(0).unsqueeze(0) * layer.base_weight.unsqueeze(-1)  # (out, in, n_points)

        # Spline contribution
        sw = layer.scaled_spline_weight  # (out, in, grid_size+spline_order)
        spline_contrib = torch.einsum('nik,oik->oin', bases, sw)  # (out, in, n_points)

        # Total activation
        activations = base_contrib + spline_contrib

        return {
            'x': x,
            'activations': activations,
            'base_contributions': base_contrib,
            'spline_contributions': spline_contrib
        }


def ascii_activations(layer, n_points: int = 50, width: int = 40, height: int = 10,
                       x_range: Tuple[float, float] = (-1, 1)) -> str:
    """Render ASCII art of all learned activation functions in a layer.

    Returns multi-panel ASCII art showing each activation function.
    Uses Unicode box-drawing characters.

    Example output:
    Layer: KANLinear(2 → 3)

    [0→0]                    [1→0]
     1.0 ┤      ╭──          1.0 ┤   ╭──────
     0.5 ┤   ╭──╯            0.5 ┤  ╭╯
     0.0 ┤───╯               0.0 ┤──╯
    -0.5 ┤                   -0.5 ┤
         └──────────              └──────────
    """
    result = evaluate_activations(layer, n_points=n_points, x_range=x_range)
    activations = result['activations']  # (out, in, n_points)

    out_features, in_features, _ = activations.shape

    output = [f"Layer: KANLinear({in_features} → {out_features})\n"]

    # Create panels for each output feature
    for out_idx in range(out_features):
        output.append("")  # Blank line between output groups

        # Process all input features for this output
        panels = []
        for in_idx in range(in_features):
            y_vals = activations[out_idx, in_idx, :].numpy()
            panel = _render_ascii_plot(y_vals, width, height, f"[{in_idx}→{out_idx}]")
            panels.append(panel)

        # Combine panels horizontally
        combined_lines = _combine_panels_horizontal(panels)
        output.extend(combined_lines)

    return '\n'.join(output)


def _render_ascii_plot(y_vals, width: int, height: int, title: str) -> List[str]:
    """Render a single ASCII plot panel."""
    y_min, y_max = y_vals.min(), y_vals.max()
    if y_max - y_min < 1e-10:
        y_max = y_min + 1.0

    lines = [title]

    # Create plot lines from top to bottom
    for row in range(height):
        y_level = y_max - (y_max - y_min) * row / (height - 1)

        # Y-axis label
        label = f"{y_level:5.1f} ┤"

        # Plot points
        plot_line = ""
        for col in range(width):
            idx = int(col * (len(y_vals) - 1) / (width - 1))
            y = y_vals[idx]

            # Check if this point is close to current y_level
            if abs(y - y_level) < (y_max - y_min) / (2 * height):
                plot_line += "─"
            else:
                plot_line += " "

        lines.append(label + plot_line)

    # X-axis
    lines.append("     └" + "─" * width)

    return lines


def _combine_panels_horizontal(panels: List[List[str]]) -> List[str]:
    """Combine multiple ASCII panels side by side."""
    if not panels:
        return []

    max_lines = max(len(p) for p in panels)
    # Pad all panels to same height
    padded = []
    for panel in panels:
        padded_panel = panel + [""] * (max_lines - len(panel))
        padded.append(padded_panel)

    # Combine line by line
    combined = []
    for line_idx in range(max_lines):
        line_parts = [panel[line_idx] for panel in padded]
        combined.append("    ".join(line_parts))

    return combined


def plot_activations(layer, n_points: int = 200, x_range: Tuple[float, float] = (-2, 2),
                      save_path: Optional[str] = None, show: bool = True) -> str:
    """Plot learned activation functions using matplotlib (with ASCII fallback).

    Creates a grid of subplots, one per activation function (in_i → out_j).
    Each subplot shows: total activation (bold), base component (dashed), spline component (dotted).

    Returns ASCII version always.
    """
    # Try matplotlib import
    try:
        import matplotlib.pyplot as plt
        has_matplotlib = True
    except ImportError:
        has_matplotlib = False

    result = evaluate_activations(layer, n_points=n_points, x_range=x_range)
    x = result['x'].numpy()
    activations = result['activations']
    base_contrib = result['base_contributions']
    spline_contrib = result['spline_contributions']

    out_features, in_features, _ = activations.shape

    # Create matplotlib plot if available
    if has_matplotlib:
        n_plots = out_features * in_features
        n_cols = min(in_features, 4)
        n_rows = (n_plots + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 3*n_rows))
        if n_plots == 1:
            axes = [[axes]]
        elif n_rows == 1:
            axes = [axes]

        for out_idx in range(out_features):
            for in_idx in range(in_features):
                plot_idx = out_idx * in_features + in_idx
                row = plot_idx // n_cols
                col = plot_idx % n_cols
                ax = axes[row][col] if n_cols > 1 else axes[row]

                y_total = activations[out_idx, in_idx, :].numpy()
                y_base = base_contrib[out_idx, in_idx, :].numpy()
                y_spline = spline_contrib[out_idx, in_idx, :].numpy()

                ax.plot(x, y_total, 'b-', linewidth=2, label='Total')
                ax.plot(x, y_base, 'r--', linewidth=1, alpha=0.7, label='Base')
                ax.plot(x, y_spline, 'g:', linewidth=1, alpha=0.7, label='Spline')
                ax.set_title(f"Activation [{in_idx}→{out_idx}]")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)

        # Hide unused subplots
        for idx in range(n_plots, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row][col] if n_cols > 1 else axes[row]
            ax.axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        if show:
            plt.show()
        else:
            plt.close()

    # Always return ASCII version
    return ascii_activations(layer, n_points=50, x_range=x_range)


def format_summary_table(model) -> str:
    """Format a summary table of the KAN model architecture.

    Example:
    ╔══════════╤════════════╤════════╤═══════╤═══════════╤════════╗
    ║ Layer    │ Shape      │ Grid   │ Order │ Params    │ Act.Fn ║
    ╠══════════╪════════════╪════════╪═══════╪═══════════╪════════╣
    ║ Layer 0  │ 2 → 5     │ 5      │ 3     │ 170       │ 10     ║
    ║ Layer 1  │ 5 → 1     │ 5      │ 3     │ 45        │ 5      ║
    ╠══════════╪════════════╪════════╪═══════╪═══════════╪════════╣
    ║ Total    │            │        │       │ 215       │ 15     ║
    ╚══════════╧════════════╧════════╧═══════╧═══════════╧════════╝
    """
    lines = []

    # Header
    lines.append("╔══════════╤════════════╤════════╤═══════╤═══════════╤════════╗")
    lines.append("║ Layer    │ Shape      │ Grid   │ Order │ Params    │ Act.Fn ║")
    lines.append("╠══════════╪════════════╪════════╪═══════╪═══════════╪════════╣")

    # Calculate totals
    total_params = 0
    total_activations = 0

    # Layer rows
    for idx, layer in enumerate(model.layers):
        in_feat = layer.in_features
        out_feat = layer.out_features
        grid = layer.grid_size
        order = layer.spline_order

        # Calculate parameters for this layer
        n_params = sum(p.numel() for p in layer.parameters())
        total_params += n_params

        # Number of activation functions
        n_activations = in_feat * out_feat
        total_activations += n_activations

        shape_str = f"{in_feat} → {out_feat}"

        lines.append(
            f"║ Layer {idx:<2} │ {shape_str:<10} │ {grid:<6} │ {order:<5} │ {n_params:<9} │ {n_activations:<6} ║"
        )

    # Separator before total
    lines.append("╠══════════╪════════════╪════════╪═══════╪═══════════╪════════╣")

    # Total row
    lines.append(
        f"║ Total    │            │        │       │ {total_params:<9} │ {total_activations:<6} ║"
    )

    # Footer
    lines.append("╚══════════╧════════════╧════════╧═══════╧═══════════╧════════╝")

    return '\n'.join(lines)


def plot_network(model, save_path: Optional[str] = None, show: bool = True) -> str:
    """Visualize KAN network structure as ASCII diagram.

    Shows nodes and connections between layers.

    Example:
    Input (2)      Hidden (5)      Output (1)
      ○──────────────○
      │ ╲            ○
      │  ╲╲──────────○───────────────○
      ○────╲─────────○
            ╲────────○
    """
    # Get layer sizes
    layer_sizes = []
    for layer in model.layers:
        if not layer_sizes:
            layer_sizes.append(layer.in_features)
        layer_sizes.append(layer.out_features)

    # Generate layer labels
    labels = []
    if len(layer_sizes) == 2:
        labels = ["Input", "Output"]
    else:
        labels = ["Input"] + [f"Hidden" for _ in range(len(layer_sizes) - 2)] + ["Output"]

    # Build header
    header_parts = []
    for label, size in zip(labels, layer_sizes):
        header_parts.append(f"{label} ({size})")

    header = "      ".join(header_parts)

    lines = [header]

    # Calculate spacing
    node_spacing = 2  # vertical space between nodes
    layer_spacing = 14  # horizontal space between layers

    # Draw connections
    max_nodes = max(layer_sizes)

    for node_row in range(max_nodes):
        line_chars = []

        for layer_idx, size in enumerate(layer_sizes):
            # Draw node if this layer has a node at this row
            if node_row < size:
                if layer_idx == 0:
                    # First layer - just node
                    line_chars.append("  ○")
                else:
                    # Show connections from previous layer
                    prev_size = layer_sizes[layer_idx - 1]

                    # Draw connection lines
                    if node_row == 0:
                        # Top node - connections from all previous
                        if prev_size == 1:
                            line_chars.append("──────────────○")
                        else:
                            line_chars.append("──────────────○")
                    elif node_row < prev_size:
                        # Middle nodes - some connections
                        line_chars.append("────╲─────────○")
                    else:
                        # Bottom nodes in larger layer
                        line_chars.append("              ○")

                    # Add spacing for next layer if not last
                    if layer_idx < len(layer_sizes) - 1:
                        if layer_idx == len(layer_sizes) - 2:
                            # Second to last layer
                            if node_row == 0:
                                line_chars.append("───────────────○")
                            else:
                                line_chars.append("")
            else:
                # No node at this position
                if layer_idx == 0:
                    line_chars.append("   ")
                else:
                    # Show connections passing through
                    if node_row == 1 and size == 1:
                        line_chars.append("│ ╲           ")
                    elif node_row > 0 and node_row < layer_sizes[layer_idx - 1]:
                        line_chars.append("│  ╲╲─────────")
                    else:
                        line_chars.append("              ")

        # Join the line
        lines.append(''.join(line_chars))

    return '\n'.join(lines)
