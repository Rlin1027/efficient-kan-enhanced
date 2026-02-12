"""Tests for visualization module."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import pytest
from efficient_kan import KAN, KANLinear
from efficient_kan_utils.visualization import (
    evaluate_activations, ascii_activations, plot_activations,
    format_summary_table, plot_network
)


def test_evaluate_activations_basic():
    """Test basic evaluation of activations with 2->3 layer."""
    layer = KANLinear(in_features=2, out_features=3, grid_size=5, spline_order=3)
    result = evaluate_activations(layer, n_points=100, x_range=(-1, 1))

    assert 'x' in result
    assert 'activations' in result
    assert 'base_contributions' in result
    assert 'spline_contributions' in result


def test_evaluate_activations_x_shape():
    """Verify x has n_points elements."""
    layer = KANLinear(in_features=2, out_features=3, grid_size=5, spline_order=3)
    result = evaluate_activations(layer, n_points=50, x_range=(-1, 1))

    assert result['x'].shape == (50,)


def test_evaluate_activations_activations_shape():
    """Test activations tensor has shape (out, in, n_points)."""
    layer = KANLinear(in_features=2, out_features=3, grid_size=5, spline_order=3)
    result = evaluate_activations(layer, n_points=100, x_range=(-1, 1))

    activations = result['activations']
    assert activations.shape == (3, 2, 100)


def test_evaluate_activations_base_spline_split():
    """Test that base + spline ≈ total."""
    layer = KANLinear(in_features=2, out_features=3, grid_size=5, spline_order=3)
    result = evaluate_activations(layer, n_points=100, x_range=(-1, 1))

    base = result['base_contributions']
    spline = result['spline_contributions']
    total = result['activations']

    # Check that base + spline ≈ total (within numerical precision)
    combined = base + spline
    assert torch.allclose(combined, total, rtol=1e-5, atol=1e-6)


def test_evaluate_activations_custom_range():
    """Test custom x_range."""
    layer = KANLinear(in_features=2, out_features=3, grid_size=5, spline_order=3)
    result = evaluate_activations(layer, n_points=100, x_range=(-5, 5))

    x = result['x']
    assert x.min() >= -5
    assert x.max() <= 5
    assert abs(x.min() - (-5)) < 0.1
    assert abs(x.max() - 5) < 0.1


def test_evaluate_activations_custom_n_points():
    """Test custom n_points."""
    layer = KANLinear(in_features=2, out_features=3, grid_size=5, spline_order=3)
    result = evaluate_activations(layer, n_points=200, x_range=(-1, 1))

    assert result['x'].shape == (200,)
    assert result['activations'].shape == (3, 2, 200)


def test_ascii_activations_returns_string():
    """Test that ascii_activations returns a string."""
    layer = KANLinear(in_features=2, out_features=3, grid_size=5, spline_order=3)
    result = ascii_activations(layer, n_points=50, width=40, height=10)

    assert isinstance(result, str)
    assert len(result) > 0


def test_ascii_activations_contains_layer_info():
    """Test that output contains layer information."""
    layer = KANLinear(in_features=2, out_features=3, grid_size=5, spline_order=3)
    result = ascii_activations(layer, n_points=50, width=40, height=10)

    assert 'KANLinear' in result
    assert '2' in result
    assert '3' in result


def test_ascii_activations_width_height():
    """Test custom width and height."""
    layer = KANLinear(in_features=1, out_features=1, grid_size=5, spline_order=3)
    result = ascii_activations(layer, n_points=50, width=20, height=5)

    assert isinstance(result, str)
    # Should have some content
    assert len(result.split('\n')) >= 5


def test_plot_activations_returns_ascii_string():
    """Test that plot_activations returns ASCII string (no matplotlib)."""
    layer = KANLinear(in_features=2, out_features=2, grid_size=5, spline_order=3)
    result = plot_activations(layer, n_points=200, x_range=(-2, 2), show=False)

    assert isinstance(result, str)
    assert len(result) > 0


def test_format_summary_table_basic():
    """Test basic summary table formatting."""
    model = KAN(layers_hidden=[2, 3, 1], grid_size=5, spline_order=3)
    result = format_summary_table(model)

    assert isinstance(result, str)
    assert len(result) > 0


def test_format_summary_table_contains_layers():
    """Test that summary table contains layer information."""
    model = KAN(layers_hidden=[2, 3, 1], grid_size=5, spline_order=3)
    result = format_summary_table(model)

    assert 'Layer 0' in result
    assert 'Layer 1' in result
    assert 'Shape' in result
    assert 'Grid' in result
    assert 'Order' in result
    assert 'Params' in result


def test_format_summary_table_total_row():
    """Test that summary table has a total row."""
    model = KAN(layers_hidden=[2, 3, 1], grid_size=5, spline_order=3)
    result = format_summary_table(model)

    assert 'Total' in result


def test_format_summary_table_multi_layer():
    """Test summary table with multiple layers."""
    model = KAN(layers_hidden=[2, 5, 3, 1], grid_size=5, spline_order=3)
    result = format_summary_table(model)

    assert 'Layer 0' in result
    assert 'Layer 1' in result
    assert 'Layer 2' in result
    lines = result.split('\n')
    # Should have header, separator, 3 layers, separator, total, footer
    assert len(lines) >= 8


def test_plot_network_returns_string():
    """Test that plot_network returns a string."""
    model = KAN(layers_hidden=[2, 3, 1], grid_size=5, spline_order=3)
    result = plot_network(model, show=False)

    assert isinstance(result, str)
    assert len(result) > 0


def test_plot_network_contains_layer_names():
    """Test that network plot contains layer names."""
    model = KAN(layers_hidden=[2, 3, 1], grid_size=5, spline_order=3)
    result = plot_network(model, show=False)

    assert 'Input' in result
    assert 'Output' in result


def test_plot_network_single_layer():
    """Test network plot with single layer."""
    model = KAN(layers_hidden=[2, 1], grid_size=5, spline_order=3)
    result = plot_network(model, show=False)

    assert isinstance(result, str)
    assert 'Input' in result
    assert 'Output' in result


def test_plot_network_multi_layer():
    """Test network plot with multiple layers."""
    model = KAN(layers_hidden=[2, 5, 3, 1], grid_size=5, spline_order=3)
    result = plot_network(model, show=False)

    assert isinstance(result, str)
    assert 'Input' in result
    assert 'Hidden' in result
    assert 'Output' in result
