"""Tests for analysis module."""
import sys
from pathlib import Path
import torch
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from efficient_kan import KAN, KANLinear
from efficient_kan_utils.analysis import count_parameters, layer_summary, spline_statistics, model_summary


def test_count_parameters_simple_model():
    """Test parameter counting on a simple 2-layer model."""
    model = KAN([2, 3, 1])
    params = count_parameters(model)
    assert params['total'] > 0
    assert params['trainable'] > 0


def test_count_parameters_has_all_keys():
    """Test that count_parameters returns all expected keys."""
    model = KAN([2, 3, 1])
    params = count_parameters(model)
    assert 'total' in params
    assert 'trainable' in params
    assert 'base_weights' in params
    assert 'spline_weights' in params
    assert 'spline_scalers' in params
    assert 'per_layer' in params


def test_count_parameters_base_weights():
    """Verify exact count: out*in per layer."""
    model = KAN([2, 3, 1])
    params = count_parameters(model)

    # Layer 0: 2->3, so 3*2 = 6 base weights
    # Layer 1: 3->1, so 1*3 = 3 base weights
    # Total: 9
    assert params['base_weights'] == 9


def test_count_parameters_spline_weights():
    """Verify: out*in*(grid_size+spline_order) per layer."""
    grid_size = 5
    spline_order = 3
    model = KAN([2, 3, 1], grid_size=grid_size, spline_order=spline_order)
    params = count_parameters(model)

    # Layer 0: 2->3, so 3*2*(5+3) = 48
    # Layer 1: 3->1, so 1*3*(5+3) = 24
    # Total: 72
    expected = 3 * 2 * (grid_size + spline_order) + 1 * 3 * (grid_size + spline_order)
    assert params['spline_weights'] == expected


def test_count_parameters_multi_layer():
    """Test parameter counting on a multi-layer model."""
    model = KAN([4, 8, 8, 2])
    params = count_parameters(model)

    assert len(params['per_layer']) == 3
    assert params['total'] == params['trainable']  # All params should be trainable by default


def test_layer_summary_basic():
    """Test basic layer summary fields."""
    layer = KANLinear(2, 3, grid_size=5, spline_order=3)
    summary = layer_summary(layer)

    assert summary['in_features'] == 2
    assert summary['out_features'] == 3
    assert summary['grid_size'] == 5
    assert summary['spline_order'] == 3


def test_layer_summary_shape_info():
    """Test that layer summary includes shape information."""
    layer = KANLinear(2, 3, grid_size=5, spline_order=3)
    summary = layer_summary(layer)

    assert 'base_weight_shape' in summary
    assert 'spline_weight_shape' in summary
    assert summary['base_weight_shape'] == (3, 2)


def test_layer_summary_has_scaler():
    """Test has_scaler flag when scaler is enabled."""
    layer = KANLinear(2, 3, enable_standalone_scale_spline=True)
    summary = layer_summary(layer)

    assert summary['has_scaler'] is True


def test_layer_summary_no_scaler():
    """Test has_scaler flag when scaler is disabled."""
    layer = KANLinear(2, 3, enable_standalone_scale_spline=False)
    summary = layer_summary(layer)

    assert summary['has_scaler'] is False


def test_layer_summary_grid_range():
    """Test grid range extraction."""
    layer = KANLinear(2, 3, grid_size=5, spline_order=3)
    summary = layer_summary(layer)

    assert 'grid_range' in summary
    assert isinstance(summary['grid_range'], tuple)
    assert len(summary['grid_range']) == 2
    assert summary['grid_range'][0] <= summary['grid_range'][1]


def test_layer_summary_spline_weight_stats():
    """Test spline weight statistics calculation."""
    layer = KANLinear(2, 3, grid_size=5, spline_order=3)
    summary = layer_summary(layer)

    assert 'spline_weight_stats' in summary
    stats = summary['spline_weight_stats']
    assert 'mean' in stats
    assert 'std' in stats
    assert 'min' in stats
    assert 'max' in stats
    assert 'l1_norm' in stats


def test_spline_statistics_basic():
    """Test basic spline statistics."""
    model = KAN([2, 3, 1])
    stats = spline_statistics(model)

    assert 'total_activation_functions' in stats
    assert 'per_layer' in stats


def test_spline_statistics_total_activations():
    """Test total activation function count."""
    model = KAN([2, 3, 1])
    stats = spline_statistics(model)

    # Layer 0: 2*3 = 6 activations
    # Layer 1: 3*1 = 3 activations
    # Total: 9
    assert stats['total_activation_functions'] == 9


def test_spline_statistics_per_layer():
    """Test per-layer statistics structure."""
    model = KAN([2, 3, 1])
    stats = spline_statistics(model)

    assert len(stats['per_layer']) == 2
    for layer_stat in stats['per_layer']:
        assert 'layer_idx' in layer_stat
        assert 'weight_magnitude_mean' in layer_stat
        assert 'weight_magnitude_std' in layer_stat
        assert 'active_ratio' in layer_stat
        assert 'entropy' in layer_stat


def test_spline_statistics_active_ratio():
    """Test active ratio is between 0 and 1."""
    model = KAN([2, 3, 1])
    stats = spline_statistics(model)

    for layer_stat in stats['per_layer']:
        assert 0 <= layer_stat['active_ratio'] <= 1


def test_model_summary_returns_string():
    """Test that model_summary returns a string."""
    model = KAN([2, 3, 1])
    summary = model_summary(model)

    assert isinstance(summary, str)
    assert len(summary) > 0


def test_model_summary_contains_layer_info():
    """Test that summary contains layer information."""
    model = KAN([2, 3, 1])
    summary = model_summary(model)

    assert 'Layer 0' in summary
    assert 'Layer 1' in summary
    assert 'KANLinear' in summary


def test_model_summary_contains_total_params():
    """Test that summary contains total parameter count."""
    model = KAN([2, 3, 1])
    summary = model_summary(model)

    assert 'Total parameters:' in summary
    assert 'trainable' in summary


def test_model_summary_multi_layer():
    """Test summary on a larger multi-layer model."""
    model = KAN([4, 8, 8, 2])
    summary = model_summary(model)

    assert 'Layer 0' in summary
    assert 'Layer 1' in summary
    assert 'Layer 2' in summary
    assert 'Total activation functions:' in summary


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
