import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import torch
from torch.utils.data import DataLoader, TensorDataset
from efficient_kan import KAN
from efficient_kan_utils.trainer import KANTrainer, TrainingConfig, TrainingHistory
import pytest


def make_regression_data(n=200, input_dim=2, noise=0.1):
    x = torch.randn(n, input_dim)
    y = (x[:, 0] * x[:, 1]).unsqueeze(-1) + noise * torch.randn(n, 1)
    dataset = TensorDataset(x, y)
    return DataLoader(dataset, batch_size=32, shuffle=True)


def make_classification_data(n=200, input_dim=4, n_classes=3):
    x = torch.randn(n, input_dim)
    y = (x.sum(dim=1) > 0).long()  # binary classification based on sum
    dataset = TensorDataset(x, y)
    return DataLoader(dataset, batch_size=32, shuffle=True)


def test_training_config_defaults():
    config = TrainingConfig()
    assert config.lr == 1e-3
    assert config.weight_decay == 1e-4
    assert config.epochs == 10
    assert config.reg_weight == 1e-5
    assert config.reg_activation == 1.0
    assert config.reg_entropy == 1.0
    assert config.grid_update_freq == 0
    assert config.scheduler_gamma == 0.0
    assert config.early_stopping_patience == 0
    assert config.clip_grad_norm == 0.0


def test_training_config_custom():
    config = TrainingConfig(
        lr=5e-4,
        epochs=20,
        reg_weight=1e-4,
        grid_update_freq=5,
        scheduler_gamma=0.95,
        early_stopping_patience=3,
        clip_grad_norm=1.0,
    )
    assert config.lr == 5e-4
    assert config.epochs == 20
    assert config.reg_weight == 1e-4
    assert config.grid_update_freq == 5
    assert config.scheduler_gamma == 0.95
    assert config.early_stopping_patience == 3
    assert config.clip_grad_norm == 1.0


def test_training_history_empty():
    history = TrainingHistory()
    assert len(history.train_losses) == 0
    assert len(history.val_losses) == 0
    assert history.best_val_loss == float('inf')
    assert history.best_val_accuracy == 0.0
    assert history.total_time == 0.0
    assert history.total_epochs == 0


def test_training_history_best_val_loss():
    history = TrainingHistory()
    history.val_losses = [1.5, 1.2, 1.0, 1.1]
    assert history.best_val_loss == 1.0


def test_training_history_best_val_accuracy():
    history = TrainingHistory()
    history.val_accuracies = [0.7, 0.8, 0.85, 0.82]
    assert history.best_val_accuracy == 0.85


def test_training_history_total_time():
    history = TrainingHistory()
    history.epoch_times = [1.5, 2.0, 1.8]
    assert abs(history.total_time - 5.3) < 1e-6


def test_training_history_total_epochs():
    history = TrainingHistory()
    history.train_losses = [1.0, 0.9, 0.8]
    assert history.total_epochs == 3


def test_training_history_summary_string():
    history = TrainingHistory()
    history.train_losses = [1.0, 0.5]
    history.val_losses = [1.2, 0.7]
    history.val_accuracies = [0.6, 0.8]
    history.epoch_times = [1.0, 1.0]
    summary = history.summary()
    assert "Training Summary" in summary
    assert "Total epochs: 2" in summary
    assert "Total time: 2.0s" in summary
    assert "Final train loss: 0.500000" in summary
    assert "Best val loss: 0.700000" in summary
    assert "Best val accuracy: 0.8000" in summary


def test_training_history_to_dict():
    history = TrainingHistory()
    history.train_losses = [1.0, 0.5]
    history.val_losses = [1.2, 0.7]
    history.learning_rates = [1e-3, 9e-4]
    d = history.to_dict()
    assert d["train_losses"] == [1.0, 0.5]
    assert d["val_losses"] == [1.2, 0.7]
    assert d["learning_rates"] == [1e-3, 9e-4]
    assert "train_accuracies" in d
    assert "reg_losses" in d


def test_kan_trainer_init():
    model = KAN([2, 4, 1])
    trainer = KANTrainer(model)
    assert trainer.model is model
    assert isinstance(trainer.config, TrainingConfig)
    assert trainer.optimizer is not None
    assert trainer.scheduler is None


def test_kan_trainer_setup_optimizer():
    model = KAN([2, 4, 1])
    config = TrainingConfig(lr=5e-4, scheduler_gamma=0.9)
    trainer = KANTrainer(model, config)
    assert trainer.optimizer.param_groups[0]['lr'] == 5e-4
    assert trainer.scheduler is not None


def test_kan_trainer_train_epoch_regression():
    model = KAN([2, 4, 1])
    train_loader = make_regression_data(n=64, input_dim=2)
    trainer = KANTrainer(model, TrainingConfig(epochs=1))
    criterion = torch.nn.MSELoss()
    avg_loss, avg_acc, avg_reg = trainer.train_epoch(train_loader, criterion, epoch=0)
    assert isinstance(avg_loss, float)
    assert avg_loss > 0
    assert isinstance(avg_acc, float)
    assert isinstance(avg_reg, float)


def test_kan_trainer_evaluate_returns_tuple():
    model = KAN([2, 4, 1])
    val_loader = make_regression_data(n=64, input_dim=2)
    trainer = KANTrainer(model)
    criterion = torch.nn.MSELoss()
    val_loss, val_acc = trainer.evaluate(val_loader, criterion)
    assert isinstance(val_loss, float)
    assert val_loss > 0
    assert isinstance(val_acc, float)


def test_kan_trainer_full_train_regression():
    model = KAN([2, 4, 1])
    train_loader = make_regression_data(n=64, input_dim=2)
    trainer = KANTrainer(model, TrainingConfig(epochs=3))
    history = trainer.train(train_loader, verbose=False)
    assert history.total_epochs == 3
    assert len(history.train_losses) == 3
    assert len(history.epoch_times) == 3
    assert all(loss > 0 for loss in history.train_losses)


def test_kan_trainer_full_train_classification():
    model = KAN([4, 8, 2])
    train_loader = make_classification_data(n=64, input_dim=4)
    val_loader = make_classification_data(n=32, input_dim=4)
    config = TrainingConfig(epochs=3, lr=1e-2)
    trainer = KANTrainer(model, config)
    history = trainer.train(train_loader, val_loader, criterion=torch.nn.CrossEntropyLoss(), verbose=False)
    assert history.total_epochs == 3
    assert len(history.val_losses) == 3
    assert len(history.train_accuracies) == 3
    assert len(history.val_accuracies) == 3


def test_kan_trainer_with_scheduler():
    model = KAN([2, 4, 1])
    train_loader = make_regression_data(n=64, input_dim=2)
    config = TrainingConfig(epochs=3, lr=1e-2, scheduler_gamma=0.5)
    trainer = KANTrainer(model, config)
    history = trainer.train(train_loader, verbose=False)
    assert len(history.learning_rates) == 3
    # Check learning rate decay
    assert history.learning_rates[1] < history.learning_rates[0]
    assert history.learning_rates[2] < history.learning_rates[1]


def test_kan_trainer_with_regularization():
    model = KAN([2, 4, 1])
    train_loader = make_regression_data(n=64, input_dim=2)
    config = TrainingConfig(epochs=2, reg_weight=0.1, reg_activation=1.0, reg_entropy=1.0)
    trainer = KANTrainer(model, config)
    history = trainer.train(train_loader, verbose=False)
    assert len(history.reg_losses) == 2
    # Regularization losses should be non-zero
    assert any(reg > 0 for reg in history.reg_losses)


def test_kan_trainer_with_grid_update():
    model = KAN([2, 4, 1])
    train_loader = make_regression_data(n=64, input_dim=2)
    config = TrainingConfig(epochs=4, grid_update_freq=2)
    trainer = KANTrainer(model, config)
    history = trainer.train(train_loader, verbose=False)
    assert history.total_epochs == 4
    # Grid update happens at epoch 0 and 2, but we can't easily verify from outside
    # Just ensure training completes without error


def test_kan_trainer_early_stopping():
    """Test that early stopping config is accepted and history is produced."""
    model = KAN([2, 4, 1])
    train_loader = make_regression_data(n=64, input_dim=2)
    val_loader = make_regression_data(n=32, input_dim=2)
    config = TrainingConfig(epochs=5, early_stopping_patience=2, lr=1e-3)
    trainer = KANTrainer(model, config)
    history = trainer.train(train_loader, val_loader, verbose=False)
    # Early stopping is configured - should run at most 5 epochs
    assert history.total_epochs <= 5
    assert len(history.val_losses) == history.total_epochs


def test_kan_trainer_gradient_clipping():
    model = KAN([2, 4, 1])
    train_loader = make_regression_data(n=64, input_dim=2)
    config = TrainingConfig(epochs=2, clip_grad_norm=1.0)
    trainer = KANTrainer(model, config)
    history = trainer.train(train_loader, verbose=False)
    assert history.total_epochs == 2
    # Gradient clipping should prevent exploding gradients
    # Just ensure training completes without error


def test_kan_trainer_verbose_false(capsys):
    model = KAN([2, 4, 1])
    train_loader = make_regression_data(n=64, input_dim=2)
    trainer = KANTrainer(model, TrainingConfig(epochs=2))
    history = trainer.train(train_loader, verbose=False)
    captured = capsys.readouterr()
    # No output when verbose=False
    assert "Epoch" not in captured.out


def test_kan_trainer_loss_decreases():
    model = KAN([2, 8, 1])
    train_loader = make_regression_data(n=128, input_dim=2, noise=0.01)
    config = TrainingConfig(epochs=5, lr=1e-2)
    trainer = KANTrainer(model, config)
    history = trainer.train(train_loader, verbose=False)
    assert history.total_epochs == 5
    # Final loss should be lower than initial loss
    assert history.train_losses[-1] < history.train_losses[0]
