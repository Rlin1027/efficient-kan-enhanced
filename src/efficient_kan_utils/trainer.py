import torch
import time
from dataclasses import dataclass, field
from typing import Optional, Callable, List, Dict, Tuple


@dataclass
class TrainingConfig:
    """Configuration for KAN training."""
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 10
    reg_weight: float = 1e-5
    reg_activation: float = 1.0
    reg_entropy: float = 1.0
    grid_update_freq: int = 0  # 0 = disabled, N = update every N epochs
    scheduler_gamma: float = 0.0  # 0 = no scheduler, >0 = ExponentialLR gamma
    early_stopping_patience: int = 0  # 0 = disabled
    clip_grad_norm: float = 0.0  # 0 = disabled


class TrainingHistory:
    """Stores training history metrics."""

    def __init__(self):
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.train_accuracies: List[float] = []
        self.val_accuracies: List[float] = []
        self.learning_rates: List[float] = []
        self.epoch_times: List[float] = []
        self.reg_losses: List[float] = []

    @property
    def best_val_loss(self) -> float:
        return min(self.val_losses) if self.val_losses else float('inf')

    @property
    def best_val_accuracy(self) -> float:
        return max(self.val_accuracies) if self.val_accuracies else 0.0

    @property
    def total_time(self) -> float:
        return sum(self.epoch_times)

    @property
    def total_epochs(self) -> int:
        return len(self.train_losses)

    def summary(self) -> str:
        """Return formatted training summary."""
        lines = [
            "═" * 50,
            "Training Summary",
            "═" * 50,
            f"Total epochs: {self.total_epochs}",
            f"Total time: {self.total_time:.1f}s",
        ]
        if self.train_losses:
            lines.append(f"Final train loss: {self.train_losses[-1]:.6f}")
        if self.val_losses:
            lines.append(f"Best val loss: {self.best_val_loss:.6f}")
        if self.val_accuracies:
            lines.append(f"Best val accuracy: {self.best_val_accuracy:.4f}")
        lines.append("═" * 50)
        return "\n".join(lines)

    def to_dict(self) -> Dict:
        """Export as serializable dict."""
        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "train_accuracies": self.train_accuracies,
            "val_accuracies": self.val_accuracies,
            "learning_rates": self.learning_rates,
            "epoch_times": self.epoch_times,
            "reg_losses": self.reg_losses,
        }


class KANTrainer:
    """Configurable training loop for KAN models.

    Usage:
        model = KAN([784, 64, 10])
        trainer = KANTrainer(model, TrainingConfig(lr=1e-3, epochs=10))
        history = trainer.train(train_loader, val_loader, criterion=nn.CrossEntropyLoss())
        print(history.summary())
    """

    def __init__(self, model, config: TrainingConfig = None):
        self.model = model
        self.config = config or TrainingConfig()
        self.device = next(model.parameters()).device
        self._setup_optimizer()

    def _setup_optimizer(self):
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        self.scheduler = None
        if self.config.scheduler_gamma > 0:
            self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
                self.optimizer, gamma=self.config.scheduler_gamma
            )

    def train_epoch(self, train_loader, criterion, epoch: int = 0) -> Tuple[float, float, float]:
        """Train one epoch. Returns (avg_loss, avg_accuracy, avg_reg_loss)."""
        self.model.train()
        total_loss = 0.0
        total_reg = 0.0
        total_correct = 0
        total_samples = 0

        update_grid = (self.config.grid_update_freq > 0 and
                       epoch % self.config.grid_update_freq == 0)

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(batch_x, update_grid=update_grid)
            loss = criterion(output, batch_y)

            reg_loss = torch.tensor(0.0, device=self.device)
            if self.config.reg_weight > 0:
                reg_loss = self.model.regularization_loss(
                    self.config.reg_activation, self.config.reg_entropy
                )
                loss = loss + self.config.reg_weight * reg_loss

            loss.backward()

            if self.config.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.clip_grad_norm
                )

            self.optimizer.step()

            total_loss += loss.item() * batch_x.size(0)
            total_reg += reg_loss.item() * batch_x.size(0)
            # Accuracy for classification
            if output.dim() >= 2 and output.size(-1) > 1:
                preds = output.argmax(dim=-1)
                total_correct += (preds == batch_y).sum().item()
            total_samples += batch_x.size(0)

            update_grid = False  # Only update on first batch of designated epoch

        avg_loss = total_loss / max(total_samples, 1)
        avg_acc = total_correct / max(total_samples, 1)
        avg_reg = total_reg / max(total_samples, 1)
        return avg_loss, avg_acc, avg_reg

    @torch.no_grad()
    def evaluate(self, val_loader, criterion) -> Tuple[float, float]:
        """Evaluate on validation set. Returns (avg_loss, avg_accuracy)."""
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            output = self.model(batch_x)
            loss = criterion(output, batch_y)
            total_loss += loss.item() * batch_x.size(0)
            if output.dim() >= 2 and output.size(-1) > 1:
                preds = output.argmax(dim=-1)
                total_correct += (preds == batch_y).sum().item()
            total_samples += batch_x.size(0)

        avg_loss = total_loss / max(total_samples, 1)
        avg_acc = total_correct / max(total_samples, 1)
        return avg_loss, avg_acc

    def train(self, train_loader, val_loader=None, criterion=None,
              verbose: bool = True) -> TrainingHistory:
        """Full training loop. Returns TrainingHistory."""
        if criterion is None:
            criterion = torch.nn.MSELoss()

        history = TrainingHistory()
        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(self.config.epochs):
            start = time.time()

            train_loss, train_acc, reg_loss = self.train_epoch(train_loader, criterion, epoch)
            elapsed = time.time() - start

            history.train_losses.append(train_loss)
            history.train_accuracies.append(train_acc)
            history.reg_losses.append(reg_loss)
            history.epoch_times.append(elapsed)
            history.learning_rates.append(self.optimizer.param_groups[0]['lr'])

            if val_loader is not None:
                val_loss, val_acc = self.evaluate(val_loader, criterion)
                history.val_losses.append(val_loss)
                history.val_accuracies.append(val_acc)

                # Early stopping check
                if self.config.early_stopping_patience > 0:
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= self.config.early_stopping_patience:
                            if verbose:
                                print(f"Early stopping at epoch {epoch+1}")
                            break

            if self.scheduler is not None:
                self.scheduler.step()

            if verbose:
                msg = f"Epoch {epoch+1}/{self.config.epochs} | loss={train_loss:.4f}"
                if train_acc > 0:
                    msg += f" acc={train_acc:.4f}"
                if val_loader is not None:
                    msg += f" | val_loss={history.val_losses[-1]:.4f}"
                    if history.val_accuracies[-1] > 0:
                        msg += f" val_acc={history.val_accuracies[-1]:.4f}"
                msg += f" | {elapsed:.1f}s"
                print(msg)

        return history
