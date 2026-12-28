from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

STEP_LEVELS: tuple[int, ...] = (1, 10, 50, 100, 500, 1000, 5000)
LR_FACTORS: tuple[float, ...] = (1.05, 1.15, 1.25, 1.5, 2.0, 5.0)


@dataclass
class ControlSnapshot:
    epoch: int = 0
    target_epochs: int = 10000
    zoom_idx: int = 3
    step_size: int = STEP_LEVELS[3]
    lr: float = 3e-4
    paused: bool = False
    quit_requested: bool = False
    running: bool = False
    best_val: float = float("inf")
    best_epoch: int = 0
    last_train_loss: Optional[float] = None
    last_val_loss: Optional[float] = None
    epochs_per_sec: float = 0.0
    pending_commands: int = 0
    last_message: str = "idle"
    error: Optional[str] = None
