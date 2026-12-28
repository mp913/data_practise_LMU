from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import torch

from .checkpoints import AsyncCheckpointWriter
from .controller import LiveTrainController
from .trainer import BackgroundTrainer
from .window import LiveControlWindow


def launch_live_training(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    criterion: Callable[..., torch.Tensor],
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    mask_tr: Optional[torch.Tensor] = None,
    mask_va: Optional[torch.Tensor] = None,
    epochs: int = 10000,
    zoom_idx: int = 3,
    log_interval: int = 500,
    val_interval: int = 10,
    use_amp: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    save_dir: Optional[Path] = None,
    status_file: Optional[Path] = None,
    window_mainloop: bool = False,
    enable_terminal_keys: bool = False,
) -> BackgroundTrainer:
    init_lr = float(optimizer.param_groups[0]["lr"])
    controller = LiveTrainController(epochs=epochs, zoom_idx=zoom_idx, lr=init_lr)
    if enable_terminal_keys:
        controller.start_terminal_listener()

    ckpt_writer = AsyncCheckpointWriter(save_dir=save_dir, max_workers=1)
    trainer = BackgroundTrainer(
        controller=controller,
        ckpt_writer=ckpt_writer,
        status_file=status_file,
    )
    trainer.start(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        X_tr=X_tr,
        y_tr=y_tr,
        X_va=X_va,
        y_va=y_va,
        mask_tr=mask_tr,
        mask_va=mask_va,
        log_interval=log_interval,
        val_interval=val_interval,
        use_amp=use_amp,
        dtype=dtype,
    )

    win = LiveControlWindow(controller=controller, owns_mainloop=window_mainloop)
    win.start()
    return trainer
