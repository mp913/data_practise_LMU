from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Optional

import torch

from .checkpoints import AsyncCheckpointWriter
from .controller import LiveTrainController


class BackgroundTrainer:
    """Owns the PyTorch training thread, async checkpointing, and JSON status dumps."""

    def __init__(
        self,
        controller: LiveTrainController,
        ckpt_writer: Optional[AsyncCheckpointWriter] = None,
        status_file: Optional[Path] = None,
    ) -> None:
        self.controller = controller
        self.ckpt_writer = ckpt_writer or AsyncCheckpointWriter()
        self.status_file = Path(status_file) if status_file is not None else None
        self._thread: Optional[threading.Thread] = None
        self.best_state_cpu: Optional[dict[str, torch.Tensor]] = None
        self.best_val: float = float("inf")

    def _write_status(self) -> None:
        if self.status_file is None:
            return
        snap = self.controller.get_snapshot()
        tmp = self.status_file.with_suffix(".tmp")
        self.status_file.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(asdict(snap), indent=2), encoding="utf-8")
        os.replace(tmp, self.status_file)

    def start(
        self,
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
        log_interval: int = 500,
        val_interval: int = 10,
        use_amp: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        sync_scheduler_with_manual_lr: bool = True,
    ) -> threading.Thread:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("Training thread is already running")

        def _worker() -> None:
            dev = next(model.parameters()).device
            ctrl = self.controller
            ctrl.mark_started()

            best_val = float("inf")
            best_epoch = 0
            best_state_cpu: Optional[dict[str, torch.Tensor]] = None
            epoch = 0
            manual_lr_override = False

            def _save_current(tag: str) -> None:
                cpu_sd = self.ckpt_writer.clone_to_cpu(model.state_dict())
                snap = ctrl.get_snapshot()
                self.ckpt_writer.submit(
                    cpu_sd,
                    tag=tag,
                    metadata={
                        "epoch": snap.epoch,
                        "lr": snap.lr,
                        "best_val": best_val,
                        "best_epoch": best_epoch,
                    },
                )

            try:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                run_t0 = time.perf_counter()
                win_t0 = run_t0
                win_epochs = 0

                while True:
                    if ctrl.wait_while_paused(optimizer=optimizer, scheduler=scheduler):
                        break

                    flags = ctrl.drain_commands(
                        optimizer=optimizer,
                        scheduler=scheduler,
                        on_manual_save=lambda: _save_current(f"manual_ep_{epoch:06d}"),
                    )
                    if flags["quit"]:
                        break
                    if flags["lr_changed"]:
                        manual_lr_override = True

                    snap = ctrl.get_snapshot()
                    if epoch >= snap.target_epochs and not flags["step_once"]:
                        break

                    epoch += 1
                    win_epochs += 1

                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp and dev.type == "cuda"):
                        tr_loss_t = criterion(model(X_tr), y_tr, mask=mask_tr)
                    tr_loss_t.backward()
                    optimizer.step()

                    if scheduler is not None and not manual_lr_override:
                        scheduler.step()
                    elif scheduler is not None and not sync_scheduler_with_manual_lr:
                        scheduler.step()

                    cur_lr = float(optimizer.param_groups[0]["lr"])
                    tr_loss_val = float(tr_loss_t.detach())

                    va_loss_val: Optional[float] = None
                    if epoch % max(1, val_interval) == 0 or epoch == 1:
                        model.eval()
                        with torch.no_grad(), torch.amp.autocast(
                            "cuda", dtype=dtype, enabled=use_amp and dev.type == "cuda"
                        ):
                            va_loss_t = criterion(model(X_va), y_va, mask=mask_va)
                        va_loss_val = float(va_loss_t.detach())
                        if va_loss_val == va_loss_val and va_loss_val < best_val:
                            best_val = va_loss_val
                            best_epoch = epoch
                            best_state_cpu = self.ckpt_writer.clone_to_cpu(model.state_dict())
                            self.best_val = best_val
                            self.best_state_cpu = best_state_cpu

                    if epoch % log_interval == 0 or epoch == 1:
                        if dev.type == "cuda":
                            torch.cuda.synchronize()
                        now = time.perf_counter()
                        eps = win_epochs / max(now - win_t0, 1e-9)
                        win_t0 = now
                        win_epochs = 0

                        ctrl.update_telemetry(
                            epoch=epoch,
                            lr=cur_lr,
                            train_loss=tr_loss_val,
                            val_loss=va_loss_val,
                            best_val=best_val,
                            best_epoch=best_epoch,
                            epochs_per_sec=eps,
                        )
                        self._write_status()

                        va_str = f"{va_loss_val:.6f}" if va_loss_val is not None else "skipped"
                        target_ep = ctrl.get_snapshot().target_epochs
                        print(
                            f"[{epoch}/{target_ep}] lr={cur_lr:.2e} "
                            f"train={tr_loss_val:.6f} val={va_str} "
                            f"best={best_val:.6f}@{best_epoch} | {eps:,.1f} ep/s"
                        )
                    else:
                        ctrl.update_telemetry(
                            epoch=epoch,
                            lr=cur_lr,
                            train_loss=tr_loss_val,
                            val_loss=va_loss_val,
                            best_val=best_val,
                            best_epoch=best_epoch,
                        )

                self.ckpt_writer.flush()

                if best_state_cpu is not None:
                    model.load_state_dict({k: v.to(dev) for k, v in best_state_cpu.items()})
                    _save_current("best_final")
                    self.ckpt_writer.flush()

                if dev.type == "cuda":
                    torch.cuda.synchronize()
                total_s = time.perf_counter() - run_t0
                self._write_status()
                print(f"[DONE] best_val={best_val:.6f} @ epoch {best_epoch} | total_s={total_s:.2f}")
                ctrl.mark_finished(error=None)

            except Exception as exc:
                self._write_status()
                ctrl.mark_finished(error=f"{type(exc).__name__}: {exc}")
                raise

        self._thread = threading.Thread(target=_worker, name="ffn-train-worker", daemon=True)
        self._thread.start()
        return self._thread

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self.ckpt_writer.flush()

    def close(self) -> None:
        self.controller.stop_terminal_listener()
        self.ckpt_writer.shutdown(wait=True)
