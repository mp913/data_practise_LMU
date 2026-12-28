from __future__ import annotations

import os
import queue
import threading
import time
from dataclasses import asdict
from typing import Any, Callable, Optional

import torch

from .state import LR_FACTORS, STEP_LEVELS, ControlSnapshot


class LiveTrainController:
    """Thread-safe command queue + events + telemetry for live FFN training."""

    def __init__(
        self,
        epochs: int = 10000,
        zoom_idx: int = 3,
        lr: float = 3e-4,
        min_lr: float = 1e-7,
        max_lr: float = 1e-1,
        log_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._state_lock = threading.RLock()
        self._cmd_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

        self._unpaused_event = threading.Event()
        self._unpaused_event.set()
        self._stop_event = threading.Event()
        self._done_event = threading.Event()
        self._done_event.set()

        self._log_cb = log_callback or print
        self._min_lr = min_lr
        self._max_lr = max_lr

        clamped_zoom = max(0, min(len(STEP_LEVELS) - 1, int(zoom_idx)))
        self._snapshot = ControlSnapshot(
            epoch=0,
            target_epochs=max(1, int(epochs)),
            zoom_idx=clamped_zoom,
            step_size=STEP_LEVELS[clamped_zoom],
            lr=float(lr),
            paused=False,
            quit_requested=False,
            running=False,
        )

        self._kbd_stop = threading.Event()
        self._kbd_thread: Optional[threading.Thread] = None

    def _emit(self, msg: str) -> None:
        with self._state_lock:
            self._snapshot.last_message = msg
        self._log_cb(msg)

    def mark_started(self) -> None:
        with self._state_lock:
            self._stop_event.clear()
            self._unpaused_event.set()
            self._done_event.clear()
            self._snapshot.running = True
            self._snapshot.quit_requested = False
            self._snapshot.paused = False
            self._snapshot.error = None

    def mark_finished(self, error: Optional[str] = None) -> None:
        with self._state_lock:
            self._snapshot.running = False
            self._snapshot.error = error
        self._done_event.set()

    def enqueue(self, cmd: str, payload: Any = None) -> None:
        self._cmd_queue.put((cmd, payload))
        if cmd in ("quit", "step_once"):
            self._unpaused_event.set()

    def handle_key(self, key: str) -> None:
        if key == " ":
            self.enqueue("pause")
        elif key == "c":
            self.enqueue("resume")
        elif key == "q":
            self.enqueue("quit")
        elif key in ("-", "_"):
            self.enqueue("zoom_out")
        elif key in ("+", "="):
            self.enqueue("zoom_in")
        elif key == "ArrowLeft":
            self.enqueue("adj_epochs", -1)
        elif key == "ArrowRight":
            self.enqueue("adj_epochs", +1)
        elif key == "ArrowUp":
            self.enqueue("adj_lr", +1)
        elif key == "ArrowDown":
            self.enqueue("adj_lr", -1)
        elif key == "s":
            self.enqueue("save_ckpt")
        elif key == "n":
            self.enqueue("step_once")

    def drain_commands(
        self,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        on_manual_save: Optional[Callable[[], None]] = None,
    ) -> dict[str, bool]:
        flags = {"quit": False, "step_once": False, "lr_changed": False}
        while True:
            try:
                cmd, payload = self._cmd_queue.get_nowait()
            except queue.Empty:
                break

            with self._state_lock:
                snap = self._snapshot
                step = STEP_LEVELS[snap.zoom_idx]

                if cmd == "pause":
                    snap.paused = True
                    self._unpaused_event.clear()
                    self._emit(f"[CTRL @{snap.epoch}] PAUSED (c: resume, n: +1 step, q: quit)")

                elif cmd == "resume":
                    snap.paused = False
                    self._unpaused_event.set()
                    self._emit(f"[CTRL @{snap.epoch}] RESUMED")

                elif cmd == "quit":
                    snap.quit_requested = True
                    snap.paused = False
                    self._stop_event.set()
                    self._unpaused_event.set()
                    flags["quit"] = True
                    self._emit(f"[CTRL @{snap.epoch}] QUIT requested")

                elif cmd == "zoom_out":
                    snap.zoom_idx = min(len(STEP_LEVELS) - 1, snap.zoom_idx + 1)
                    snap.step_size = STEP_LEVELS[snap.zoom_idx]
                    self._emit(f"[CTRL] zoom out -> step={snap.step_size:,}")

                elif cmd == "zoom_in":
                    snap.zoom_idx = max(0, snap.zoom_idx - 1)
                    snap.step_size = STEP_LEVELS[snap.zoom_idx]
                    self._emit(f"[CTRL] zoom in -> step={snap.step_size:,}")

                elif cmd == "adj_epochs":
                    direction = int(payload or 0)
                    snap.target_epochs = max(snap.epoch + 1, snap.target_epochs + direction * step)
                    if scheduler is not None and hasattr(scheduler, "T_max"):
                        scheduler.T_max = max(snap.epoch + 1, snap.target_epochs)
                    self._emit(
                        f"[CTRL] target_epochs -> {snap.target_epochs:,} "
                        f"({'+' if direction >= 0 else '-'}{step:,})"
                    )

                elif cmd == "set_epochs":
                    new_ep = max(snap.epoch + 1, int(payload))
                    snap.target_epochs = new_ep
                    if scheduler is not None and hasattr(scheduler, "T_max"):
                        scheduler.T_max = new_ep
                    self._emit(f"[CTRL] target_epochs -> {snap.target_epochs:,}")

                elif cmd == "adj_lr":
                    direction = 1 if (payload or 0) >= 0 else -1
                    factor = LR_FACTORS[min(snap.zoom_idx, len(LR_FACTORS) - 1)]
                    next_lr = snap.lr * factor if direction > 0 else snap.lr / factor
                    next_lr = max(self._min_lr, min(self._max_lr, next_lr))
                    snap.lr = next_lr
                    if optimizer is not None:
                        for group in optimizer.param_groups:
                            group["lr"] = next_lr
                    flags["lr_changed"] = True
                    self._emit(f"[CTRL] lr -> {next_lr:.3e}")

                elif cmd == "set_lr":
                    next_lr = max(self._min_lr, min(self._max_lr, float(payload)))
                    snap.lr = next_lr
                    if optimizer is not None:
                        for group in optimizer.param_groups:
                            group["lr"] = next_lr
                    flags["lr_changed"] = True
                    self._emit(f"[CTRL] lr -> {next_lr:.3e}")

                elif cmd == "step_once":
                    flags["step_once"] = True
                    snap.target_epochs = max(snap.target_epochs, snap.epoch + 1)
                    self._emit(f"[CTRL] single step -> {snap.epoch + 1}")

                elif cmd == "save_ckpt":
                    if on_manual_save is not None:
                        on_manual_save()
                    self._emit(f"[CTRL @{snap.epoch}] manual checkpoint queued")

        return flags

    def wait_while_paused(
        self,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        poll_interval: float = 0.1,
    ) -> bool:
        while True:
            if self._stop_event.is_set():
                return True
            flags = self.drain_commands(optimizer=optimizer, scheduler=scheduler)
            if flags["quit"]:
                return True
            with self._state_lock:
                is_paused = self._snapshot.paused
            if not is_paused or flags["step_once"]:
                return False
            self._unpaused_event.wait(timeout=poll_interval)

    def update_telemetry(
        self,
        *,
        epoch: Optional[int] = None,
        lr: Optional[float] = None,
        train_loss: Optional[float] = None,
        val_loss: Optional[float] = None,
        best_val: Optional[float] = None,
        best_epoch: Optional[int] = None,
        epochs_per_sec: Optional[float] = None,
    ) -> None:
        with self._state_lock:
            snap = self._snapshot
            if epoch is not None:
                snap.epoch = epoch
            if lr is not None:
                snap.lr = lr
            if train_loss is not None:
                snap.last_train_loss = train_loss
            if val_loss is not None:
                snap.last_val_loss = val_loss
            if best_val is not None:
                snap.best_val = best_val
            if best_epoch is not None:
                snap.best_epoch = best_epoch
            if epochs_per_sec is not None:
                snap.epochs_per_sec = epochs_per_sec

    def get_snapshot(self) -> ControlSnapshot:
        with self._state_lock:
            snap = ControlSnapshot(**asdict(self._snapshot))
            snap.pending_commands = self._cmd_queue.qsize()
            return snap

    def wait_until_done(self, timeout: Optional[float] = None) -> bool:
        return self._done_event.wait(timeout=timeout)

    def start_terminal_listener(self) -> None:
        if self._kbd_thread is not None and self._kbd_thread.is_alive():
            return
        self._kbd_stop.clear()

        def _reader() -> None:
            if os.name == "nt":
                import msvcrt

                while not self._kbd_stop.is_set():
                    if msvcrt.kbhit():
                        ch = msvcrt.getwch()
                        if ch in ("\x00", "\xe0"):
                            code = msvcrt.getwch()
                            mapping = {
                                "K": "ArrowLeft",
                                "M": "ArrowRight",
                                "H": "ArrowUp",
                                "P": "ArrowDown",
                            }
                            if code in mapping:
                                self.handle_key(mapping[code])
                        else:
                            self.handle_key(ch)
                    else:
                        time.sleep(0.05)
                return

            import select
            import sys
            import termios
            import tty

            if not sys.stdin.isatty():
                return
            fd = sys.stdin.fileno()
            old_attrs = termios.tcgetattr(fd)
            try:
                tty.setcbreak(fd)
                while not self._kbd_stop.is_set():
                    rlist, _, _ = select.select([fd], [], [], 0.1)
                    if not rlist:
                        continue
                    ch = os.read(fd, 1).decode("utf-8", errors="ignore")
                    if ch == "\x1b":
                        seq = os.read(fd, 2).decode("utf-8", errors="ignore")
                        arrows = {
                            "[D": "ArrowLeft",
                            "[C": "ArrowRight",
                            "[A": "ArrowUp",
                            "[B": "ArrowDown",
                        }
                        if seq in arrows:
                            self.handle_key(arrows[seq])
                    elif ch:
                        self.handle_key(ch)
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)

        self._kbd_thread = threading.Thread(target=_reader, name="kbd-listener", daemon=True)
        self._kbd_thread.start()

    def stop_terminal_listener(self) -> None:
        self._kbd_stop.set()
        if self._kbd_thread is not None:
            self._kbd_thread.join(timeout=0.5)
