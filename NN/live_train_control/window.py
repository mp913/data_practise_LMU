from __future__ import annotations

import threading
try:
    import tkinter as tk
    from tkinter import ttk
    TK_AVAILABLE = True
except ModuleNotFoundError:
    tk = None  # type: ignore[assignment]
    ttk = None  # type: ignore[assignment]
    TK_AVAILABLE = False
from typing import Optional

from .controller import LiveTrainController


class LiveControlWindow:
    """Separate OS window bound to a LiveTrainController via its command queue."""

    def __init__(
        self,
        controller: LiveTrainController,
        title: str = "FFN Live Training Control",
        poll_ms: int = 150,
        owns_mainloop: bool = False,
    ) -> None:
        self.controller = controller
        self.title = title
        self.poll_ms = poll_ms
        self.owns_mainloop = owns_mainloop

        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self.root: Optional[tk.Tk] = None

    def _build_ui(self, root: tk.Tk) -> None:
        root.title(self.title)
        root.geometry("580x270")

        outer = ttk.Frame(root, padding=14)
        outer.pack(fill="both", expand=True)

        status_var = tk.StringVar(value="Status: IDLE")
        metrics_var = tk.StringVar(value="Epoch: 0 / 10,000 | Step: 100 | LR: 3.00e-04")
        losses_var = tk.StringVar(value="Train: - | Val: - | Best: - | Speed: 0.0 ep/s")
        msg_var = tk.StringVar(value="Last: idle")

        ttk.Label(outer, textvariable=status_var, font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        ttk.Label(outer, textvariable=metrics_var, font=("TkConsolas", 10)).pack(anchor="w", pady=(6, 2))
        ttk.Label(outer, textvariable=losses_var, font=("TkConsolas", 10)).pack(anchor="w", pady=(0, 6))
        ttk.Label(outer, textvariable=msg_var, foreground="#555555").pack(anchor="w", pady=(0, 10))

        row1 = ttk.Frame(outer)
        row1.pack(fill="x", pady=3)
        ttk.Button(row1, text="Pause [Space]", command=lambda: self.controller.enqueue("pause")).pack(side="left", padx=2)
        ttk.Button(row1, text="Continue [c]", command=lambda: self.controller.enqueue("resume")).pack(side="left", padx=2)
        ttk.Button(row1, text="Step +1 [n]", command=lambda: self.controller.enqueue("step_once")).pack(side="left", padx=2)
        ttk.Button(row1, text="Save [s]", command=lambda: self.controller.enqueue("save_ckpt")).pack(side="left", padx=2)
        ttk.Button(row1, text="Quit [q]", command=lambda: self.controller.enqueue("quit")).pack(side="right", padx=2)

        row2 = ttk.Frame(outer)
        row2.pack(fill="x", pady=6)
        ttk.Button(row2, text="- Zoom Out", command=lambda: self.controller.enqueue("zoom_out")).pack(side="left", padx=2)
        ttk.Button(row2, text="+ Zoom In", command=lambda: self.controller.enqueue("zoom_in")).pack(side="left", padx=2)
        ttk.Button(row2, text="<- Epochs -", command=lambda: self.controller.enqueue("adj_epochs", -1)).pack(side="left", padx=2)
        ttk.Button(row2, text="Epochs + ->", command=lambda: self.controller.enqueue("adj_epochs", +1)).pack(side="left", padx=2)
        ttk.Button(row2, text="v LR", command=lambda: self.controller.enqueue("adj_lr", -1)).pack(side="left", padx=2)
        ttk.Button(row2, text="^ LR", command=lambda: self.controller.enqueue("adj_lr", +1)).pack(side="left", padx=2)

        ttk.Label(
            outer,
            text="Keys: Space=pause  c=continue  q=quit  s=save  n=step  +/- = zoom step  Left/Right = epochs  Up/Down = lr",
            foreground="#333333",
            wraplength=548,
        ).pack(anchor="w", pady=(10, 0))

        def on_key(event: tk.Event) -> None:
            sym = event.keysym
            ch = event.char
            key_map = {
                "space": " ",
                "Left": "ArrowLeft",
                "Right": "ArrowRight",
                "Up": "ArrowUp",
                "Down": "ArrowDown",
            }
            if sym in key_map:
                self.controller.handle_key(key_map[sym])
            elif ch in ("c", "q", "s", "n", "+", "=", "-", "_"):
                self.controller.handle_key(ch)

        root.bind("<KeyPress>", on_key)

        def refresh() -> None:
            if not root.winfo_exists():
                return
            snap = self.controller.get_snapshot()
            state_txt = (
                "QUIT"
                if snap.quit_requested
                else ("PAUSED" if snap.paused else ("RUNNING" if snap.running else "IDLE"))
            )
            status_var.set(f"Status: {state_txt}")
            metrics_var.set(
                f"Epoch: {snap.epoch:,} / {snap.target_epochs:,} | "
                f"Step: {snap.step_size:,} | LR: {snap.lr:.2e}"
            )
            tr = f"{snap.last_train_loss:.6f}" if snap.last_train_loss is not None else "-"
            va = f"{snap.last_val_loss:.6f}" if snap.last_val_loss is not None else "-"
            best = f"{snap.best_val:.6f}@{snap.best_epoch}" if snap.best_epoch else "-"
            losses_var.set(f"Train: {tr} | Val: {va} | Best: {best} | Speed: {snap.epochs_per_sec:.1f} ep/s")
            msg_var.set(f"Last: {snap.last_message} (q={snap.pending_commands})")
            root.after(self.poll_ms, refresh)

        def on_close() -> None:
            self.controller.enqueue("pause")
            root.destroy()

        root.protocol("WM_DELETE_WINDOW", on_close)
        root.after(self.poll_ms, refresh)
        root.focus_force()

    def start(self) -> None:
        if not TK_AVAILABLE:
            raise RuntimeError('tkinter is not installed in this Python environment; use terminal keys or host GUI')
        if self.owns_mainloop:
            root = tk.Tk()
            self.root = root
            self._build_ui(root)
            self._ready.set()
            root.mainloop()
            return

        if self._thread is not None and self._thread.is_alive():
            return

        def _ui_thread() -> None:
            root = tk.Tk()
            self.root = root
            self._build_ui(root)
            self._ready.set()
            try:
                root.mainloop()
            finally:
                self.root = None

        self._thread = threading.Thread(target=_ui_thread, name="tk-control-ui", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3.0)

    def close(self) -> None:
        root = self.root
        if root is not None:
            try:
                root.after(0, root.destroy)
            except tk.TclError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
