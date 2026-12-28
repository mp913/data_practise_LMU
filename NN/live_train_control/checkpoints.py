from __future__ import annotations

import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import torch


class AsyncCheckpointWriter:
    """Offloads CPU state_dict cloning and atomic disk writes to a background pool."""

    def __init__(self, save_dir: Optional[Path] = None, max_workers: int = 1) -> None:
        self.save_dir = Path(save_dir) if save_dir is not None else None
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="ckpt-io",
        )
        self._io_lock = threading.Lock()
        self._futures: list[Future[Path | None]] = []

    @staticmethod
    def clone_to_cpu(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in state_dict.items()}

    def submit(
        self,
        cpu_state: dict[str, torch.Tensor],
        tag: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Future[Path | None]:
        def _write() -> Path | None:
            if self.save_dir is None:
                return None
            with self._io_lock:
                self.save_dir.mkdir(parents=True, exist_ok=True)
                out_path = self.save_dir / f"{tag}.pt"
                tmp_path = self.save_dir / f".{tag}.pt.tmp"
                payload = {"state_dict": cpu_state, "metadata": metadata or {}}
                torch.save(payload, tmp_path)
                os.replace(tmp_path, out_path)
                return out_path

        fut = self._executor.submit(_write)
        self._futures = [f for f in self._futures if not f.done()]
        self._futures.append(fut)
        return fut

    def flush(self, timeout: Optional[float] = None) -> None:
        for fut in list(self._futures):
            fut.result(timeout=timeout)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)
