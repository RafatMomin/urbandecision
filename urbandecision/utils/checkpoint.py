"""Crash-safe checkpointing with full RNG state, plus SIGTERM/SIGINT handling."""
from __future__ import annotations

import os
import random
import signal
from pathlib import Path

import numpy as np
import torch


def rng_state() -> dict:
    st = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(st["cuda"])
        except RuntimeError:
            pass  # different device count; CPU-side state is still restored


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(obj: dict, path: Path) -> None:
    """Write to a temp file then os.replace, so a kill mid-save cannot corrupt `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_checkpoint(path: Path, device="cpu") -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    return torch.load(path, map_location=device, weights_only=False)


class StopFlag:
    """Installs SIGINT/SIGTERM (and SIGBREAK on Windows) handlers that set a flag.

    Training loops check `flag.stop` every step, save a checkpoint and exit cleanly.
    """

    def __init__(self):
        self.stop = False
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            sig = getattr(signal, name, None)
            if sig is not None:
                try:
                    signal.signal(sig, self._handler)
                except (ValueError, OSError):
                    pass

    def _handler(self, signum, frame):
        print(f"[signal {signum}] saving checkpoint and exiting...", flush=True)
        self.stop = True
