"""Polite resource usage: check what else is running, pick a device, lower our priority.

Rule 0 of this project: never touch processes we did not start. This module only
*reads* system state (nvidia-smi, process list) and only changes the priority of
the current process.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "logs" / "resource_check.txt"


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except Exception as e:  # noqa: BLE001
        return f"<{cmd[0]} unavailable: {e}>"


def resource_check(tag: str) -> str:
    """Append a snapshot of GPU / SLURM / python processes to logs/resource_check.txt."""
    out = [f"===== {time.strftime('%Y-%m-%d %H:%M:%S')}  [{tag}] ====="]
    out.append(_run(["nvidia-smi"]) if shutil.which("nvidia-smi") else "<nvidia-smi not found>")
    if shutil.which("squeue"):
        out.append(_run(["squeue", "-u", os.environ.get("USER", "")]))
    else:
        out.append("<no SLURM (squeue not found)>")
    try:
        import psutil

        rows = []
        for p in psutil.process_iter(["pid", "ppid", "name", "cmdline"]):
            if "python" in (p.info["name"] or "").lower():
                cmd = " ".join(p.info["cmdline"] or [])[:160]
                mine = " (this process)" if p.info["pid"] == os.getpid() else ""
                rows.append(f"pid={p.info['pid']} ppid={p.info['ppid']}{mine} {cmd}")
        out.append("python processes:\n" + "\n".join(rows))
    except Exception as e:  # noqa: BLE001
        out.append(f"<psutil unavailable: {e}>")
    text = "\n".join(out) + "\n\n"
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(text)
    return text


def lower_own_priority() -> None:
    """Equivalent of `nice -n 19`, applied only to this process."""
    try:
        import psutil

        p = psutil.Process(os.getpid())
        if sys.platform == "win32":
            p.nice(psutil.IDLE_PRIORITY_CLASS)
        else:
            p.nice(19)
    except Exception as e:  # noqa: BLE001
        print(f"could not lower priority: {e}")


def pick_device(mem_fraction: float = 0.25, min_free_gb: float = 2.0, force_cpu: bool = False):
    """Choose a device that does not disturb other GPU jobs.

    - no GPU, or less than `min_free_gb` free -> CPU
    - GPU shared with another job -> cap this process at `mem_fraction` of VRAM
    Returns (device_str, note).
    """
    import torch

    if force_cpu or not torch.cuda.is_available():
        return "cpu", "CPU (no CUDA or forced)"
    best, best_free = None, -1
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        if free > best_free:
            best, best_free = i, free
    total = torch.cuda.get_device_properties(best).total_memory
    free_gb = best_free / 2**30
    if free_gb < min_free_gb:
        return "cpu", f"CPU fallback: only {free_gb:.1f} GB free VRAM"
    used_by_others = (total - best_free) / total > 0.10
    if used_by_others:
        torch.cuda.set_per_process_memory_fraction(mem_fraction, best)
        note = f"cuda:{best} shared ({free_gb:.1f} GB free) -> capped at {mem_fraction:.0%} of VRAM"
    else:
        note = f"cuda:{best} ({free_gb:.1f} GB free)"
    return f"cuda:{best}", note


if __name__ == "__main__":
    print(resource_check(sys.argv[1] if len(sys.argv) > 1 else "manual"))
