"""Pipeline state tracking: progress.json (machine readable) + PROGRESS.md (human readable).

Every phase has a status in {pending, running, done, failed} and an optional
last checkpoint path / note. Both files are rewritten atomically.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JSON_PATH = ROOT / "progress.json"
MD_PATH = ROOT / "PROGRESS.md"

PHASES = [
    ("phase0_setup", "Setup: venv, resource check, repo skeleton"),
    ("phase1_literature", "Literature check -> docs/related_work.md"),
    ("phase2_data", "Download + clean NYC TLC data -> data/processed/"),
    ("phase3_simulator", "Gymnasium dispatch simulator + tests"),
    ("phase4_offline_data", "Behavior-policy trajectories (D4RL format)"),
    ("phase5_train", "Train BC / CQL / DT / OC-DT (3 seeds each)"),
    ("phase6_eval", "Evaluate all methods on all splits, figures, tables"),
    ("phase7_push", "Repo polish + push to GitHub"),
    ("phase8_profile", "Profile README section + animated SVG"),
]


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load() -> dict:
    if JSON_PATH.exists():
        state = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    else:
        state = {"phases": {}, "runs": {}}
    for key, desc in PHASES:
        state["phases"].setdefault(key, {"desc": desc, "status": "pending"})
    state.setdefault("runs", {})
    return state


def save(state: dict) -> None:
    state["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _atomic_write(JSON_PATH, json.dumps(state, indent=2))
    _atomic_write(MD_PATH, render_md(state))


def render_md(state: dict) -> str:
    lines = [
        "# PROGRESS",
        "",
        "Auto-generated from `progress.json` by `urbandecision/utils/progress.py`.",
        "If anything was interrupted, run `bash scripts/resume_all.sh`.",
        "",
        f"Last update: {state.get('updated', '-')}",
        "",
        "| Phase | Status | Notes |",
        "|---|---|---|",
    ]
    for key, _ in PHASES:
        p = state["phases"][key]
        lines.append(f"| {key}: {p['desc']} | **{p['status']}** | {p.get('note', '')} |")
    if state["runs"]:
        lines += ["", "## Training runs", "", "| Run | Status | Step | Last checkpoint |", "|---|---|---|---|"]
        for rid, r in sorted(state["runs"].items()):
            lines.append(f"| {rid} | {r.get('status')} | {r.get('step', '')} | `{r.get('ckpt', '')}` |")
    return "\n".join(lines) + "\n"


def set_phase(key: str, status: str, note: str | None = None) -> None:
    state = load()
    state["phases"][key]["status"] = status
    if note is not None:
        state["phases"][key]["note"] = note
    save(state)


def set_run(run_id: str, **fields) -> None:
    state = load()
    state["runs"].setdefault(run_id, {}).update(fields)
    save(state)


def phase_status(key: str) -> str:
    return load()["phases"][key]["status"]


if __name__ == "__main__":
    save(load())
    print(MD_PATH.read_text())
