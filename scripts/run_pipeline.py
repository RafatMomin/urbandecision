"""Run (or resume) the whole pipeline. Every phase is idempotent and skips finished work.

  python scripts/run_pipeline.py                      # full experiment (configs/default.yaml)
  python scripts/run_pipeline.py --config configs/smoke.yaml
  python scripts/run_pipeline.py --only train         # one phase

Training runs are launched as separate subprocesses (one per method x seed) so
each can be interrupted and resumed independently from checkpoints/<method>/seed<k>/last.pt.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from urbandecision.utils import progress  # noqa: E402
from urbandecision.utils.resources import resource_check  # noqa: E402

PY = sys.executable


def sh(args: list[str]) -> None:
    print("$", " ".join(args), flush=True)
    r = subprocess.run(args, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"failed ({r.returncode}): {' '.join(args)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--only", choices=["data", "offline", "train", "eval", "report"])
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    main_run = cfg["name"] == "default"
    track = progress.set_phase if main_run else (lambda *x, **k: None)
    want = lambda p: a.only in (None, p)  # noqa: E731

    if want("data") and not (ROOT / "data/processed/ALL.done").exists():
        track("phase2_data", "running")
        sh(["bash", "scripts/download_data.sh"])
        sh([PY, "-m", "urbandecision.data.preprocess"])
        track("phase2_data", "done")

    if want("offline"):
        track("phase4_offline_data", "running")
        resource_check(f"offline data ({cfg['name']})")
        sh([PY, "-m", "urbandecision.data.offline", "--config", a.config])
        track("phase4_offline_data", "done", f"{cfg['offline_dir']}/*.npz")

    if want("train"):
        track("phase5_train", "running")
        t0 = time.time()
        for m in ("bc", "cql", "dt", "ocdt"):
            for s in cfg["seeds"]:
                sh([PY, "-m", "urbandecision.algos.train", "--method", m, "--seed", str(s), "--config", a.config])
        track("phase5_train", "done", f"all runs finished (this session {(time.time() - t0) / 60:.0f} min)")

    if want("eval"):
        track("phase6_eval", "running")
        sh([PY, "-m", "urbandecision.eval.harness", "--config", a.config])
    if want("report"):
        sh([PY, "-m", "urbandecision.eval.report", "--config", a.config])
        track("phase6_eval", "done", f"{cfg['results_dir']}/summary.json")


if __name__ == "__main__":
    main()
