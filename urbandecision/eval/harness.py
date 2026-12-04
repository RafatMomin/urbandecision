"""Shared evaluation harness.

Every method is evaluated on the *same* episodes of each split: episode i uses
date dates[i % len(dates)] and env seed 10_000 + i (which fixes the start time,
initial fleet placement and the demand random stream). Results are cached per
(method, seed, split[, objective]) in results/raw/*.json, so an interrupted
evaluation resumes where it stopped.

  python -m urbandecision.eval.harness [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..algos.agents import load_agent
from ..algos.train import load_config
from ..envs.dispatch_env import DispatchEnv, EnvConfig
from ..policies.heuristics import make_behavior
from ..rollout import run_episode
from ..splits import split_dates
from ..utils import progress
from ..utils.checkpoint import atomic_save  # noqa: F401  (kept for symmetry)
from ..utils.resources import lower_own_priority, resource_check

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("bc", "cql", "dt", "ocdt")
OBJECTIVE_SWEEP = ("min_wait", "balanced", "max_revenue")


def env_config(cfg: dict, split: str) -> EnvConfig:
    region, dates = split_dates(split)
    return EnvConfig(region=region, dates=tuple(dates), **cfg["env"])


def evaluate(policy, split: str, cfg: dict, n_episodes: int) -> list[dict]:
    env = DispatchEnv(env_config(cfg, split))
    out = []
    for i in range(n_episodes):
        date = env.dates[i % len(env.dates)]
        m, _ = run_episode(env, policy, seed=10_000 + i, options={"date": date})
        m["date"], m["episode"] = date, i
        out.append(m)
    return out


def _cached(path: Path, fn):
    if path.exists():
        return json.loads(path.read_text())
    res = fn()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(path)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    resource_check("eval")
    lower_own_priority()
    raw = ROOT / cfg["results_dir"] / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    E, splits = cfg["eval"]["episodes_per_split"], cfg["eval"]["splits"]
    t0 = time.time()

    # reference heuristics (deterministic policies; one run per split)
    for name in cfg["eval"]["reference_policies"]:
        for sp in splits:
            _cached(raw / f"ref_{name}__s0__{sp}.json", lambda: evaluate(make_behavior(name), sp, cfg, E))
        print(f"ref {name} done ({(time.time() - t0) / 60:.1f} min)", flush=True)

    for m in METHODS:
        for s in cfg["seeds"]:
            ck = ROOT / cfg["checkpoint_dir"] / m / f"seed{s}" / "final.pt"
            if not ck.exists():
                print(f"missing {ck}, skipping")
                continue
            for sp in splits:
                _cached(raw / f"{m}__s{s}__{sp}.json", lambda: evaluate(load_agent(ck), sp, cfg, E))
            if m in ("ocdt", "dt"):  # objective sweep on the in-distribution split
                for obj in OBJECTIVE_SWEEP:
                    _cached(raw / f"{m}__s{s}__id__obj-{obj}.json",
                            lambda: evaluate(load_agent(ck, objective=obj), "id", cfg, E))
            print(f"{m} seed {s} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
            progress.set_phase("phase6_eval", "running", f"evaluated {m} seed {s}")
    (ROOT / cfg["results_dir"] / "eval_time_sec.json").write_text(json.dumps({"seconds_this_session": time.time() - t0}))


if __name__ == "__main__":
    main()
