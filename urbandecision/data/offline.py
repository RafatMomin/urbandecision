"""Generate offline behaviour datasets (D4RL-style) by running behaviour policies
on real Manhattan weekday demand (training dates only).

One shard per behaviour policy, written to data/offline/<shard>.npz with a
<shard>.done marker, so reruns skip finished shards.

Keys (flat over all per-vehicle trajectories, D4RL convention):
  observations [T, D] float32   actions [T] int64   rewards [T, 4] float32 (raw vectors)
  terminals [T] bool (all False: episodes end by time limit)   timeouts [T] bool (last step of a trajectory)
  timesteps [T] int64 (env step index)   traj_id [T] int64   behavior [T] int16
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..envs.dispatch_env import DispatchEnv, EnvConfig
from ..policies.heuristics import make_behavior
from ..rollout import run_episode
from ..splits import train_dates

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "offline"

BEHAVIORS = [
    "greedy",
    "random",
    "demand_chasing",
    "fare_seeking",
    "greedy_noisy",
    "random_noisy",
    "demand_chasing_noisy",
    "fare_seeking_noisy",
]


def generate_shard(name: str, n_episodes: int, env_cfg: EnvConfig, seed: int) -> dict:
    env = DispatchEnv(env_cfg)
    pol = make_behavior(name, seed=seed)
    trajs, mets = [], []
    for ep in range(n_episodes):
        m, tr = run_episode(env, pol, seed=seed * 100_000 + ep, record=True)
        trajs += tr
        mets.append(m)
    cat = {k: np.concatenate([t[k] for t in trajs]) for k in ("observations", "actions", "rewards", "timesteps")}
    lens = np.array([len(t["actions"]) for t in trajs])
    timeouts = np.zeros(lens.sum(), dtype=bool)
    timeouts[np.cumsum(lens) - 1] = True
    cat.update(
        terminals=np.zeros(lens.sum(), dtype=bool),
        timeouts=timeouts,
        traj_id=np.repeat(np.arange(len(lens)), lens),
        behavior=np.full(lens.sum(), BEHAVIORS.index(name), dtype=np.int16),
    )
    summary = {k: float(np.mean([m[k] for m in mets])) for k in mets[0]}
    return cat, summary


def main(config: str = str(ROOT / "configs" / "default.yaml")) -> None:
    import yaml

    c = yaml.safe_load(Path(config).read_text())
    out = ROOT / c["offline_dir"]
    n_episodes = c["offline"]["episodes_per_behavior"]
    out.mkdir(parents=True, exist_ok=True)
    cfg = EnvConfig(region="Manhattan", dates=tuple(train_dates()), **c["env"])
    summaries = {}
    for i, name in enumerate(BEHAVIORS):
        f, done = out / f"{name}.npz", out / f"{name}.done"
        if done.exists():
            summaries[name] = json.loads(done.read_text())
            print(f"skip {name} (done)")
            continue
        t0 = time.time()
        data, summ = generate_shard(name, n_episodes, cfg, seed=1 + i)
        tmp = out / f"{name}.tmp.npz"
        np.savez_compressed(tmp, **data)
        tmp.replace(f)
        summ["transitions"] = int(len(data["actions"]))
        summ["episodes"] = n_episodes
        done.write_text(json.dumps(summ))
        summaries[name] = summ
        print(f"{name}: {summ['transitions']} transitions, return {summ['return']:.1f}, {time.time() - t0:.0f}s")
    (out / "behavior_summary.json").write_text(json.dumps(summaries, indent=2))


def load_dataset(path: Path = OUT, behaviors=None) -> dict:
    behaviors = behaviors or BEHAVIORS
    parts = [dict(np.load(path / f"{b}.npz")) for b in behaviors]
    out, offset = {}, 0
    for p in parts:
        p["traj_id"] = p["traj_id"] + offset
        offset = p["traj_id"].max() + 1
    for k in parts[0]:
        out[k] = np.concatenate([p[k] for p in parts])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    main(ap.parse_args().config)
