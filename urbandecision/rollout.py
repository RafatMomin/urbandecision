"""Shared episode loop used by data generation and evaluation."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .envs.dispatch_env import DispatchEnv


def run_episode(env: DispatchEnv, policy, seed: int, options: dict | None = None, record: bool = False):
    """Run one episode. Returns (metrics, trajectories or None).

    trajectories: list (one per vehicle that made >= 1 decision) of dicts with
    observations [T, D], actions [T], rewards [T, 4], timesteps [T].
    """
    obs, info = env.reset(seed=seed, options=options)
    policy.reset()
    traj = defaultdict(lambda: {"observations": [], "actions": [], "rewards": [], "timesteps": []}) if record else None
    while True:
        ids = info["vehicle_ids"]
        acts = policy.act(obs, env) if len(ids) else np.zeros(0, dtype=np.int64)
        prev_obs, prev_t = obs, info["t"]
        obs, rvec, _, trunc, info = env.step(acts)
        if hasattr(policy, "observe"):
            policy.observe(ids, acts, rvec)
        if record:
            for row, v in enumerate(ids):
                tr = traj[int(v)]
                tr["observations"].append(prev_obs[row])
                tr["actions"].append(acts[row])
                tr["rewards"].append(rvec[row])
                tr["timesteps"].append(prev_t)
        if trunc:
            break
    trajs = None
    if record:
        trajs = [
            {
                "observations": np.asarray(t["observations"], np.float32),
                "actions": np.asarray(t["actions"], np.int64),
                "rewards": np.asarray(t["rewards"], np.float32),
                "timesteps": np.asarray(t["timesteps"], np.int64),
            }
            for _, t in sorted(traj.items())
        ]
    return info["metrics"], trajs
