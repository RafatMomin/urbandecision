"""Behaviour policies used to generate offline data (and as reference baselines).

All policies share the interface   actions = policy.act(obs, env)
where obs is [n_idle, OBS_DIM] and env is the DispatchEnv (heuristics may read
its state, learned policies only use obs).
"""
from __future__ import annotations

import numpy as np

from ..envs.dispatch_env import ZONE_FEATS


def _zone_feats(obs, n_cand):
    f = obs[:, : n_cand * ZONE_FEATS].reshape(len(obs), n_cand, ZONE_FEATS)
    return {
        "n_req": f[..., 0],
        "oldest_wait": f[..., 1],
        "oldest_fare": f[..., 2],
        "n_idle": f[..., 3],
        "n_soon": f[..., 4],
        "recent": f[..., 5],
        "tt": f[..., 6],
    }


class Policy:
    name = "policy"

    def __init__(self, seed: int = 0, epsilon: float = 0.0):
        self.rng = np.random.default_rng(seed)
        self.epsilon = epsilon
        if epsilon > 0:
            self.name = f"{self.name}_noisy"

    def reset(self):
        pass

    def act(self, obs, env):
        a = self._act(obs, env)
        if self.epsilon > 0 and len(a):
            flip = self.rng.random(len(a)) < self.epsilon
            a = np.where(flip, self.rng.integers(0, env.n_actions, len(a)), a)
        return a.astype(np.int64)

    def _act(self, obs, env):
        raise NotImplementedError


class GreedyNearest(Policy):
    """Classic dispatch: requests oldest-first, each gets the nearest idle vehicle
    that has the request's zone in its candidate set. Unmatched vehicles stay."""

    name = "greedy"

    def _act(self, obs, env):
        acts = np.zeros(len(env.idle_ids), dtype=np.int64)
        free = {int(v): row for row, v in enumerate(env.idle_ids)}
        cand = env.city.cand
        for r in env.waiting:
            o = env.req_o[r]
            best, best_tt = None, np.inf
            for v, row in free.items():
                hit = np.nonzero(cand[env.veh_zone[v]] == o)[0]
                if len(hit):
                    t = env.city.tt[env.veh_zone[v], o] if o != env.veh_zone[v] else 0.0
                    if t < best_tt:
                        best, best_tt, best_k = v, t, int(hit[0])
            if best is not None:
                acts[free.pop(best)] = best_k
            if not free:
                break
        return acts


class RandomReposition(Policy):
    """Serve a request in the own zone if there is one, else wander randomly."""

    name = "random"

    def _act(self, obs, env):
        z = _zone_feats(obs, env.n_actions)
        rnd = self.rng.integers(1, env.n_actions, len(obs))
        stay = self.rng.random(len(obs)) < 0.5
        return np.where(z["n_req"][:, 0] > 0, 0, np.where(stay, 0, rnd))


class DemandChasing(Policy):
    """Go where demand exceeds supply: score = waiting + recent demand - idle cars - travel cost."""

    name = "demand_chasing"

    def _act(self, obs, env):
        z = _zone_feats(obs, env.n_actions)
        score = 2.0 * z["n_req"] + z["recent"] - z["n_idle"] - 0.5 * z["n_soon"] - 1.5 * z["tt"]
        return np.argmax(score, axis=1)


class FareSeeking(Policy):
    """Take the highest-fare waiting request in reach (ignores pickup distance), else stay."""

    name = "fare_seeking"

    def _act(self, obs, env):
        z = _zone_feats(obs, env.n_actions)
        fare = np.where(z["n_req"] > 0, z["oldest_fare"], -1.0)
        best = np.argmax(fare, axis=1)
        return np.where(fare.max(axis=1) > 0, best, 0)


BEHAVIOR_POLICIES = {
    "greedy": GreedyNearest,
    "random": RandomReposition,
    "demand_chasing": DemandChasing,
    "fare_seeking": FareSeeking,
}


def make_behavior(name: str, seed: int = 0) -> Policy:
    """`name` is a key of BEHAVIOR_POLICIES, optionally with suffix `_noisy` (epsilon = 0.3)."""
    noisy = name.endswith("_noisy")
    base = name[: -len("_noisy")] if noisy else name
    return BEHAVIOR_POLICIES[base](seed=seed, epsilon=0.3 if noisy else 0.0)
