"""Taxi dispatch + repositioning environment (Gymnasium API, per-vehicle shared policy).

Time advances in fixed steps (default 2 min). At each step every *idle* vehicle
makes one decision with the same shared policy. Observations and actions are
ego-centric, so a policy trained on one region can run on another unchanged:

  candidate zones  c_0 = own zone, c_1..c_N = N nearest zones by travel time
  action k         "go to c_k": if a request is waiting in c_k the vehicle is
                   dispatched to the oldest one, otherwise it repositions to c_k
                   (k = 0 with no request waiting = stay put this step)

API (a vectorised-agent extension of gymnasium.Env, like PettingZoo "parallel"):
  obs, info = env.reset(seed, options={"date": ..., "start_min": ...})
      obs  = float32 [n_idle, OBS_DIM]   info["vehicle_ids"] = which vehicles
  obs, rewards, terminated, truncated, info = env.step(actions)   # actions: int [n_idle]
      rewards = float32 [n_idle_prev, 4] reward *vectors* for the decisions just made
      info["scalar_reward"] = rewards @ weights (default "balanced")

Reward vector components (REWARD_KEYS), all known at decision time:
  revenue   fare of the dispatched trip ($), else 0
  wait      passenger waiting time at pickup (min) for the dispatched trip, else 0
  empty     empty miles driven to the pickup / repositioning target
  fulfilled 1 if a request was dispatched, else 0
Normalised to similar scales by REWARD_NORM, the scalar is w . (norm * sign * r).
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from .city import City, load_city

REWARD_KEYS = ("revenue", "wait", "empty", "fulfilled")
REWARD_SIGN = np.array([1.0, -1.0, -1.0, 1.0])
REWARD_NORM = np.array([1 / 20.0, 1 / 10.0, 1 / 2.0, 1.0])  # $20, 10 min, 2 miles, 1 trip

OBJECTIVES = {
    "balanced": np.array([1.0, 1.0, 1.0, 1.0]),
    "min_wait": np.array([0.2, 2.6, 0.6, 0.6]),
    "max_revenue": np.array([2.6, 0.2, 0.6, 0.6]),
}

ZONE_FEATS = 7  # per candidate zone
GLOBAL_FEATS = 4


def scalarize(rvec: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """rvec [..., 4] raw reward vectors -> scalar rewards [...]."""
    return (np.asarray(rvec) * REWARD_SIGN * REWARD_NORM) @ np.asarray(weights)


@dataclass
class EnvConfig:
    region: str = "Manhattan"
    n_vehicles: int = 40
    n_neighbors: int = 8
    step_min: float = 2.0
    episode_min: float = 120.0
    patience_min: float = 10.0
    target_rate_per_min: float = 1.5
    start_hours: tuple = (6, 21)  # episode start drawn uniformly in [6:00, 21:00)
    dates: tuple | None = None  # restrict sampled dates (split definition)
    weights: tuple = tuple(OBJECTIVES["balanced"])


class DispatchEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig | None = None, city: City | None = None):
        self.cfg = cfg or EnvConfig()
        self.city = city or load_city(self.cfg.region, self.cfg.n_neighbors, self.cfg.target_rate_per_min)
        self.N = self.cfg.n_neighbors
        self.n_actions = self.N + 1
        self.obs_dim = (self.N + 1) * ZONE_FEATS + GLOBAL_FEATS
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        self.action_space = gym.spaces.Discrete(self.n_actions)
        self.weights = np.array(self.cfg.weights, dtype=np.float64)
        self.dates = list(self.cfg.dates) if self.cfg.dates else self.city.dates
        missing = [d for d in self.dates if d not in self.city.demand]
        if missing:
            raise ValueError(f"no demand for dates {missing[:3]}... in {self.city.region}")
        self.n_steps = int(round(self.cfg.episode_min / self.cfg.step_min))

    # ------------------------------------------------------------------ helpers
    def _tt(self, i, j):
        h = int(self.now // 60) % 24
        return self.city.tt[i, j] * self.city.hour_mult[h]

    def _spawn_requests(self):
        """Requests that arrived during the step that just ended, i.e. in [now - step, now)."""
        c = self.city
        b = int((self.now - 1e-6) // 15) % 96
        tab = c.demand[self.date].get(b)
        if tab is None:
            return
        pi, di, n = tab
        lam = n * c.demand_scale * (self.cfg.step_min / 15.0)
        k = self.rng.poisson(lam)
        nz = np.nonzero(k)[0]
        for idx in nz:
            for _ in range(int(k[idx])):
                t = self.now - self.rng.uniform(0, self.cfg.step_min)
                self.req_o.append(int(pi[idx]))
                self.req_d.append(int(di[idx]))
                self.req_t.append(t)
                self.req_fare.append(float(c.fare[pi[idx], di[idx]]))
                self.req_state.append(0)  # 0 waiting, 1 served, 2 abandoned
                self.req_wait.append(np.nan)
                self.recent.append((t, int(pi[idx])))

    def _expire(self):
        for r in self.waiting:
            if self.now - self.req_t[r] > self.cfg.patience_min:
                self.req_state[r] = 2
                self.req_wait[r] = self.cfg.patience_min
        self.waiting = [r for r in self.waiting if self.req_state[r] == 0]

    def _zone_arrays(self):
        Z = self.city.n_zones
        n_req = np.zeros(Z)
        oldest_wait = np.zeros(Z)
        oldest_fare = np.zeros(Z)
        self.zone_queue = [[] for _ in range(Z)]
        for r in self.waiting:  # waiting is in arrival order -> queue is oldest-first
            o = self.req_o[r]
            self.zone_queue[o].append(r)
            n_req[o] += 1
        for z in range(Z):
            if self.zone_queue[z]:
                r0 = self.zone_queue[z][0]
                oldest_wait[z] = self.now - self.req_t[r0]
                oldest_fare[z] = self.req_fare[r0]
        idle = self.busy_until <= self.now + 1e-9
        n_idle = np.bincount(self.veh_zone[idle], minlength=Z).astype(float)
        soon = (~idle) & (self.busy_until <= self.now + 10.0)
        n_soon = np.bincount(self.veh_zone[soon], minlength=Z).astype(float)
        self.recent = [(t, z) for (t, z) in self.recent if t > self.now - 15.0]
        rec = np.bincount([z for _, z in self.recent], minlength=Z).astype(float) if self.recent else np.zeros(Z)
        return n_req, oldest_wait, oldest_fare, n_idle, n_soon, rec

    def _observe(self):
        self.idle_ids = np.nonzero(self.busy_until <= self.now + 1e-9)[0]
        n_req, ow, of, n_idle, n_soon, rec = self._zone_arrays()
        h = int(self.now // 60) % 24
        tod = (self.now % 1440) / 1440.0
        glob = np.array(
            [
                np.sin(2 * np.pi * tod),
                np.cos(2 * np.pi * tod),
                len(self.waiting) / 20.0,
                len(self.idle_ids) / self.cfg.n_vehicles,
            ]
        )
        obs = np.zeros((len(self.idle_ids), self.obs_dim), dtype=np.float32)
        for row, v in enumerate(self.idle_ids):
            cz = self.city.cand[self.veh_zone[v]]
            idle_here = n_idle[cz].copy()
            idle_here[0] -= 1  # exclude self
            f = np.stack(
                [
                    n_req[cz] / 5.0,
                    ow[cz] / 10.0,
                    of[cz] / 20.0,
                    idle_here / 5.0,
                    n_soon[cz] / 5.0,
                    rec[cz] / 5.0,
                    self.city.tt[self.veh_zone[v], cz] * self.city.hour_mult[h] / 20.0,
                ],
                axis=1,
            )
            obs[row, : (self.N + 1) * ZONE_FEATS] = f.reshape(-1)
            obs[row, (self.N + 1) * ZONE_FEATS :] = glob
        self.last_obs = obs
        return obs

    def _info(self):
        return {"vehicle_ids": self.idle_ids.copy(), "t": self.t, "now": self.now}

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        options = options or {}
        self.date = options.get("date") or self.dates[self.rng.integers(len(self.dates))]
        lo, hi = self.cfg.start_hours
        self.start = float(options.get("start_min", self.rng.integers(lo * 60, hi * 60) // 15 * 15))
        self.now = self.start
        self.t = 0
        self.req_o, self.req_d, self.req_t, self.req_fare, self.req_state, self.req_wait = [], [], [], [], [], []
        self.waiting: list[int] = []
        self.recent: list = []
        # initial fleet placement proportional to demand in the starting hour
        c = self.city
        w = np.ones(c.n_zones)
        for b in range(int(self.now // 15), int(self.now // 15) + 4):
            tab = c.demand[self.date].get(b % 96)
            if tab is not None:
                w += np.bincount(tab[0], weights=tab[2], minlength=c.n_zones)
        self.veh_zone = self.rng.choice(c.n_zones, size=self.cfg.n_vehicles, p=w / w.sum())
        self.busy_until = np.full(self.cfg.n_vehicles, self.now)
        self.stats = {"revenue": 0.0, "empty_miles": 0.0, "return": 0.0, "decisions": 0}
        self._spawn_requests()
        n0 = len(self.waiting)
        self.waiting = list(range(n0, len(self.req_o)))
        return self._observe(), self._info()

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.int64).reshape(-1)
        assert len(actions) == len(self.idle_ids), "one action per idle vehicle"
        rvec = np.zeros((len(actions), 4), dtype=np.float32)
        order = self.rng.permutation(len(actions))  # random tie-breaking between vehicles
        for row in order:
            v = self.idle_ids[row]
            a = int(actions[row])
            if not 0 <= a < self.n_actions:
                raise ValueError(f"invalid action {a}")
            z = self.veh_zone[v]
            tz = int(self.city.cand[z, a])
            q = self.zone_queue[tz]
            if q:  # dispatch to oldest waiting request in target zone
                r = q.pop(0)
                approach = self._tt(z, tz) if tz != z else 1.5
                pickup = self.now + approach
                wait = pickup - self.req_t[r]
                trip = self._tt(tz, self.req_d[r])
                self.req_state[r] = 1
                self.req_wait[r] = wait
                empty = self.city.dist[z, tz] if tz != z else 0.3
                rvec[row] = (self.req_fare[r], wait, empty, 1.0)
                self.busy_until[v] = pickup + trip
                self.veh_zone[v] = self.req_d[r]
                self.stats["revenue"] += self.req_fare[r]
            elif tz != z:  # reposition empty
                empty = self.city.dist[z, tz]
                rvec[row] = (0.0, 0.0, empty, 0.0)
                self.busy_until[v] = self.now + self._tt(z, tz)
                self.veh_zone[v] = tz
            # else: stay idle this step
            self.stats["empty_miles"] += float(rvec[row, 2])
        self.waiting = [r for r in self.waiting if self.req_state[r] == 0]
        scalar = scalarize(rvec, self.weights)
        self.stats["return"] += float(scalar.sum())
        self.stats["decisions"] += len(actions)

        # advance time
        self.now += self.cfg.step_min
        self.t += 1
        n_before = len(self.req_o)
        self._spawn_requests()
        self.waiting += list(range(n_before, len(self.req_o)))
        self._expire()
        truncated = self.t >= self.n_steps
        obs = self._observe()
        info = self._info()
        info["scalar_reward"] = scalar.astype(np.float32)
        if truncated:
            info["metrics"] = self.metrics()
        return obs, rvec, False, truncated, info

    def metrics(self) -> dict:
        """Episode metrics. Requests still waiting at the end whose patience has
        not run out are right-censored and excluded."""
        st = np.array(self.req_state)
        wt = np.array(self.req_wait, dtype=float)
        t = np.array(self.req_t)
        decided = (st != 0) | (self.now - t > self.cfg.patience_min)
        wt = np.where((st == 0) & decided, self.cfg.patience_min, wt)
        n = int(decided.sum())
        served = st == 1
        return {
            "return": self.stats["return"],
            "requests": n,
            "served": int(served.sum()),
            "fulfillment_rate": float(served.sum() / max(n, 1)),
            "wait_all_min": float(np.nanmean(wt[decided])) if n else 0.0,
            "wait_served_min": float(np.nanmean(wt[served])) if served.any() else 0.0,
            "empty_miles": self.stats["empty_miles"],
            "empty_miles_per_vehicle": self.stats["empty_miles"] / self.cfg.n_vehicles,
            "revenue": self.stats["revenue"],
        }
