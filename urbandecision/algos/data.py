"""One shared data loader for all methods (built from the D4RL-style offline dataset)."""
from __future__ import annotations

import numpy as np
import torch

from ..envs.dispatch_env import OBJECTIVES, REWARD_NORM, REWARD_SIGN


class OfflineData:
    def __init__(self, ds: dict, val_frac: float = 0.05, split_seed: int = 12345):
        self.obs = ds["observations"].astype(np.float32)
        self.act = ds["actions"].astype(np.int64)
        self.rvec = ds["rewards"].astype(np.float32) * (REWARD_SIGN * REWARD_NORM).astype(np.float32)  # signed+normalised
        self.ts = ds["timesteps"].astype(np.int64)
        tid = ds["traj_id"]
        starts = np.r_[0, np.nonzero(np.diff(tid))[0] + 1]
        ends = np.r_[starts[1:], len(tid)]
        self.starts, self.ends = starts, ends
        # reverse cumulative sum per trajectory -> return-to-go vectors [T, 4]
        self.rtg_vec = np.zeros_like(self.rvec)
        for s, e in zip(starts, ends):
            self.rtg_vec[s:e] = np.cumsum(self.rvec[s:e][::-1], axis=0)[::-1]
        # trajectory-level train/val split, fixed across training seeds
        rng = np.random.default_rng(split_seed)
        is_val = rng.random(len(starts)) < val_frac
        self.traj_train = np.nonzero(~is_val)[0]
        self.traj_val = np.nonzero(is_val)[0]
        lens = ends - starts
        self.idx_train = np.concatenate([np.arange(starts[i], ends[i]) for i in self.traj_train])
        self.idx_val = np.concatenate([np.arange(starts[i], ends[i]) for i in self.traj_val])
        self._p_train = lens[self.traj_train] / lens[self.traj_train].sum()
        # next-state info for TD learning (last step of a trajectory is treated as terminal)
        nxt = np.arange(1, len(tid) + 1)
        last = np.zeros(len(tid), dtype=bool)
        last[ends - 1] = True
        nxt[last] = np.arange(len(tid))[last]
        self.next_idx, self.done = nxt, last.astype(np.float32)
        self.dt = np.where(last, 1, self.ts[nxt] - self.ts).clip(min=1)

    @property
    def obs_dim(self):
        return self.obs.shape[1]

    def traj_returns(self, w) -> np.ndarray:
        """Return of every trajectory under objective weights w."""
        return self.rtg_vec[self.starts] @ np.asarray(w, dtype=np.float32)

    # ---------------------------------------------------------------- MLP methods
    def sample_transitions(self, batch: int, device, val: bool = False):
        pool = self.idx_val if val else self.idx_train
        i = pool[np.random.randint(0, len(pool), batch)]
        j = self.next_idx[i]
        w = OBJECTIVES["balanced"].astype(np.float32)
        to = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=device)  # noqa: E731
        return {
            "obs": to(self.obs[i]),
            "act": to(self.act[i], torch.long),
            "rew": to(self.rvec[i] @ w),
            "next_obs": to(self.obs[j]),
            "done": to(self.done[i]),
            "dt": to(self.dt[i]),
        }

    # ---------------------------------------------------------------- sequence methods
    def sample_sequences(self, batch: int, K: int, device, cond: str = "fixed", val: bool = False):
        """cond: 'fixed' -> balanced weights (plain DT); 'random' -> OC-DT weight sampling."""
        trajs = self.traj_val if val else self.traj_train
        p = None if val else self._p_train
        tr = trajs[np.random.choice(len(trajs), batch, p=p)]
        D = self.obs_dim
        obs = np.zeros((batch, K, D), np.float32)
        act = np.zeros((batch, K), np.int64)
        rtgv = np.zeros((batch, K, 4), np.float32)
        ts = np.zeros((batch, K), np.int64)
        mask = np.zeros((batch, K), bool)
        for b, ti in enumerate(tr):
            s, e = self.starts[ti], self.ends[ti]
            end = np.random.randint(s + 1, e + 1)  # window ends at a random step
            beg = max(s, end - K)
            n = end - beg
            obs[b, K - n :] = self.obs[beg:end]
            act[b, K - n :] = self.act[beg:end]
            rtgv[b, K - n :] = self.rtg_vec[beg:end]
            ts[b, K - n :] = self.ts[beg:end]
            mask[b, K - n :] = True
        W = sample_weights(batch, cond)
        rtg = np.einsum("bkc,bc->bk", rtgv, W)[..., None]
        to = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=device)  # noqa: E731
        return {
            "rtg": to(rtg),
            "obs": to(obs),
            "act": to(act, torch.long),
            "t": to(ts, torch.long),
            "mask": to(mask, torch.bool),
            "cond": to(W / 4.0),
        }


PRESETS = np.stack([OBJECTIVES[k] for k in ("balanced", "min_wait", "max_revenue")]).astype(np.float32)


def sample_weights(batch: int, cond: str) -> np.ndarray:
    if cond == "fixed":
        return np.repeat(PRESETS[:1], batch, axis=0)
    # half presets, half random points of the simplex scaled to sum 4 (same scale as presets)
    W = 4.0 * np.random.dirichlet(np.ones(4), size=batch).astype(np.float32)
    use_preset = np.random.random(batch) < 0.5
    W[use_preset] = PRESETS[np.random.randint(0, len(PRESETS), use_preset.sum())]
    return W
