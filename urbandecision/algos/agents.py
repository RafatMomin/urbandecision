"""Wrap trained networks as per-vehicle policies for the shared evaluation harness."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from ..envs.dispatch_env import OBJECTIVES, scalarize
from .models import MLP, DecisionTransformer


def load_agent(ckpt_path, device="cpu", objective: str = "balanced"):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    m, hp = ck["method"], ck["hp"]
    if m in ("bc", "cql"):
        net = MLP(ck["obs_dim"], ck["n_actions"], hp["hidden"], hp["layers"], hp.get("dropout", 0.0))
    else:
        net = DecisionTransformer(
            ck["obs_dim"], ck["n_actions"], hp["d_model"], hp["n_layers"], hp["n_heads"], hp["context"],
            dropout=hp["dropout"], cond_dim=4 if m == "ocdt" else 0,
        )
    net.load_state_dict(ck["model"])
    net.to(device).eval()
    if m in ("bc", "cql"):
        return ArgmaxAgent(net, m, device)
    return DTAgent(net, m, hp, ck["target_returns"], device, objective)


class ArgmaxAgent:
    """BC: most likely action. CQL: greedy w.r.t. Q."""

    def __init__(self, net, name, device):
        self.net, self.name, self.device = net, name, device

    def reset(self):
        pass

    @torch.no_grad()
    def act(self, obs, env):
        x = torch.as_tensor(obs, device=self.device)
        return self.net(x).argmax(1).cpu().numpy()


class DTAgent:
    """Each vehicle keeps its own (rtg, obs, action, t) history; one batched forward per step.

    The return-to-go starts at the target return for the chosen objective and is
    decreased by the (objective-weighted) reward each time that vehicle acts.
    """

    def __init__(self, net: DecisionTransformer, name, hp, targets: dict, device, objective="balanced"):
        self.net, self.name, self.hp, self.device = net, name, hp, device
        self.K = hp["context"]
        self.set_objective(objective, targets)

    def set_objective(self, objective: str, targets: dict):
        # plain DT is always trained with balanced weights; only OC-DT can be steered
        self.objective = objective if self.name == "ocdt" else "balanced"
        self.w = OBJECTIVES[self.objective].astype(np.float32)
        self.target = targets[self.objective]

    def reset(self):
        self.hist = defaultdict(list)  # vehicle -> list of (rtg, obs, act, t)
        self.rtg = defaultdict(lambda: self.target)
        self.pending = {}

    @torch.no_grad()
    def act(self, obs, env):
        ids = env.idle_ids
        B, K, D = len(ids), self.K, obs.shape[1]
        R = np.zeros((B, K, 1), np.float32)
        O = np.zeros((B, K, D), np.float32)
        A = np.full((B, K), self.net.n_actions, np.int64)  # padding / unknown action token
        T = np.zeros((B, K), np.int64)
        M = np.zeros((B, K), bool)
        for b, v in enumerate(ids):
            h = self.hist[int(v)][-(K - 1):] + [(self.rtg[int(v)], obs[b], self.net.n_actions, env.t)]
            n = len(h)
            for k, (r, o, a, t) in enumerate(h):
                j = K - n + k
                R[b, j, 0], O[b, j], A[b, j], T[b, j], M[b, j] = r, o, a, t, True
        to = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=self.device)  # noqa: E731
        cond = to(np.repeat(self.w[None] / 4.0, B, 0))
        logits = self.net(to(R) / self.hp["rtg_scale"], to(O), to(A, torch.long), to(T, torch.long),
                          to(M, torch.bool), cond)
        acts = logits[:, -1].argmax(-1).cpu().numpy()
        self.pending = {int(v): (obs[b], env.t) for b, v in enumerate(ids)}
        return acts

    def observe(self, ids, acts, rvec):
        r = scalarize(rvec, self.w) if len(ids) else []
        for b, v in enumerate(ids):
            v = int(v)
            o, t = self.pending[v]
            self.hist[v].append((self.rtg[v], o, int(acts[b]), t))
            self.rtg[v] = self.rtg[v] - float(r[b])
