"""Resumable training for BC, CQL, DT and OC-DT.

  python -m urbandecision.algos.train --method dt --seed 0 [--config configs/default.yaml] [--fresh]

Checkpoints: checkpoints/<method>/seed<seed>/last.pt (every `ckpt_every` steps and on
SIGINT/SIGTERM), written atomically; contains model, optimizer, scheduler, step,
RNG states and best validation metric. Restarting continues from that exact step.
When finished, final.pt is written and the run is marked done in progress.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ..data.offline import load_dataset
from ..envs.dispatch_env import ZONE_FEATS
from ..utils import progress
from ..utils.checkpoint import StopFlag, atomic_save, load_checkpoint, rng_state, seed_everything, set_rng_state
from ..utils.resources import lower_own_priority, pick_device, resource_check
from .data import OfflineData
from .models import MLP, DecisionTransformer

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("bc", "cql", "dt", "ocdt")


def load_config(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def build(method: str, obs_dim: int, n_actions: int, hp: dict):
    if method in ("bc", "cql"):
        net = MLP(obs_dim, n_actions, hp["hidden"], hp["layers"], hp.get("dropout", 0.0))
    else:
        net = DecisionTransformer(
            obs_dim,
            n_actions,
            d_model=hp["d_model"],
            n_layers=hp["n_layers"],
            n_heads=hp["n_heads"],
            context=hp["context"],
            dropout=hp["dropout"],
            cond_dim=4 if method == "ocdt" else 0,
        )
    return net


def n_actions_from_obs(obs_dim: int) -> int:
    return (obs_dim - 4) // ZONE_FEATS


class Trainer:
    def __init__(self, method: str, seed: int, cfg: dict, data: OfflineData, device: str):
        self.method, self.seed, self.cfg, self.data, self.device = method, seed, cfg, data, device
        self.hp = cfg["methods"][method]
        self.n_actions = n_actions_from_obs(data.obs_dim)
        self.net = build(method, data.obs_dim, self.n_actions, self.hp).to(device)
        self.target = copy.deepcopy(self.net) if method == "cql" else None
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=self.hp["lr"], weight_decay=self.hp.get("wd", 1e-4))
        total, warm = self.hp["steps"], self.hp.get("warmup", 0)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt,
            lambda s: min(1.0, (s + 1) / max(warm, 1)) * (0.5 * (1 + math.cos(math.pi * min(s, total) / total)) * 0.9 + 0.1),
        )

    # ------------------------------------------------------------------ losses
    def loss(self, val: bool = False):
        hp, d = self.hp, self.device
        if self.method == "bc":
            b = self.data.sample_transitions(hp["batch"], d, val)
            return F.cross_entropy(self.net(b["obs"]), b["act"]), {}
        if self.method == "cql":
            b = self.data.sample_transitions(hp["batch"], d, val)
            q = self.net(b["obs"])
            q_a = q.gather(1, b["act"][:, None]).squeeze(1)
            with torch.no_grad():
                a_next = self.net(b["next_obs"]).argmax(1, keepdim=True)  # double Q
                q_next = self.target(b["next_obs"]).gather(1, a_next).squeeze(1)
                disc = hp["gamma"] ** b["dt"]
                y = b["rew"] + disc * (1 - b["done"]) * q_next
            td = F.smooth_l1_loss(q_a, y)
            cql = (torch.logsumexp(q, 1) - q_a).mean()
            return td + hp["alpha"] * cql, {"td": td.item(), "cql": cql.item()}
        cond = "random" if self.method == "ocdt" else "fixed"
        b = self.data.sample_sequences(hp["batch"], hp["context"], d, cond, val)
        logits = self.net(b["rtg"] / hp["rtg_scale"], b["obs"], b["act"], b["t"], b["mask"], b["cond"])
        loss = F.cross_entropy(logits[b["mask"]], b["act"][b["mask"]])
        return loss, {}

    @torch.no_grad()
    def validate(self, n_batches: int = 20) -> float:
        self.net.eval()
        st = np.random.get_state()  # validation must not perturb the training RNG stream
        np.random.seed(999)
        v = float(np.mean([self.loss(val=True)[0].item() for _ in range(n_batches)]))
        np.random.set_state(st)
        self.net.train()
        return v

    # ------------------------------------------------------------------ loop
    def run(self, run_dir: Path, fresh: bool, stop: StopFlag, run_id: str):
        hp = self.hp
        last = run_dir / "last.pt"
        step, best = 0, float("inf")
        history = []
        ck = None if fresh else load_checkpoint(last, "cpu")  # RNG states must stay CPU tensors
        if ck is not None:
            self.net.load_state_dict(ck["model"])
            self.opt.load_state_dict(ck["optimizer"])
            self.sched.load_state_dict(ck["scheduler"])
            if self.target is not None:
                self.target.load_state_dict(ck["target"])
            step, best, history = ck["step"], ck["best_metric"], ck.get("history", [])
            set_rng_state(ck["rng"])
            print(f"[resume] {run_id} from step {step}", flush=True)
        else:
            seed_everything(self.seed)
        t0 = time.time()

        def save():
            obj = {
                "model": self.net.state_dict(),
                "optimizer": self.opt.state_dict(),
                "scheduler": self.sched.state_dict(),
                "target": self.target.state_dict() if self.target is not None else None,
                "step": step,
                "epoch": step * hp["batch"] / len(self.data.idx_train),
                "best_metric": best,
                "history": history,
                "rng": rng_state(),
                "method": self.method,
                "seed": self.seed,
                "hp": hp,
                "obs_dim": self.data.obs_dim,
                "n_actions": self.n_actions,
            }
            atomic_save(obj, last)
            progress.set_run(run_id, status="running", step=step, ckpt=str(last.relative_to(ROOT)))

        self.net.train()
        while step < hp["steps"]:
            loss, extra = self.loss()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
            self.sched.step()
            if self.target is not None:
                with torch.no_grad():
                    for p, tp in zip(self.net.parameters(), self.target.parameters()):
                        tp.mul_(1 - hp["tau"]).add_(hp["tau"] * p)
            step += 1
            if step % hp["log_every"] == 0 or step == hp["steps"]:
                v = self.validate()
                best = min(best, v)
                history.append({"step": step, "train_loss": loss.item(), "val_loss": v, **extra})
                print(f"{run_id} step {step}/{hp['steps']} loss {loss.item():.4f} val {v:.4f} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
            if step % hp["ckpt_every"] == 0 or stop.stop:
                save()
            if stop.stop:
                progress.set_run(run_id, status="paused")
                sys.exit(0)
        save()
        final = {"model": self.net.state_dict(), "method": self.method, "seed": self.seed, "hp": hp,
                 "obs_dim": self.data.obs_dim, "n_actions": self.n_actions, "history": history,
                 "target_returns": target_returns(self.data, self.method, hp)}
        atomic_save(final, run_dir / "final.pt")
        (run_dir / "train_time_sec.json").write_text(json.dumps({"seconds_this_session": time.time() - t0}))
        progress.set_run(run_id, status="done", step=step, ckpt=str((run_dir / "final.pt").relative_to(ROOT)))


def target_returns(data: OfflineData, method: str, hp: dict) -> dict:
    """Per-vehicle target return for DT conditioning: a fixed quantile of dataset
    trajectory returns under each objective (computed from training data only)."""
    from ..envs.dispatch_env import OBJECTIVES

    q = hp.get("target_quantile", 0.9)
    tr = data.traj_train
    return {k: float(np.quantile(data.traj_returns(w)[tr], q)) for k, w in OBJECTIVES.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoint and start over")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    run_dir = ROOT / cfg["checkpoint_dir"] / a.method / f"seed{a.seed}"
    run_id = f"{cfg['name']}/{a.method}/seed{a.seed}"
    if (run_dir / "final.pt").exists() and not a.fresh:
        print(f"{run_id} already finished; use --fresh to retrain")
        return
    resource_check(f"train {run_id}")
    lower_own_priority()
    device, note = pick_device(cfg["gpu_mem_fraction"], cfg["min_free_vram_gb"], a.cpu)
    print(f"[device] {note}", flush=True)
    progress.set_run(run_id, status="running", device=note)
    data = OfflineData(load_dataset(ROOT / cfg["offline_dir"]))
    stop = StopFlag()
    Trainer(a.method, a.seed, cfg, data, device).run(run_dir, a.fresh, stop, run_id)


if __name__ == "__main__":
    main()
