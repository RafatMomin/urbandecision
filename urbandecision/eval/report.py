"""Aggregate results/raw/*.json -> results/*.csv, results/summary.json, figures, README tables.

Nothing here is typed by hand: every number in the README results section and in
the profile SVG is produced by this script from evaluation runs.

  python -m urbandecision.eval.report [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..algos.train import load_config
from ..splits import SPLITS

ROOT = Path(__file__).resolve().parents[2]
METHODS = ["bc", "cql", "dt", "ocdt"]
LABEL = {
    "bc": "BC",
    "cql": "CQL",
    "dt": "DT",
    "ocdt": "OC-DT",
    "ref_greedy": "Greedy (ref.)",
    "ref_demand_chasing": "Demand-chasing (ref.)",
}
METRICS = {
    "return": ("Return", "higher is better"),
    "wait_all_min": ("Wait (min)", "lower is better"),
    "fulfillment_rate": ("Fulfilled", "higher is better"),
    "empty_miles_per_vehicle": ("Empty mi/veh", "lower is better"),
}
# colorblind-safe categorical slots (validated: dataviz validator, light mode, adjacent pairs)
COLORS = {"bc": "#257de0", "cql": "#f47230", "dt": "#00b894", "ocdt": "#f2a600",
          "ref_greedy": "#6b6b6b", "ref_demand_chasing": "#a3a3a3"}
HEADLINE = {  # pre-registered before results were seen
    "policy": "dt",
    "baseline": "bc",
    "zero_shot_splits": ["zs_weekend", "zs_july", "zs_holiday", "zs_brooklyn", "zs_queens"],
}


def load_raw(raw: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(raw.glob("*.json")):
        m = re.match(r"(.+)__s(\d+)__([a-z_]+?)(?:__obj-(\w+))?\.json$", f.name)
        if not m:
            continue
        method, seed, split, obj = m.groups()
        for ep in json.loads(f.read_text()):
            rows.append({"method": method, "seed": int(seed), "split": split, "objective": obj or "", **ep,
                         "source": f"results/raw/{f.name}"})
    return pd.DataFrame(rows)


def mean_std(x: pd.Series) -> dict:
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else None, "n_seeds": int(len(x))}


def fmt(d: dict, nd=2, pct=False) -> str:
    if d is None:
        return "–"
    k = 100 if pct else 1
    s = f"{d['mean'] * k:.{nd}f}"
    if d.get("std") is not None:
        s += f" ± {d['std'] * k:.{nd}f}"
    return s


def build(cfg: dict):
    res = ROOT / cfg["results_dir"]
    df = load_raw(res / "raw")
    main = df[df["objective"] == ""]
    # per-seed means over episodes, then mean ± std over seeds
    per_seed = main.groupby(["method", "seed", "split"])[list(METRICS) + ["wait_served_min", "revenue"]].mean().reset_index()
    per_seed.to_csv(res / "per_seed_metrics.csv", index=False)
    main.drop(columns=["source"]).to_csv(res / "episodes.csv", index=False)

    summary = {
        "generated_by": "urbandecision/eval/report.py",
        "sources": "results/raw/*.json (one file per method x seed x split)",
        "config": cfg["name"],
        "episodes_per_split": cfg["eval"]["episodes_per_split"],
        "seeds": cfg["seeds"],
        "splits": {k: SPLITS[k][2] for k in cfg["eval"]["splits"]},
        "methods": {},
        "zero_shot_gap": {},
        "objective_sweep": {},
    }
    rows = []
    for (method, split), g in per_seed.groupby(["method", "split"]):
        entry = {k: mean_std(g[k]) for k in list(METRICS) + ["wait_served_min", "revenue"]}
        summary["methods"].setdefault(method, {})[split] = entry
        rows.append({"method": method, "split": split, **{f"{k}_mean": v["mean"] for k, v in entry.items()},
                     **{f"{k}_std": v["std"] for k, v in entry.items()}})
    pd.DataFrame(rows).to_csv(res / "summary_metrics.csv", index=False)

    gap_rows = []
    for method, g in per_seed.groupby("method"):
        idr = g[g["split"] == "id"].set_index("seed")["return"]
        for split in cfg["eval"]["splits"]:
            if split == "id":
                continue
            zr = g[g["split"] == split].set_index("seed")["return"]
            gap = (idr - zr).dropna()
            if len(gap):
                summary["zero_shot_gap"].setdefault(method, {})[split] = mean_std(gap)
                gap_rows.append({"method": method, "split": split, "gap_mean": gap.mean(),
                                 "gap_std": gap.std(ddof=1) if len(gap) > 1 else np.nan})
    pd.DataFrame(gap_rows).to_csv(res / "zero_shot_gap.csv", index=False)

    sweep = df[df["objective"] != ""]
    if len(sweep):
        ps = sweep.groupby(["method", "seed", "objective"])[["wait_served_min", "wait_all_min", "revenue",
                                                              "fulfillment_rate", "return",
                                                              "empty_miles_per_vehicle"]].mean().reset_index()
        ps.to_csv(res / "objective_sweep.csv", index=False)
        for (method, obj), g in ps.groupby(["method", "objective"]):
            summary["objective_sweep"].setdefault(method, {})[obj] = {
                k: mean_std(g[k]) for k in ["wait_served_min", "wait_all_min", "revenue", "fulfillment_rate",
                                            "empty_miles_per_vehicle"]}

    summary["headline"] = headline(summary)
    (res / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary, per_seed, df


def headline(s: dict) -> dict:
    p, b = HEADLINE["policy"], HEADLINE["baseline"]
    M = s["methods"]
    if p not in M or b not in M or "id" not in M[p]:
        return {}
    wp, wb = M[p]["id"]["wait_all_min"]["mean"], M[b]["id"]["wait_all_min"]["mean"]
    zs = [M[p][k]["return"]["mean"] for k in HEADLINE["zero_shot_splits"] if k in M[p]]
    zsb = [M[b][k]["return"]["mean"] for k in HEADLINE["zero_shot_splits"] if k in M[b]]
    out = {
        "definition": f"{p.upper()} vs {b.upper()} on the in-distribution split; zero-shot return = mean over "
                      f"{', '.join(HEADLINE['zero_shot_splits'])}. Pre-registered in report.py.",
        "policy": p,
        "baseline": b,
        "wait_change_pct": 100.0 * (wp - wb) / wb,
        "wait_policy_min": wp,
        "wait_baseline_min": wb,
        "fulfillment_policy": M[p]["id"]["fulfillment_rate"]["mean"],
        "fulfillment_baseline": M[b]["id"]["fulfillment_rate"]["mean"],
        "id_return_policy": M[p]["id"]["return"]["mean"],
        "zero_shot_return_policy": float(np.mean(zs)) if zs else None,
        "zero_shot_return_baseline": float(np.mean(zsb)) if zsb else None,
    }
    if "ref_greedy" in M and "id" in M["ref_greedy"]:
        out["fulfillment_greedy_ref"] = M["ref_greedy"]["id"]["fulfillment_rate"]["mean"]
        out["wait_greedy_ref_min"] = M["ref_greedy"]["id"]["wait_all_min"]["mean"]
    return out


# ---------------------------------------------------------------------- figures
def figures(s: dict, per_seed: pd.DataFrame, cfg: dict):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / cfg["results_dir"] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "axes.labelcolor": "#333333", "xtick.color": "#555555",
                         "ytick.color": "#555555", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "legend.frameon": False})
    splits = cfg["eval"]["splits"]
    series = [m for m in ["ref_greedy", "ref_demand_chasing"] + METHODS if m in s["methods"]]

    def grouped(ax, metric, pct=False, title=None):
        n = len(series)
        width = 0.8 / n
        x = np.arange(len(splits))
        for i, m in enumerate(series):
            mu = [s["methods"][m].get(sp, {}).get(metric, {}).get("mean", np.nan) for sp in splits]
            sd = [s["methods"][m].get(sp, {}).get(metric, {}).get("std") or 0 for sp in splits]
            k = 100 if pct else 1
            ax.bar(x + (i - (n - 1) / 2) * width, np.array(mu) * k, width * 0.92, yerr=np.array(sd) * k,
                   color=COLORS[m], label=LABEL[m], hatch="//" if m.startswith("ref") else None,
                   edgecolor="white", linewidth=0.6, error_kw={"elinewidth": 1, "ecolor": "#333333", "capsize": 2})
        ax.set_xticks(x, [sp.replace("zs_", "zero-shot\n") if sp != "id" else "in-dist." for sp in splits])
        ax.axhline(0, color="#888888", linewidth=0.8)
        ax.set_title(title or METRICS[metric][0] + f"  ({METRICS[metric][1]})", loc="left", fontsize=10)

    fig, ax = plt.subplots(figsize=(10, 4))
    grouped(ax, "return", title="Average episodic fleet return (higher is better), mean ± std over 3 seeds")
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "returns_by_split.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (metric, pct) in zip(axes, [("wait_all_min", False), ("fulfillment_rate", True),
                                        ("empty_miles_per_vehicle", False)]):
        grouped(ax, metric, pct)
        if pct:
            ax.set_ylabel("%")
        ax.tick_params(axis="x", labelsize=8)
    axes[1].legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "service_metrics.png", dpi=160)
    plt.close(fig)

    # zero-shot gap
    gsplits = [sp for sp in splits if sp != "id"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    gm = [m for m in series if m in s["zero_shot_gap"]]
    width = 0.8 / max(len(gm), 1)
    for i, m in enumerate(gm):
        mu = [s["zero_shot_gap"][m].get(sp, {}).get("mean", np.nan) for sp in gsplits]
        sd = [s["zero_shot_gap"][m].get(sp, {}).get("std") or 0 for sp in gsplits]
        ax.bar(np.arange(len(gsplits)) + (i - (len(gm) - 1) / 2) * width, mu, width * 0.92, yerr=sd,
               color=COLORS[m], label=LABEL[m], hatch="//" if m.startswith("ref") else None, edgecolor="white",
               error_kw={"elinewidth": 1, "ecolor": "#333333", "capsize": 2})
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.set_xticks(np.arange(len(gsplits)), [sp.replace("zs_", "") for sp in gsplits])
    ax.set_title("Zero-shot gap = in-distribution return − zero-shot return (lower is better)", loc="left", fontsize=10)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "zero_shot_gap.png", dpi=160)
    plt.close(fig)

    # objective sweep: waiting vs revenue
    if "ocdt" in s["objective_sweep"]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        objs = ["min_wait", "balanced", "max_revenue"]
        for ax, (metric, lab) in zip(axes, [("wait_served_min", "Mean wait of served passengers (min)"),
                                            ("revenue", "Fleet revenue per episode ($)")]):
            for j, m in enumerate(["dt", "ocdt"]):
                sw = s["objective_sweep"].get(m)
                if not sw:
                    continue
                mu = [sw[o][metric]["mean"] for o in objs]
                sd = [sw[o][metric]["std"] or 0 for o in objs]
                ax.bar(np.arange(3) + (j - 0.5) * 0.38, mu, 0.36, yerr=sd, color=COLORS[m], label=LABEL[m],
                       edgecolor="white", error_kw={"elinewidth": 1, "ecolor": "#333333", "capsize": 2})
                for xi, (v, e) in enumerate(zip(mu, sd)):
                    ax.text(xi + (j - 0.5) * 0.38, v + e + 0.01 * max(mu), f"{v:.1f}" if metric != "revenue" else f"{v:.0f}",
                            ha="center", va="bottom", fontsize=8, color="#333333")
            ax.set_xticks(range(3), ["objective:\nmin_wait", "objective:\nbalanced", "objective:\nmax_revenue"])
            ax.set_title(lab, loc="left", fontsize=10)
        axes[0].legend(fontsize=9)
        fig.suptitle("Steering one model with the objective token (in-distribution split). "
                     "Plain DT ignores the token (control).", fontsize=10, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(out / "objective_sweep.png", dpi=160)
        plt.close(fig)

    # training curves
    import torch

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
    for ax, m in zip(axes, METHODS):
        for sd in cfg["seeds"]:
            f = ROOT / cfg["checkpoint_dir"] / m / f"seed{sd}" / "final.pt"
            if f.exists():
                h = torch.load(f, map_location="cpu", weights_only=False)["history"]
                ax.plot([r["step"] for r in h], [r["val_loss"] for r in h], color=COLORS[m],
                        alpha=0.5 + 0.25 * sd, linewidth=2, label=f"seed {sd}")
        ax.set_title(f"{LABEL[m]} validation loss", loc="left", fontsize=10)
        ax.set_xlabel("step")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------- README tables
def tables_md(s: dict, cfg: dict) -> str:
    splits = cfg["eval"]["splits"]
    series = [m for m in ["ref_greedy", "ref_demand_chasing"] + METHODS if m in s["methods"]]
    L = [f"_Generated by `urbandecision/eval/report.py` from `results/raw/*.json` → `results/summary.json`. "
         f"{s['episodes_per_split']} evaluation episodes per split; learned methods: mean ± std over seeds "
         f"{s['seeds']}; reference heuristics are deterministic (one run)._", ""]
    for metric, (name, better) in METRICS.items():
        pct = metric == "fulfillment_rate"
        L += [f"**{name}** ({better}{', %' if pct else ''})", "",
              "| Method | " + " | ".join(sp for sp in splits) + " |", "|---|" + "---:|" * len(splits)]
        for m in series:
            cells = [fmt(s["methods"][m].get(sp, {}).get(metric), 1 if pct or metric == "return" else 2, pct)
                     for sp in splits]
            L.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
        L.append("")
    gsplits = [sp for sp in splits if sp != "id"]
    L += ["**Zero-shot gap** (in-distribution return − zero-shot return; lower is better)", "",
          "| Method | " + " | ".join(gsplits) + " |", "|---|" + "---:|" * len(gsplits)]
    for m in series:
        if m in s["zero_shot_gap"]:
            L.append(f"| {LABEL[m]} | " + " | ".join(fmt(s["zero_shot_gap"][m].get(sp), 1) for sp in gsplits) + " |")
    L.append("")
    if s["objective_sweep"]:
        L += ["**Objective steering** (in-distribution split; same trained model, different objective token)", "",
              "| Model | Objective | Wait, served (min) | Wait, all (min) | Revenue ($) | Fulfilled (%) | Empty mi/veh |",
              "|---|---|---:|---:|---:|---:|---:|"]
        for m in ["ocdt", "dt"]:
            for o in ["min_wait", "balanced", "max_revenue"]:
                d = s["objective_sweep"].get(m, {}).get(o)
                if d:
                    L.append(f"| {LABEL[m]} | {o} | {fmt(d['wait_served_min'])} | {fmt(d['wait_all_min'])} | "
                             f"{fmt(d['revenue'], 0)} | {fmt(d['fulfillment_rate'], 1, True)} | "
                             f"{fmt(d['empty_miles_per_vehicle'])} |")
        L.append("")
    return "\n".join(L)


def inject_readme(md: str):
    readme = ROOT / "README.md"
    if not readme.exists():
        return
    t = readme.read_text(encoding="utf-8")
    a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if a in t and b in t:
        t = t.split(a)[0] + a + "\n" + md + "\n" + b + t.split(b)[1]
        readme.write_text(t, encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    cfg = load_config(ap.parse_args(argv).config)
    s, per_seed, _ = build(cfg)
    figures(s, per_seed, cfg)
    md = tables_md(s, cfg)
    (ROOT / cfg["results_dir"] / "tables.md").write_text(md, encoding="utf-8")
    if cfg["name"] == "default":
        inject_readme(md)
    print(json.dumps(s.get("headline", {}), indent=2))


if __name__ == "__main__":
    main()
