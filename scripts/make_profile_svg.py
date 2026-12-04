"""Generate assets/urbandecision.svg (animated, CSS-only, GitHub-safe) from results/summary.json.

All numbers on the cards come from summary.json["headline"] (written by
urbandecision/eval/report.py). The learned route's draw time is scaled by the
measured waiting-time ratio, so the animation never claims a speed-up the
results don't show.

  python scripts/make_profile_svg.py [--summary results/summary.json] [--out assets/urbandecision.svg]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

W, H = 860, 430
BG, STREET, GREEN, BLUE, YELLOW = "#101c2b", "#354457", "#4ade80", "#60a5fa", "#fbbf24"
TEXT, MUTED, CARD = "#e2e8f0", "#94a3b8", "#16263a"
LOOP = 14.0  # seconds per loop (includes a pause at the end)

# city grid geometry
GX0, GY0, CELL, NX, NY = 70, 92, 52, 14, 4  # 14 x 4 blocks
def P(i, j):  # intersection (i, j) -> pixel
    return GX0 + i * CELL, GY0 + j * CELL


DEPOT = (0, 4)
PICKUPS = [(3, 1), (6, 3), (9, 0), (11, 2), (13, 4)]
# baseline: serves pickups with detours (street-aligned polyline through intersections)
BASE_PATH = [(0, 4), (0, 1), (3, 1), (3, 4), (6, 4), (6, 3), (6, 0), (9, 0), (9, 4), (11, 4), (11, 2), (13, 2), (13, 4)]
# learned: tighter path through the same pickups
LEARN_PATH = [(0, 4), (0, 3), (3, 3), (3, 1), (5, 1), (5, 3), (6, 3), (8, 3), (8, 0), (9, 0), (11, 0), (11, 2), (13, 2), (13, 4)]


def pts(path):
    return " ".join(f"{P(*p)[0]},{P(*p)[1]}" for p in path)


def length(path):
    return sum(abs(P(*a)[0] - P(*b)[0]) + abs(P(*a)[1] - P(*b)[1]) for a, b in zip(path, path[1:]))


def pct(t):  # seconds -> keyframe percent
    return f"{100 * t / LOOP:.2f}%"


def build(h: dict) -> str:
    wait_ratio = h["wait_policy_min"] / h["wait_baseline_min"]
    t_grid, t_dots = 0.0, 1.0
    t_blue, d_blue = 2.6, 3.0
    d_green = max(1.0, min(5.0, d_blue * wait_ratio))  # measured ratio sets relative speed
    t_green = t_blue + 0.3
    t_cards = max(t_blue + d_blue, t_green + d_green) + 0.3
    t_fade = LOOP - 1.4

    Lb, Lg = length(BASE_PATH), length(LEARN_PATH)
    css = [
        f"text{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif}}",
        f".all{{animation:fade {LOOP}s infinite}}",
        f"@keyframes fade{{0%{{opacity:0}}{pct(0.6)}{{opacity:1}}{pct(t_fade)}{{opacity:1}}{pct(LOOP - 0.4)}{{opacity:0}}100%{{opacity:0}}}}",
        f".grid{{animation:gridin {LOOP}s infinite}}",
        f"@keyframes gridin{{0%{{opacity:0}}{pct(1.0)}{{opacity:1}}100%{{opacity:1}}}}",
        f".blue{{stroke-dasharray:{Lb};animation:drawb {LOOP}s infinite linear}}",
        f"@keyframes drawb{{0%{{stroke-dashoffset:{Lb}}}{pct(t_blue)}{{stroke-dashoffset:{Lb}}}"
        f"{pct(t_blue + d_blue)}{{stroke-dashoffset:0}}100%{{stroke-dashoffset:0}}}}",
        f".gmask{{stroke-dasharray:{Lg};animation:drawg {LOOP}s infinite linear}}",
        f"@keyframes drawg{{0%{{stroke-dashoffset:{Lg}}}{pct(t_green)}{{stroke-dashoffset:{Lg}}}"
        f"{pct(t_green + d_green)}{{stroke-dashoffset:0}}100%{{stroke-dashoffset:0}}}}",
        ".dot,.card{transform-box:fill-box;transform-origin:center}",
    ]
    for k in range(len(PICKUPS)):
        t = t_dots + 0.22 * k
        css.append(f".d{k}{{animation:pop{k} {LOOP}s infinite}}")
        css.append(f"@keyframes pop{k}{{0%{{transform:scale(0)}}{pct(t)}{{transform:scale(0)}}"
                   f"{pct(t + 0.18)}{{transform:scale(1.45)}}{pct(t + 0.34)}{{transform:scale(1)}}100%{{transform:scale(1)}}}}")
    for k in range(3):
        t = t_cards + 0.25 * k
        css.append(f".c{k}{{animation:card{k} {LOOP}s infinite}}")
        css.append(f"@keyframes card{k}{{0%{{opacity:0;transform:scale(.6)}}{pct(t)}{{opacity:0;transform:scale(.6)}}"
                   f"{pct(t + 0.25)}{{opacity:1;transform:scale(1.06)}}{pct(t + 0.4)}{{opacity:1;transform:scale(1)}}"
                   f"100%{{opacity:1;transform:scale(1)}}}}")
    css.append("@media (prefers-reduced-motion:reduce){*{animation:none!important}}")

    grid = []
    for i in range(NX + 1):
        x = P(i, 0)[0]
        grid.append(f'<line x1="{x}" y1="{GY0}" x2="{x}" y2="{GY0 + NY * CELL}"/>')
    for j in range(NY + 1):
        y = P(0, j)[1]
        grid.append(f'<line x1="{GX0}" y1="{y}" x2="{GX0 + NX * CELL}" y2="{y}"/>')

    dots = "".join(
        f'<circle class="dot d{k}" cx="{P(*p)[0]}" cy="{P(*p)[1]}" r="7" fill="{YELLOW}"/>' for k, p in enumerate(PICKUPS)
    )
    dx, dy = P(*DEPOT)

    wchg = h["wait_change_pct"]
    cards = [
        ("Waiting time vs BC (lower is better)", f"{wchg:+.0f}%",
         f"DT {h['wait_policy_min']:.1f} min vs BC {h['wait_baseline_min']:.1f} min"),
        ("Requests fulfilled", f"{100 * h['fulfillment_policy']:.0f}%",
         f"DT, in-distribution (BC {100 * h['fulfillment_baseline']:.0f}%)"),
        ("Zero-shot fleet return", f"{h['zero_shot_return_policy']:.0f}",
         f"avg of 5 unseen splits (in-dist. {h['id_return_policy']:.0f})"),
    ]
    cw, ch, cy = 240, 86, 318
    card_svg = []
    for k, (title, big, sub) in enumerate(cards):
        x = 70 + k * (cw + 20)
        card_svg.append(
            f'<g class="card c{k}"><rect x="{x}" y="{cy}" width="{cw}" height="{ch}" rx="10" fill="{CARD}" stroke="{STREET}"/>'
            f'<text x="{x + 16}" y="{cy + 24}" font-size="12" fill="{MUTED}">{title}</text>'
            f'<text x="{x + 16}" y="{cy + 56}" font-size="28" font-weight="700" fill="{TEXT}">{big}</text>'
            f'<text x="{x + 16}" y="{cy + 75}" font-size="10.5" fill="{MUTED}">{sub}</text></g>'
        )

    legend_y = 40
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">
<title id="t">UrbanDecision: Transformer-based taxi dispatch</title>
<desc id="d">Animated sketch: taxi requests appear on a city grid; a baseline route and a learned Decision Transformer route serve them; measured results appear as cards. Waiting time {wchg:+.0f}% vs BC, fulfillment {100 * h['fulfillment_policy']:.0f}%, zero-shot return {h['zero_shot_return_policy']:.0f}. Source: results/summary.json.</desc>
<style>{''.join(css)}</style>
<defs><mask id="gm" maskUnits="userSpaceOnUse"><polyline class="gmask" points="{pts(LEARN_PATH)}" fill="none" stroke="#fff" stroke-width="10" stroke-linejoin="round" stroke-linecap="round"/></mask></defs>
<rect width="{W}" height="{H}" rx="14" fill="{BG}"/>
<g class="all">
<text x="70" y="{legend_y - 6}" font-size="20" font-weight="700" fill="{TEXT}">UrbanDecision</text>
<text x="{W / 2 + 60}" y="{legend_y - 6}" font-size="13" fill="{TEXT}" text-anchor="middle" font-weight="600">Transformer-based dispatch policy</text>
<g font-size="11" fill="{MUTED}">
<line x1="70" y1="{legend_y + 14}" x2="96" y2="{legend_y + 14}" stroke="{GREEN}" stroke-width="3" stroke-dasharray="6 4"/><text x="102" y="{legend_y + 18}">learned policy (Decision Transformer)</text>
<line x1="320" y1="{legend_y + 14}" x2="346" y2="{legend_y + 14}" stroke="{BLUE}" stroke-width="3"/><text x="352" y="{legend_y + 18}">baseline (behavior cloning)</text>
<circle cx="530" cy="{legend_y + 14}" r="5" fill="{YELLOW}"/><text x="540" y="{legend_y + 18}">pickup request</text>
</g>
<g class="grid" stroke="{STREET}" stroke-width="3" stroke-linecap="round">{''.join(grid)}</g>
<polyline class="blue" points="{pts(BASE_PATH)}" fill="none" stroke="{BLUE}" stroke-width="3.5" stroke-linejoin="round" stroke-linecap="round" opacity=".9"/>
<polyline points="{pts(LEARN_PATH)}" fill="none" stroke="{GREEN}" stroke-width="3.5" stroke-dasharray="9 6" stroke-linejoin="round" mask="url(#gm)"/>
{dots}
<rect x="{dx - 10}" y="{dy - 7}" width="20" height="14" rx="4" fill="{TEXT}"/>
{''.join(card_svg)}
<text x="{W - 30}" y="{H - 10}" font-size="9.5" fill="{MUTED}" text-anchor="end">routes are illustrative · numbers are measured: results/summary.json, mean of 3 seeds, NYC TLC 2024 demand in a custom simulator</text>
</g>
</svg>
"""
    return svg


def profile_snippet(s: dict) -> str:
    """Markdown block for the GitHub profile README; every number comes from summary.json."""
    M, G = s["methods"], s["zero_shot_gap"]
    raw = "https://raw.githubusercontent.com/RafatMomin/urbandecision/main/assets/urbandecision.svg"
    repo = "https://github.com/RafatMomin/urbandecision"
    rows = []
    for m, lab in [("bc", "Behaviour cloning"), ("cql", "Conservative Q-learning"), ("dt", "Decision Transformer"),
                   ("ocdt", "Objective-conditioned DT")]:
        d = M[m]["id"]
        gaps = [v["mean"] for v in G[m].values()]
        rows.append(f"| {lab} | {d['return']['mean']:.1f} | {100 * d['fulfillment_rate']['mean']:.0f}% | "
                    f"{d['wait_all_min']['mean']:.1f} | {sum(gaps) / len(gaps):.1f} |")
    return "\n".join([
        "<!-- urbandecision:start (generated by urbandecision/scripts/make_profile_svg.py from results/summary.json) -->",
        "### UrbanDecision &nbsp;<sub>offline reinforcement learning for taxi dispatch, tested zero-shot</sub>",
        "",
        f'<a href="{repo}"><img src="{raw}" width="100%" alt="UrbanDecision: animated sketch of a Transformer-based taxi dispatch policy on a city grid, with measured results"></a>',
        "",
        "Can a Decision Transformer learn taxi dispatch from logged trajectories alone and still work on demand "
        "patterns and neighbourhoods it never saw? I built a Gymnasium fleet simulator on ~9.7M real NYC taxi trips, "
        "trained BC, CQL and two Decision Transformers offline, and tested them on weekends, an unseen month, "
        "July 4th, Brooklyn and Queens. The DT serves far more requests than behaviour cloning and degrades least "
        "under demand shift, but it does not win on scalar return.",
        "",
        "| Method (3 seeds) | Return, in-dist. | Requests fulfilled | Avg wait (min) | Avg zero-shot gap (5 splits) |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
        f"<sub>Generated from <a href=\"{repo}/blob/main/results/summary.json\">results/summary.json</a>. "
        "Lower wait and gap are better. Simulator, scripted behaviour data and limitations are described in the repo.</sub>",
        "",
        "![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white) "
        "![Gymnasium](https://img.shields.io/badge/Gymnasium-0081A5?style=flat&logo=openaigym&logoColor=white) "
        "![Decision Transformer](https://img.shields.io/badge/Transformers-Decision%20Transformer-4ade80?style=flat) "
        "![GeoPandas](https://img.shields.io/badge/GeoPandas-139C5A?style=flat&logo=pandas&logoColor=white)",
        "",
        f"[Repository]({repo}) · [Results]({repo}#results) · [Limitations]({repo}#limitations)",
        "<!-- urbandecision:end -->",
        "",
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(ROOT / "results" / "summary.json"))
    ap.add_argument("--out", default=str(ROOT / "assets" / "urbandecision.svg"))
    ap.add_argument("--snippet", help="also write the profile README markdown block to this path")
    a = ap.parse_args()
    s = json.loads(Path(a.summary).read_text())
    h = s["headline"]
    if a.snippet:
        Path(a.snippet).write_text(profile_snippet(s), encoding="utf-8")
        print(f"wrote {a.snippet}")
    svg = build(h)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(svg, encoding="utf-8")
    print(f"wrote {a.out} ({len(svg.encode()) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
