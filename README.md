# UrbanDecision

<p align="center"><img src="assets/urbandecision.svg" width="100%" alt="Animated sketch of the project: taxi requests appear on a city grid, a baseline route and a learned Decision Transformer route serve them, and measured results appear as cards."></p>

**UrbanDecision tests whether a Decision Transformer (a GPT-style model that
predicts the next action from recent history) can learn to dispatch and reposition
taxis purely from logged trajectories, with no trial-and-error in the real city,
and then still work when the demand pattern or the neighbourhood changes.** Demand comes
from ~9.7 million real NYC yellow-taxi trips (Mar, Apr, Jul 2024). The fleet runs in
a custom Gymnasium simulator, and we compare four offline methods, each trained with 3
seeds, on one in-distribution and five zero-shot test splits. Every number below
is produced by a script from a results file. Where the transformer loses, we say so.

## Research question

> Can a Decision Transformer learn taxi dispatch and repositioning from offline
> trajectories, and then work **zero-shot** on demand patterns (weekends, a holiday,
> an unseen month) and **regions** (Brooklyn, Queens) it never saw in training?

A second question: if we also condition the transformer on an **objective token**
("minimise waiting", "maximise revenue", "balanced"), can one trained model be
steered at test time to trade passenger waiting time for revenue?

## How it works

```mermaid
flowchart LR
    A[NYC TLC trip records<br/>Mar, Apr, Jul 2024] -->|clean + aggregate<br/>pandas / GeoPandas| B[(demand per zone x 15 min<br/>OD travel times + fares)]
    B --> C[Gymnasium simulator<br/>40 taxis, per-vehicle decisions]
    C -->|8 behaviour policies<br/>Manhattan training weekdays| D[(offline dataset<br/>D4RL format, ~317k decisions)]
    D --> E1[Behaviour Cloning]
    D --> E2[Conservative Q-Learning]
    D --> E3[Decision Transformer]
    D --> E4[Objective-conditioned DT]
    E1 & E2 & E3 & E4 --> F{evaluate, no fine-tuning}
    F --> G1[in-distribution:<br/>held-out Manhattan weekdays]
    F --> G2[zero-shot temporal:<br/>weekends, July, July 4th]
    F --> G3[zero-shot spatial:<br/>Brooklyn, Queens]
```

**1. Data.** `scripts/download_data.sh` fetches the TLC parquet files and the taxi-zone
shapefile. `urbandecision/data/preprocess.py` drops bad timestamps, zero-distance,
implausible-speed and unknown-zone trips (~95% of trips are kept), then builds:
demand counts per (date, 15-min bucket, origin zone, destination zone), median
OD travel time, distance and fare, and an hour-of-day traffic multiplier.

**2. Simulator** (`urbandecision/envs/`). A region is a borough's taxi zones
(Manhattan 62, Brooklyn 53, Queens 44 after dropping zones with almost no
trips). Requests are Poisson-sampled from the real per-(zone, 15 min) demand of a
given date, and passengers give up after 10 minutes. Every 2 minutes each **idle** taxi
decides, using one shared policy (a decentralised, per-vehicle formulation):

| | |
|---|---|
| **Observation** (67 numbers) | for its own zone and its 8 nearest zones (sorted by travel time): waiting requests, oldest wait, oldest fare, idle taxis, taxis arriving soon, demand in the last 15 min, travel time. Plus time of day and fleet-level load. |
| **Action** (9 choices) | "go to candidate zone *k*": if someone is waiting there, pick up the oldest request; otherwise drive there empty (k = own zone means stay). |
| **Reward vector** | revenue ($), passenger wait (min), empty miles, fulfilled (0/1). The scalar reward is a weighted sum. "Balanced" weights are used for the main results. |

Observations and actions are **ego-centric** (no zone IDs), which is what makes
zero-shot transfer to another borough possible at all.

**3. Offline data** (`urbandecision/data/offline.py`). NYC data has no persistent
driver IDs, so we cannot recover real driver trajectories. Instead we run 8
behaviour policies on real Manhattan training-weekday demand: greedy
nearest-vehicle dispatch, random repositioning, demand-chasing, fare-seeking, and
an ε = 0.3 noisy version of each. That gives 60 episodes per policy, saved in D4RL style
(`observations, actions, rewards[4], terminals, timeouts`).

**4. Methods** (`urbandecision/algos/`). All four share one data loader and one evaluation harness:

| Method | What it learns | Size |
|---|---|---|
| **BC**: Behaviour Cloning | imitate the action in the data (cross-entropy) | MLP 2x256 |
| **CQL**: Conservative Q-Learning (discrete) | Q-values, pushed down for actions the data never took | MLP 2x256, α = 1 |
| **DT**: Decision Transformer | next action given the last 20 (return-to-go, state, action) steps | 3 layers, 128-d, 4 heads |
| **OC-DT**: Objective-conditioned DT | same, plus an embedding of the objective weight vector added to every token. Trained on random objectives, steered at test time. | same |

The DTs are conditioned on the 90th-percentile per-vehicle return in the training data
(fixed in advance, not tuned on test splits).

**5. Evaluation** (`urbandecision/eval/`). Every method runs the *same* episodes
(same dates, start times and random seeds): 40 two-hour episodes per split, 40 taxis.
Learned methods are trained with 3 seeds and reported as mean ± std over seeds.
Two hand-written heuristics, greedy dispatch and demand-chasing, are shown for reference.

## Setup

```bash
git clone https://github.com/RafatMomin/urbandecision && cd urbandecision
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # or the CPU wheel
pip install -r requirements.txt
pytest -q                                               # simulator tests (needs data, see below)
```

## Reproduce

```bash
bash scripts/download_data.sh                          # ~175 MB of TLC parquet + zone shapefile
python scripts/run_pipeline.py --config configs/smoke.yaml   # 1-minute end-to-end check
python scripts/run_pipeline.py                         # full run: data, offline data, 12 trainings, eval, report
python scripts/make_profile_svg.py                     # regenerate assets/urbandecision.svg from results
```

Everything is **resumable**. Interrupt it at any point (Ctrl-C, preemption, closing
the laptop), then run `bash scripts/resume_all.sh`. Training checkpoints
(`checkpoints/<method>/seed<k>/last.pt`) hold the model, optimizer, scheduler, step and all
RNG states, and are written atomically every few thousand steps and on SIGINT/SIGTERM. Data shards and
evaluation results are cached with done-markers. `PROGRESS.md` / `progress.json` show the state
of each phase. The training process lowers its own CPU priority and, if another job is
using the GPU, caps itself at 25% of VRAM (or falls back to CPU below 2 GB free).

## Results

<!-- RESULTS:START -->
_Generated by `urbandecision/eval/report.py` from `results/raw/*.json` → `results/summary.json`. 40 evaluation episodes per split; learned methods: mean ± std over seeds [0, 1, 2]; reference heuristics are deterministic (one run)._

**Return** (higher is better)

| Method | id | zs_weekend | zs_july | zs_holiday | zs_brooklyn | zs_queens |
|---|---:|---:|---:|---:|---:|---:|
| Greedy (ref.) | 71.3 | 62.8 | 73.1 | 57.2 | -13.2 | 52.0 |
| Demand-chasing (ref.) | -45.5 | -69.0 | -59.5 | -121.9 | -83.3 | -123.5 |
| BC | 68.5 ± 3.9 | 56.9 ± 9.9 | 58.4 ± 7.5 | 22.6 ± 5.8 | 71.2 ± 1.5 | 39.3 ± 1.9 |
| CQL | 99.5 ± 1.3 | 83.4 ± 0.5 | 84.3 ± 0.9 | 50.1 ± 1.8 | 71.5 ± 2.5 | 41.8 ± 9.4 |
| DT | 61.0 ± 3.3 | 55.8 ± 2.1 | 56.7 ± 2.0 | 45.4 ± 1.2 | 41.3 ± 7.7 | 46.5 ± 6.1 |
| OC-DT | 39.7 ± 7.6 | 44.1 ± 4.6 | 41.6 ± 6.0 | 41.5 ± 1.9 | 31.1 ± 3.5 | 31.5 ± 6.9 |

**Wait (min)** (lower is better)

| Method | id | zs_weekend | zs_july | zs_holiday | zs_brooklyn | zs_queens |
|---|---:|---:|---:|---:|---:|---:|
| Greedy (ref.) | 8.30 | 7.75 | 7.81 | 6.06 | 12.50 | 10.06 |
| Demand-chasing (ref.) | 9.66 | 9.46 | 9.61 | 9.25 | 12.83 | 10.88 |
| BC | 7.50 ± 0.11 | 7.29 ± 0.26 | 7.41 ± 0.15 | 7.05 ± 0.15 | 8.37 ± 0.04 | 9.13 ± 0.04 |
| CQL | 6.74 ± 0.04 | 6.59 ± 0.02 | 6.70 ± 0.04 | 6.10 ± 0.12 | 8.45 ± 0.11 | 9.16 ± 0.07 |
| DT | 8.44 ± 0.13 | 7.97 ± 0.08 | 8.19 ± 0.13 | 6.84 ± 0.11 | 9.95 ± 0.41 | 9.71 ± 0.06 |
| OC-DT | 8.90 ± 0.10 | 8.31 ± 0.13 | 8.53 ± 0.20 | 7.09 ± 0.09 | 10.42 ± 0.22 | 9.86 ± 0.18 |

**Fulfilled** (higher is better, %)

| Method | id | zs_weekend | zs_july | zs_holiday | zs_brooklyn | zs_queens |
|---|---:|---:|---:|---:|---:|---:|
| Greedy (ref.) | 91.9 | 93.6 | 93.9 | 97.4 | 57.9 | 65.7 |
| Demand-chasing (ref.) | 85.1 | 88.0 | 87.7 | 94.2 | 54.0 | 68.3 |
| BC | 60.0 ± 1.1 | 61.6 ± 2.9 | 61.6 ± 3.3 | 74.7 ± 3.1 | 28.2 ± 0.3 | 43.6 ± 1.5 |
| CQL | 52.5 ± 0.5 | 56.0 ± 1.2 | 54.4 ± 1.5 | 66.0 ± 1.0 | 31.8 ± 1.8 | 44.7 ± 2.6 |
| DT | 79.1 ± 1.9 | 78.0 ± 1.2 | 77.9 ± 1.7 | 76.3 ± 2.6 | 39.6 ± 2.5 | 53.4 ± 2.4 |
| OC-DT | 81.1 ± 1.5 | 81.0 ± 1.2 | 82.9 ± 1.8 | 80.5 ± 2.4 | 43.2 ± 1.3 | 55.4 ± 2.0 |

**Empty mi/veh** (lower is better)

| Method | id | zs_weekend | zs_july | zs_holiday | zs_brooklyn | zs_queens |
|---|---:|---:|---:|---:|---:|---:|
| Greedy (ref.) | 3.22 | 2.71 | 2.77 | 1.25 | 3.67 | 4.70 |
| Demand-chasing (ref.) | 7.47 | 7.95 | 7.67 | 8.88 | 6.40 | 13.09 |
| BC | 2.28 ± 0.15 | 1.94 ± 0.40 | 2.14 ± 0.39 | 1.95 ± 0.34 | 0.54 ± 0.04 | 3.63 ± 0.06 |
| CQL | 0.91 ± 0.03 | 0.82 ± 0.06 | 0.95 ± 0.08 | 0.68 ± 0.08 | 0.73 ± 0.15 | 3.75 ± 0.47 |
| DT | 3.06 ± 0.20 | 2.29 ± 0.03 | 2.42 ± 0.11 | 0.89 ± 0.10 | 1.57 ± 0.29 | 3.99 ± 0.36 |
| OC-DT | 3.78 ± 0.36 | 2.78 ± 0.19 | 3.18 ± 0.30 | 1.14 ± 0.17 | 1.91 ± 0.13 | 4.65 ± 0.38 |

**Zero-shot gap** (in-distribution return − zero-shot return; lower is better)

| Method | zs_weekend | zs_july | zs_holiday | zs_brooklyn | zs_queens |
|---|---:|---:|---:|---:|---:|
| Greedy (ref.) | 8.5 | -1.8 | 14.1 | 84.5 | 19.3 |
| Demand-chasing (ref.) | 23.5 | 14.0 | 76.4 | 37.7 | 78.0 |
| BC | 11.7 ± 6.0 | 10.1 ± 3.9 | 46.0 ± 2.3 | -2.7 ± 3.4 | 29.2 ± 2.4 |
| CQL | 16.1 ± 1.5 | 15.2 ± 1.9 | 49.5 ± 2.9 | 28.1 ± 3.6 | 57.7 ± 10.7 |
| DT | 5.2 ± 4.7 | 4.3 ± 4.0 | 15.7 ± 2.4 | 19.7 ± 4.4 | 14.5 ± 5.9 |
| OC-DT | -4.4 ± 3.7 | -1.9 ± 1.7 | -1.8 ± 6.2 | 8.6 ± 5.5 | 8.2 ± 0.8 |

**Objective steering** (in-distribution split; same trained model, different objective token)

| Model | Objective | Wait, served (min) | Wait, all (min) | Revenue ($) | Fulfilled (%) | Empty mi/veh |
|---|---|---:|---:|---:|---:|---:|
| OC-DT | min_wait | 8.47 ± 0.19 | 8.76 ± 0.15 | 1935 ± 34 | 81.3 ± 0.5 | 3.84 ± 0.31 |
| OC-DT | balanced | 8.64 ± 0.16 | 8.90 ± 0.10 | 1937 ± 28 | 81.1 ± 1.5 | 3.78 ± 0.36 |
| OC-DT | max_revenue | 8.87 ± 0.23 | 9.06 ± 0.17 | 2005 ± 51 | 84.1 ± 1.8 | 4.35 ± 0.43 |
| DT | min_wait | 8.01 ± 0.21 | 8.44 ± 0.13 | 1898 ± 59 | 79.1 ± 1.9 | 3.06 ± 0.20 |
| DT | balanced | 8.01 ± 0.21 | 8.44 ± 0.13 | 1898 ± 59 | 79.1 ± 1.9 | 3.06 ± 0.20 |
| DT | max_revenue | 8.01 ± 0.21 | 8.44 ± 0.13 | 1898 ± 59 | 79.1 ± 1.9 | 3.06 ± 0.20 |

<!-- RESULTS:END -->

All tables above and the figures below are generated by `urbandecision/eval/report.py`.
The raw per-episode results are in `results/raw/`, aggregated in `results/summary.json`,
`results/summary_metrics.csv`, `results/zero_shot_gap.csv` and `results/objective_sweep.csv`.
Compute time is in `results/compute_time.json`.

<p align="center"><img src="results/figures/returns_by_split.png" width="100%" alt="Grouped bar chart of fleet return per method and split"></p>
<p align="center"><img src="results/figures/service_metrics.png" width="100%" alt="Waiting time, fulfillment rate and empty miles per method and split"></p>
<p align="center"><img src="results/figures/zero_shot_gap.png" width="100%" alt="Zero-shot gap per method and split"></p>
<p align="center"><img src="results/figures/objective_sweep.png" width="100%" alt="OC-DT waiting time and revenue under three objective tokens, with plain DT as a control"></p>

### What the results say (and don't)

Read these together with the tables. They are qualitative statements about those numbers.

1. **No method wins everywhere, and the Decision Transformer does not win on return.**
   In-distribution, CQL has the highest return, BC is second, and DT is below both.
   The pre-registered headline comparison (DT vs BC, in-distribution) is mixed: DT
   fulfills clearly more requests, but its average passenger wait is *longer*.
2. **CQL's high return partly exploits the reward.** CQL has the lowest fulfillment of the
   learned methods and the fewest empty miles: it mostly serves nearby requests and lets
   far ones time out. Our per-vehicle reward does not penalise abandoned requests (see
   Limitations), so this scores well on return while serving fewer people. Return alone is not a
   good summary here, which is why we report the four service metrics separately.
3. **The DTs are the most robust under demand shift.** DT and OC-DT have the smallest
   zero-shot gaps on the temporal splits (weekend, unseen month, July 4th). OC-DT's gaps are
   within noise of zero, though from a lower in-distribution starting point. On the July 4th
   split BC and CQL lose a large share of their in-distribution return while the DTs lose
   much less. CQL still has the highest absolute holiday return, though, because it starts much higher.
4. **Spatial transfer is mixed.** In Queens DT has the highest learned-method return (with
   large seed variance, overlapping CQL) and
   the highest fulfillment along with OC-DT. In Brooklyn BC and CQL have higher return
   than the DTs, while the DTs still fulfill more requests. Every method,
   including the centralised greedy reference, fulfills far fewer requests in Brooklyn and Queens.
   Larger zones and longer pickup drives make those regions harder, not only unfamiliar.
5. **Objective steering works only weakly.** Switching OC-DT's objective token moves its behaviour in the
   intended direction: `max_revenue` gives the highest revenue and the longest waits,
   `min_wait` the shortest waits. But the differences are small, about 1.5 to 2 standard deviations
   across 3 seeds. `max_revenue` also fulfills slightly more requests, so this is not a clean
   trade-off curve. Plain DT, the control, is unaffected by the token, as it should be. This is
   suggestive, not a strong result.
6. **Hand-written heuristics still fulfill the most requests** in every split (greedy
   dispatch everywhere except Queens, where demand-chasing is slightly higher). The learned
   per-vehicle policies only see a local neighbourhood, while greedy matches requests
   with global information.

**Bottom line:** from scripted offline data, a small Decision Transformer learned a dispatch
policy that serves many more requests than behaviour cloning and degrades least under
temporal demand shift. It does not beat CQL or BC on the scalar return, and its waiting times are longer.

## Limitations

- **Synthetic behaviour data.** TLC records have no persistent driver IDs, so the
  offline dataset comes from scripted behaviour policies running on real demand,
  not from real drivers. Methods are judged by how well they extract a good policy
  from a mix of good and bad scripted behaviour.
- **Simplified simulator.** Zone-level (not street-level) movement; travel times are
  median OD times times an hour-of-day multiplier (no live traffic). Each taxi carries one
  passenger at a time, there is no pooling, and passengers give up after a fixed 10 minutes.
  Only trips that start and end inside the region are simulated.
- **Demand volume is normalised per region.** Each borough's demand is scaled so that its
  average weekday request rate (06–23 h, Mar–Apr) is 1.5 requests/min for a 40-taxi
  fleet. Brooklyn and Queens therefore differ from Manhattan in *where* and *when*
  demand appears and in the road geometry, but not in total volume. Without this, the
  outer boroughs have so few yellow-taxi trips that every policy looks the same.
  Within Manhattan, weekend/July/holiday volumes are **not** re-normalised.
- **Decentralised policies vs a centralised heuristic.** Learned policies decide per taxi from
  a local view; the greedy reference matches requests to the nearest idle taxi
  using global information. It is a strong reference that the learned methods are not
  expected to beat.
- **Reward attribution.** Rewards are credited to the taxi that made a decision, at decision
  time. Requests that time out are not penalised in the reward (they *are* counted in the
  waiting-time and fulfillment metrics, at the 10-minute cap).
- **Scale.** 3 seeds, 40 evaluation episodes per split, small models. Differences
  within about one standard deviation should not be read as real.
- **Objective token, not language.** OC-DT is conditioned on a 4-number weight vector, not on
  natural-language task descriptions as in TG-DT.

## Related work

Short, beginner-friendly summaries and what we borrow are in [`docs/related_work.md`](docs/related_work.md).

- X. Zhang, J. Martinez, Y. Li, Y. Zhang. *Decision Transformers As Zero-Shot Learners via Text-Behavior Alignment.* ICML 2026. [poster page](https://icml.cc/virtual/2026/poster/62096)
- X. Zhao, Y. Zhang, X. Zhang, Y. Yang, Y. Xie, Y. Li, J. Luo. *Urban-Focused Multi-Task Offline Reinforcement Learning with Contrastive Data Sharing.* KDD 2024. [arXiv:2406.14054](https://arxiv.org/abs/2406.14054)

```bibtex
@inproceedings{zhang2026tgdt,
  title     = {Decision Transformers As Zero-Shot Learners via Text-Behavior Alignment},
  author    = {Zhang, Xin and Martinez, Jonathan and Li, Yanhua and Zhang, Yingxue},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {306},
  year      = {2026}
}
@inproceedings{zhao2024moda,
  title     = {Urban-Focused Multi-Task Offline Reinforcement Learning with Contrastive Data Sharing},
  author    = {Zhao, Xinbo and Zhang, Yingxue and Zhang, Xin and Yang, Yu and Xie, Yiqun and Li, Yanhua and Luo, Jun},
  booktitle = {Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)},
  year      = {2024},
  doi       = {10.1145/3637528.3671823}
}
```

Data: NYC Taxi & Limousine Commission, [TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
