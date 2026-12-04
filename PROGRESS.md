# PROGRESS

Auto-generated from `progress.json` by `urbandecision/utils/progress.py`.
If anything was interrupted, run `bash scripts/resume_all.sh`.

Last update: 2026-12-03 21:58:21

| Phase | Status | Notes |
|---|---|---|
| phase0_setup: Setup: venv, resource check, repo skeleton | **done** | venv .venv, torch 2.6.0+cu124; GPU shared with D:/Paper job -> 25% VRAM cap, idle priority |
| phase1_literature: Literature check -> docs/related_work.md | **done** | docs/related_work.md (both papers read; TG-DT from PDF, MODA from arXiv HTML) |
| phase2_data: Download + clean NYC TLC data -> data/processed/ | **done** | Mar+Apr+Jul 2024 yellow trips, ~95% kept after cleaning |
| phase3_simulator: Gymnasium dispatch simulator + tests | **done** | urbandecision/envs, 12 pytest tests pass, configs/smoke.yaml end-to-end in 40 s |
| phase4_offline_data: Behavior-policy trajectories (D4RL format) | **done** | data/offline/*.npz |
| phase5_train: Train BC / CQL / DT / OC-DT (3 seeds each) | **done** | all runs finished (this session 124 min) |
| phase6_eval: Evaluate all methods on all splits, figures, tables | **running** | evaluated ocdt seed 0 |
| phase7_push: Repo polish + push to GitHub | **pending** |  |
| phase8_profile: Profile README section + animated SVG | **pending** |  |

## Training runs

| Run | Status | Step | Last checkpoint |
|---|---|---|---|
| default/bc/seed0 | done | 20000 | `checkpoints\bc\seed0\final.pt` |
| default/bc/seed1 | done | 20000 | `checkpoints\bc\seed1\final.pt` |
| default/bc/seed2 | done | 20000 | `checkpoints\bc\seed2\final.pt` |
| default/cql/seed0 | done | 50000 | `checkpoints\cql\seed0\final.pt` |
| default/cql/seed1 | done | 50000 | `checkpoints\cql\seed1\final.pt` |
| default/cql/seed2 | done | 50000 | `checkpoints\cql\seed2\final.pt` |
| default/dt/seed0 | done | 30000 | `checkpoints\dt\seed0\final.pt` |
| default/dt/seed1 | done | 30000 | `checkpoints\dt\seed1\final.pt` |
| default/dt/seed2 | done | 30000 | `checkpoints\dt\seed2\final.pt` |
| default/ocdt/seed0 | done | 30000 | `checkpoints\ocdt\seed0\final.pt` |
| default/ocdt/seed1 | done | 30000 | `checkpoints\ocdt\seed1\final.pt` |
| default/ocdt/seed2 | done | 30000 | `checkpoints\ocdt\seed2\final.pt` |
| resumetest/dt/seed0 | done | 4000 | `checkpoints_resumetest\dt\seed0\final.pt` |
| smoke/bc/seed0 | done | 60 | `checkpoints_smoke\bc\seed0\final.pt` |
| smoke/cql/seed0 | done | 60 | `checkpoints_smoke\cql\seed0\final.pt` |
| smoke/dt/seed0 | done | 60 | `checkpoints_smoke\dt\seed0\final.pt` |
| smoke/ocdt/seed0 | done | 60 | `checkpoints_smoke\ocdt\seed0\final.pt` |
