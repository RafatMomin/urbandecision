import numpy as np
import pytest

from urbandecision.envs.dispatch_env import OBJECTIVES, DispatchEnv, EnvConfig, scalarize
from urbandecision.policies.heuristics import BEHAVIOR_POLICIES, make_behavior
from urbandecision.rollout import run_episode
from urbandecision.splits import id_test_dates, train_dates, weekend_dates


@pytest.fixture(scope="module")
def env():
    return DispatchEnv(EnvConfig(episode_min=20.0, dates=tuple(train_dates())))


def test_splits_disjoint():
    assert not set(train_dates()) & set(id_test_dates())
    assert not set(train_dates()) & set(weekend_dates())


def test_reset_shapes(env):
    obs, info = env.reset(seed=0)
    assert obs.shape == (len(info["vehicle_ids"]), env.obs_dim)
    assert obs.dtype == np.float32 and np.isfinite(obs).all()
    assert len(info["vehicle_ids"]) == env.cfg.n_vehicles  # everyone idle at t=0
    assert env.observation_space.shape == (env.obs_dim,)
    assert env.action_space.n == env.n_actions


def test_candidates_self_first(env):
    assert (env.city.cand[:, 0] == np.arange(env.city.n_zones)).all()
    assert (env.city.tt > 0).all()


def test_determinism(env):
    pol = make_behavior("greedy")
    m1, _ = run_episode(env, pol, seed=3)
    m2, _ = run_episode(env, pol, seed=3)
    assert m1 == m2


def test_episode_length_and_truncation(env):
    obs, info = env.reset(seed=1)
    steps = 0
    while True:
        obs, r, term, trunc, info = env.step(np.zeros(len(info["vehicle_ids"]), dtype=int))
        steps += 1
        assert not term
        if trunc:
            break
    assert steps == env.n_steps
    assert "metrics" in info


def test_reward_vector_and_scalarization(env):
    obs, info = env.reset(seed=2)
    acts = make_behavior("greedy").act(obs, env)
    _, r, _, _, info = env.step(acts)
    assert r.shape == (len(acts), 4)
    assert (r[:, 0] >= 0).all() and (r[:, 1] >= 0).all() and (r[:, 2] >= 0).all()
    assert set(np.unique(r[:, 3])) <= {0.0, 1.0}
    served = r[:, 3] == 1
    assert (r[~served, 0] == 0).all()  # revenue only when a request is dispatched
    np.testing.assert_allclose(info["scalar_reward"], scalarize(r, OBJECTIVES["balanced"]), rtol=1e-5)


def test_metrics_bounds(env):
    for name in BEHAVIOR_POLICIES:
        m, _ = run_episode(env, make_behavior(name), seed=4)
        assert 0.0 <= m["fulfillment_rate"] <= 1.0
        assert m["served"] <= m["requests"]
        assert m["wait_all_min"] >= 0 and m["empty_miles"] >= 0


def test_request_served_at_most_once(env):
    run_episode(env, make_behavior("greedy"), seed=5)
    st = np.array(env.req_state)
    wait = np.array(env.req_wait, dtype=float)
    assert set(np.unique(st)) <= {0, 1, 2}
    assert np.isfinite(wait[st == 1]).all() and (wait[st == 1] >= 0).all()  # served -> has a pickup wait
    assert np.isnan(wait[st == 0]).all()  # still waiting -> no wait recorded yet
    assert env.metrics()["served"] == int((st == 1).sum())


def test_invalid_action_rejected(env):
    obs, info = env.reset(seed=6)
    with pytest.raises(ValueError):
        env.step(np.full(len(info["vehicle_ids"]), env.n_actions))


def test_record_trajectories(env):
    m, trajs = run_episode(env, make_behavior("random"), seed=7, record=True)
    assert trajs and all(len(t["actions"]) == len(t["rewards"]) == len(t["observations"]) for t in trajs)
    assert all(np.all(np.diff(t["timesteps"]) > 0) for t in trajs)


@pytest.mark.parametrize("region", ["Brooklyn", "Queens"])
def test_other_regions_same_interface(env, region):
    e2 = DispatchEnv(EnvConfig(region=region, episode_min=10.0, dates=tuple(id_test_dates())))
    assert e2.obs_dim == env.obs_dim and e2.n_actions == env.n_actions  # zero-shot transfer is possible
    m, _ = run_episode(e2, make_behavior("demand_chasing"), seed=0)
    assert m["requests"] >= 0
