# Related work

The methods here are standard offline-RL building blocks. Below is a short note
on each one and how this project uses it.

---

## Decision Transformer

Chen et al., *Decision Transformer: Reinforcement Learning via Sequence Modeling*,
NeurIPS 2021. [arXiv:2106.01345](https://arxiv.org/abs/2106.01345)

A Decision Transformer (DT) treats reinforcement learning as sequence prediction.
Given the recent states, actions and a "return-to-go" (how much reward is still
wanted), it predicts the next action with a causal transformer. There is no value
function and no bootstrapping. At test time you ask for a high return and roll out.

**Use here.** `DT` in this repo is a direct implementation: interleaved
(return-to-go, state, action) tokens, timestep embeddings, a causal mask, and a
target return taken from the 0.9 quantile of training returns.

## Conditioning one policy on the objective

Zhu, Dang, Grover, *Scaling Pareto-Efficient Decision Making via Offline
Multi-Objective RL*, ICLR 2023. [arXiv:2305.00567](https://arxiv.org/abs/2305.00567)

Multi-objective offline RL trains a single policy that takes a preference
(weight) vector over several rewards as input, so one model can be steered along
the trade-off curve at test time without retraining.

**Use here.** The **objective-conditioned DT (OC-DT)** adds an embedding of a
4-number weight vector over (revenue, waiting time, empty miles, fulfilled trips)
to every token. It is trained with random Dirichlet weights plus three presets
(balanced, min_wait, max_revenue) and evaluated by switching the weight vector on
the same trained model.

## Conservative Q-Learning

Kumar et al., *Conservative Q-Learning for Offline Reinforcement Learning*,
NeurIPS 2020. [arXiv:2006.04779](https://arxiv.org/abs/2006.04779)

CQL adds a penalty that pushes Q-values down on actions the dataset does not
support, which limits over-estimation when no new data can be collected.

**Use here.** Discrete CQL(H) with double-Q and a Polyak-averaged target network
is the value-based baseline.

## Offline datasets

Fu et al., *D4RL: Datasets for Deep Data-Driven Reinforcement Learning*, 2020.
[arXiv:2004.07219](https://arxiv.org/abs/2004.07219)

**Use here.** The offline datasets follow the D4RL field layout
(observations, actions, rewards, terminals, timeouts) and mix good and bad
behaviour policies, in the spirit of D4RL's "medium" and "mixed" datasets.

## Reinforcement learning for taxi fleets

Lin et al., *Efficient Collaborative Multi-Agent Deep Reinforcement Learning for
Large-Scale Fleet Management*, KDD 2018. [arXiv:1802.06444](https://arxiv.org/abs/1802.06444)

Treating each vehicle as an agent that shares one policy, and deciding
dispatch/repositioning over a zone grid, is a common setup for fleet management.

**Use here.** Every taxi runs the same policy on an ego-centric view of its own
zone and its 8 nearest zones.

## Data

NYC Taxi & Limousine Commission, *TLC Trip Record Data*.
<https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>
