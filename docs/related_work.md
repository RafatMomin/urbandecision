# Related work

Two papers shaped this project. Below is a short, beginner-friendly summary of
each, written from the paper text, and an honest note on what we borrow
(and what we do **not** implement).

---

## 1. Decision Transformers As Zero-Shot Learners via Text-Behavior Alignment (TG-DT)

Xin Zhang, Jonathan Martinez, Yanhua Li, Yingxue Zhang. ICML 2026 (PMLR 306).
Links: [ICML poster page](https://icml.cc/virtual/2026/poster/62096) ·
[OpenReview](https://openreview.net/forum?id=jqLPUccarO) ·
[PDF (author page)](https://xinzhang525.netlify.app/publication/zhang-2026-tgdt/ICML26_TGDT.pdf) ·
code: `github.com/STAI-SDSU/TG-DT` (as stated in the paper)

**The problem.** A *Decision Transformer* (DT) treats reinforcement learning as
sequence prediction: given the recent states, actions and a "return-to-go"
(how much reward you still want to collect), predict the next action. Extending
DTs to *new* tasks usually needs a few demonstrations from the new task
(e.g. Prompt-DT) or some interaction with it. Often you have neither, but you
*can* describe the task in words.

**The idea.** TG-DT conditions the DT on a natural-language task description
instead of demonstrations:

1. Every training trajectory gets a templated text description (task name,
   intent, environment, typical episode length, expected return, and this
   trajectory's return).
2. A text encoder and a behaviour (trajectory) encoder are trained so matching
   text/trajectory pairs land close together in one embedding space, using
   - a **contrastive loss (TBC)**, CLIP-style, that separates *different tasks*, and
   - a **matching loss (TBM)**, a binary classifier with hard negatives that
     separates trajectories of *different quality within the same task*.
3. A causal "text-behaviour decoder" (the DT) generates actions conditioned on
   the text embedding. All three losses are trained jointly. Components are
   initialised from the pre-trained BLIP model.
4. **Zero-shot at test time:** write a description of the unseen task (with
   return/length fields filled from training statistics, not oracle values),
   embed it, and roll out. Optionally, retrieve training trajectories whose
   descriptions are most similar and fine-tune on them ("description-guided data
   sharing").

**Results (as reported).** On MuJoCo (Cheetah-dir, Cheetah-vel, Ant-dir) and
Meta-World (ML10, ML45), zero-shot TG-DT is on par with or better than DT
baselines that *do* get test-time interaction (Prompt-DT, Meta-DT, HyperDT,
DPDT), and better than the language-conditioned imitation baselines BC-Z and
BAKU (Table 1 of the paper, 5 seeds).

**Stated limitation.** It relies on templated descriptions; robustness to
free-form language is future work.

**What we borrow.** The core idea that *one* DT can be steered at test time by
an extra conditioning signal describing the objective, with no target-task data.
Our **objective-conditioned DT** replaces TG-DT's text embedding with a much
simpler signal: a 4-number weight vector over (revenue, waiting time, empty
miles, fulfilled trips), e.g. "minimise waiting" or "maximise revenue".
We train with random weight vectors so the model sees many objectives.
**We do not implement** the text encoders, the TBC/TBM alignment losses, BLIP
initialisation, or description-guided data sharing. Our "zero-shot" means new
*demand patterns and regions*, not new text-described tasks.

---

## 2. Urban-Focused Multi-Task Offline Reinforcement Learning with Contrastive Data Sharing (MODA)

Xinbo Zhao, Yingxue Zhang, Xin Zhang, Yu Yang, Yiqun Xie, Yanhua Li, Jun Luo.
KDD 2024. Links: [arXiv:2406.14054](https://arxiv.org/abs/2406.14054) ·
[HTML](https://arxiv.org/html/2406.14054v1) · DOI 10.1145/3637528.3671823

**The problem.** Learn and improve human urban strategies, for example how taxi
drivers choose where to look for passengers, from logged GPS data with
*offline* RL. Each driver is a separate "task". Two difficulties: each driver
has little data (scarcity/heterogeneity), and offline RL suffers when the learned
policy visits states the data never covered (distribution shift).

**The idea.**
1. **Contrastive data sharing.** Short sub-trajectories are embedded by a
   convolutional network trained with a triplet loss: positives are from the
   same driver, negatives from other drivers in the same spatio-temporal state.
   A driver's dataset is then augmented with other drivers' sub-trajectories
   that land close to it in embedding space. No reward function is needed for
   this step.
2. **Model-based offline RL on a "robust MDP".** A learned dynamics model
   predicts next state and reward. A GAN discriminator flags transitions that
   look out-of-distribution. Together they form a conservative simulator, on
   which a standard RL algorithm (SAC in the paper) is trained.

**Data and results (as reported).** GPS trajectories from 17,877 Shenzhen taxis
(2016) on a 40x50 grid with 5-minute slots; the 20 drivers with the most complete
data are the tasks. MODA reports higher returns than CQL, BCQ, BEAR, MOReL and
an ablation without the GAN (3 seeds). Evaluation is in a simulator built from
the same data.

**What we borrow.**
- The framing: taxi decision-making as **offline RL from urban mobility data**,
  evaluated in a simulator built from that data (we do the same, with NYC TLC records).
- The view that pooling heterogeneous behaviour data helps. We train every
  method on one pooled dataset from 8 behaviour policies.
- CQL as a strong offline-RL baseline (it is one of MODA's baselines).

**We do not implement** contrastive data sharing, the learned dynamics model,
or the GAN-based robust MDP. NYC TLC data has no persistent driver IDs, so
per-driver tasks are not available (see Limitations in the README).

---

## Other references used

- Chen et al., *Decision Transformer: Reinforcement Learning via Sequence Modeling*, NeurIPS 2021. [arXiv:2106.01345](https://arxiv.org/abs/2106.01345)
- Kumar et al., *Conservative Q-Learning for Offline Reinforcement Learning*, NeurIPS 2020. [arXiv:2006.04779](https://arxiv.org/abs/2006.04779)
- NYC Taxi & Limousine Commission, *TLC Trip Record Data*. <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>
