"""Networks: MLP (BC, CQL) and a small GPT-style Decision Transformer (DT, OC-DT)."""
from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, inp: int, out: int, hidden: int = 256, layers: int = 2, dropout: float = 0.0):
        super().__init__()
        mods, d = [], inp
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        mods.append(nn.Linear(d, out))
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


class DecisionTransformer(nn.Module):
    """Tokens per timestep: (return-to-go, state, action); predicts a_t from the state token.

    If `cond_dim` > 0 the model is *objective-conditioned*: an embedding of the
    objective weight vector w is added to every token (one model, steerable at
    test time by changing w, the same w that defines the return-to-go).
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        context: int = 20,
        max_timestep: int = 128,
        dropout: float = 0.1,
        cond_dim: int = 0,
    ):
        super().__init__()
        self.context, self.n_actions, self.cond_dim = context, n_actions, cond_dim
        self.embed_rtg = nn.Linear(1, d_model)
        self.embed_obs = nn.Linear(obs_dim, d_model)
        self.embed_act = nn.Embedding(n_actions + 1, d_model)  # last index = "no action yet"
        self.embed_t = nn.Embedding(max_timestep, d_model)
        self.embed_type = nn.Embedding(3, d_model)
        self.embed_cond = nn.Linear(cond_dim, d_model) if cond_dim else None
        self.ln_in = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, n_layers)
        self.ln_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_actions)
        mask = torch.triu(torch.full((3 * context, 3 * context), float("-inf")), diagonal=1)
        self.register_buffer("causal", mask, persistent=False)

    def forward(self, rtg, obs, act, t, pad_mask, cond=None):
        """rtg [B,K,1], obs [B,K,D], act [B,K] (long), t [B,K] (long),
        pad_mask [B,K] bool (True = real token), cond [B,cond_dim] -> logits [B,K,A]."""
        B, K = act.shape
        te = self.embed_t(t.clamp(max=self.embed_t.num_embeddings - 1))
        toks = torch.stack(
            [
                self.embed_rtg(rtg) + te + self.embed_type.weight[0],
                self.embed_obs(obs) + te + self.embed_type.weight[1],
                self.embed_act(act) + te + self.embed_type.weight[2],
            ],
            dim=2,
        ).reshape(B, 3 * K, -1)
        if self.embed_cond is not None:
            toks = toks + self.embed_cond(cond).unsqueeze(1)
        toks = self.ln_in(toks)
        key_pad = ~pad_mask.repeat_interleave(3, dim=1)
        key_pad[:, 0] = False  # keep one key visible so fully-padded query rows don't produce NaNs
        h = self.blocks(toks, mask=self.causal[: 3 * K, : 3 * K], src_key_padding_mask=key_pad)
        h = self.ln_out(h).reshape(B, K, 3, -1)
        return self.head(h[:, :, 1])  # predict a_t from the state token s_t
