"""Non-autoregressive Transformer with horizon queries (ADR 0010).

The encoder reads the history with sinusoidal positions. A learned token made from the
static features is prepended to the encoder sequence when ``use_static`` is set. The
decoder has one learned query per horizon minute. Each query attends to itself and then
cross-attends to the encoder memory, so the whole horizon comes out in one pass.

Contract matches ``seq2seq.RNNSeq2Seq``. The teacher-forcing arguments are accepted and
ignored, because nothing here is autoregressive.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn

from aistraj.models import heads

OUT_DIM = 5
EPS = 1e-12


def sinusoidal_positions(length: int, d_model: int) -> torch.Tensor:
    """Standard sine/cosine positional table of shape (length, d_model)."""
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    table = torch.zeros(length, d_model)
    table[:, 0::2] = torch.sin(position * div)
    table[:, 1::2] = torch.cos(position * div)[:, : table[:, 1::2].shape[1]]
    return table


class _HorizonDecoderLayer(nn.Module):
    """Pre-norm block: self-attention over queries, cross-attention to memory, feed-forward."""

    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_cross = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: torch.Tensor, memory: torch.Tensor):
        h = self.norm_self(queries)
        queries = queries + self.dropout(self.self_attn(h, h, h, need_weights=False)[0])
        h = self.norm_cross(queries)
        context, weights = self.cross_attn(
            h, memory, memory, need_weights=True, average_attn_weights=True
        )
        queries = queries + self.dropout(context)
        queries = queries + self.dropout(self.ff(self.norm_ff(queries)))
        return queries, weights


class TransformerForecaster(nn.Module):
    """Encoder-only history reader with a non-autoregressive horizon decoder."""

    def __init__(
        self,
        input_dim: int = 6,
        static_dim: int = 10,
        d_model: int = 64,
        nhead: int = 4,
        enc_layers: int = 3,
        dec_layers: int = 2,
        dim_ff: int = 128,
        dropout: float = 0.1,
        horizon: int = 30,
        use_static: bool = True,
        max_history: int = 60,
        query_std: float | None = None,
        head: Literal["gaussian", "mdn"] = "gaussian",
        mdn_components: int = heads.MDN_COMPONENTS,
    ) -> None:
        super().__init__()
        if head not in ("gaussian", "mdn"):
            raise ValueError(f"head must be 'gaussian' or 'mdn', got {head!r}")
        self.d_model = d_model
        self.horizon = horizon
        self.use_static = use_static
        self.max_history = max_history
        self.head_kind = head
        self.mdn_components = mdn_components
        out_dim = OUT_DIM if head == "gaussian" else heads.mdn_out_dim(mdn_components)

        # Input standardisation statistics, as in seq2seq.RNNSeq2Seq. They are buffers, so
        # they are saved with the weights. The identity default leaves inputs unchanged
        # until the training loop sets train-split statistics (see set_input_stats).
        self.register_buffer("seq_mean", torch.zeros(input_dim))
        self.register_buffer("seq_std", torch.ones(input_dim))
        self.register_buffer("static_mean", torch.zeros(static_dim))
        self.register_buffer("static_std", torch.ones(static_dim))
        self.input_proj = nn.Linear(input_dim, d_model)
        self.register_buffer("pos", sinusoidal_positions(max_history, d_model), persistent=False)
        if use_static:
            self.static_proj = nn.Linear(static_dim, d_model)
        self.input_dropout = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model,
            nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=enc_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

        self.query = nn.Embedding(horizon, d_model)
        self.query_std = query_std
        self.decoder_layers = nn.ModuleList(
            _HorizonDecoderLayer(d_model, nhead, dim_ff, dropout) for _ in range(dec_layers)
        )
        self.dec_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        # The mean rows start at exactly zero, so the untrained model predicts constant
        # velocity (mu = y_cv). Small random weights on the scale rows keep sigma varied.
        if self.query_std is not None:
            # nn.Embedding starts at N(0, 1), whose rows are about as large as the attention
            # outputs. A small scale lets the history drive the decoder from the first step.
            nn.init.normal_(self.query.weight, std=self.query_std)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            if self.head_kind == "gaussian":
                self.head.weight[:2].zero_()
            else:
                k = self.mdn_components
                self.head.weight[heads.mdn_untrained_rows(k)].zero_()
                self.head.bias[heads.mdn_mean_rows(k)].copy_(heads.mdn_mean_bias(k))

    @torch.no_grad()
    def set_input_stats(
        self,
        seq_mean: torch.Tensor,
        seq_std: torch.Tensor,
        static_mean: torch.Tensor,
        static_std: torch.Tensor,
    ) -> None:
        """Set per-channel standardisation statistics, computed on the training split only."""
        self.seq_mean.copy_(seq_mean)
        self.seq_std.copy_(seq_std)
        self.static_mean.copy_(static_mean)
        self.static_std.copy_(static_std)

    def forward(
        self,
        x_seq: torch.Tensor,
        x_static: torch.Tensor,
        target_resid: torch.Tensor | None = None,
        teacher_forcing: float = 0.0,
        return_attention: bool = False,
    ):
        batch, hist, _ = x_seq.shape
        if hist > self.max_history:
            raise ValueError(f"history {hist} exceeds max_history {self.max_history}")

        x_seq = (x_seq - self.seq_mean) / self.seq_std
        x_static = (x_static - self.static_mean) / self.static_std
        tokens = self.input_proj(x_seq) + self.pos[:hist]
        if self.use_static:
            static_token = self.static_proj(x_static).unsqueeze(1)
            tokens = torch.cat([static_token, tokens], dim=1)
        memory = self.encoder(self.input_dropout(tokens))

        queries = self.query.weight.unsqueeze(0).expand(batch, -1, -1)
        queries = self.input_dropout(queries)
        weights = None
        for layer in self.decoder_layers:
            queries, weights = layer(queries, memory)

        raw = self.head(self.dec_norm(queries))
        if not return_attention:
            return raw

        # Drop the static token column and renormalise so each row is a distribution over
        # the H history steps, as the attention map is meant to show.
        if self.use_static:
            weights = weights[..., 1:]
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(EPS)
        return raw, weights
