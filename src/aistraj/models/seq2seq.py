"""GRU or LSTM encoder-decoder with an autoregressive decoder (ADR 0010).

Contract (shared with the training code):

- ``forward(x_seq, x_static, target_resid=None, teacher_forcing=0.0)`` takes
  ``x_seq`` (B, H, 6) and ``x_static`` (B, 10) and returns ``raw`` (B, T, 5).
  ``raw[..., 0:2]`` is the residual offset over constant velocity in units of 100 m,
  ``raw[..., 2:4]`` the log-scale pre-activations and ``raw[..., 4]`` the correlation
  pre-activation.
- ``target_resid`` (B, T, 2) is the true residual. The decoder feeds it back in place of
  its own previous mean with probability ``teacher_forcing`` per sample and step.
- ``use_static=False`` removes the static path entirely, for the static-features ablation.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

OUT_DIM = 5
RESID_DIM = 2
STEP_EMB_DIM = 16
STATIC_HIDDEN = 64


class RNNSeq2Seq(nn.Module):
    """Encoder-decoder over a GRU or LSTM cell with one decoder step per horizon minute."""

    def __init__(
        self,
        cell: Literal["gru", "lstm"] = "gru",
        input_dim: int = 6,
        static_dim: int = 10,
        hidden: int = 128,
        layers: int = 2,
        dropout: float = 0.1,
        horizon: int = 30,
        use_static: bool = True,
    ) -> None:
        super().__init__()
        if cell not in ("gru", "lstm"):
            raise ValueError(f"cell must be 'gru' or 'lstm', got {cell!r}")
        self.cell = cell
        self.hidden = hidden
        self.layers = layers
        self.horizon = horizon
        self.use_static = use_static

        rnn_cls = nn.GRU if cell == "gru" else nn.LSTM
        inter_layer_dropout = dropout if layers > 1 else 0.0

        # Input standardisation statistics. They are buffers, so they are saved with the
        # weights. The identity default leaves the inputs unchanged until the training loop
        # sets train-split statistics (see set_input_stats).
        self.register_buffer("seq_mean", torch.zeros(input_dim))
        self.register_buffer("seq_std", torch.ones(input_dim))
        self.register_buffer("static_mean", torch.zeros(static_dim))
        self.register_buffer("static_std", torch.ones(static_dim))
        self.in_proj = nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden))
        self.encoder = rnn_cls(
            hidden,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=inter_layer_dropout,
        )
        self.step_emb = nn.Embedding(horizon, STEP_EMB_DIM)
        self.decoder = rnn_cls(
            RESID_DIM + STEP_EMB_DIM,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=inter_layer_dropout,
        )
        if use_static:
            # Bottleneck keeps the default-size model under the 500k parameter budget.
            self.static_mlp = nn.Sequential(
                nn.Linear(static_dim, STATIC_HIDDEN),
                nn.ReLU(),
                nn.Linear(STATIC_HIDDEN, layers * hidden),
            )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, OUT_DIM),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        for rnn in (self.encoder, self.decoder):
            for name, param in rnn.named_parameters():
                if name.startswith("weight_ih"):
                    nn.init.xavier_uniform_(param)
                elif name.startswith("weight_hh"):
                    nn.init.orthogonal_(param)
                elif name.startswith("bias"):
                    nn.init.zeros_(param)
            if isinstance(rnn, nn.LSTM):
                # Gate order in PyTorch is (input, forget, cell, output).
                for layer in range(rnn.num_layers):
                    bias = getattr(rnn, f"bias_ih_l{layer}")
                    bias.data[rnn.hidden_size : 2 * rnn.hidden_size] = 1.0
        # The mean rows start at exactly zero, so the untrained model predicts constant
        # velocity (mu = y_cv). Small random weights on the scale rows keep sigma varied.
        nn.init.normal_(self.head[-1].weight, std=1e-3)
        nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():
            self.head[-1].weight[:RESID_DIM].zero_()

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

    def _initial_state(self, x_seq: torch.Tensor, x_static: torch.Tensor):
        _, state = self.encoder(self.in_proj(x_seq))
        if not self.use_static:
            return state
        batch = x_seq.shape[0]
        offset = self.static_mlp(x_static).view(batch, self.layers, self.hidden)
        offset = offset.transpose(0, 1).contiguous()  # (layers, B, hidden)
        if self.cell == "lstm":
            h_n, c_n = state
            return (h_n + offset, c_n)
        return state + offset

    def forward(
        self,
        x_seq: torch.Tensor,
        x_static: torch.Tensor,
        target_resid: torch.Tensor | None = None,
        teacher_forcing: float = 0.0,
    ) -> torch.Tensor:
        batch = x_seq.shape[0]
        x_seq = (x_seq - self.seq_mean) / self.seq_std
        x_static = (x_static - self.static_mean) / self.static_std
        state = self._initial_state(x_seq, x_static)
        step_emb = self.step_emb.weight  # (horizon, STEP_EMB_DIM)
        use_teacher = target_resid is not None and teacher_forcing > 0.0

        prev = x_seq.new_zeros(batch, RESID_DIM)
        outputs = []
        for k in range(self.horizon):
            inp = torch.cat([prev, step_emb[k].expand(batch, -1)], dim=-1).unsqueeze(1)
            dec_out, state = self.decoder(inp, state)
            raw_k = self.head(dec_out.squeeze(1))
            outputs.append(raw_k)
            mean_k = raw_k[:, :RESID_DIM]
            if use_teacher:
                # Bernoulli per sample: True keeps the true residual for the next step.
                use_true = torch.rand(batch, 1, device=x_seq.device) < teacher_forcing
                prev = torch.where(use_true, target_resid[:, k].to(mean_k.dtype), mean_k)
            else:
                prev = mean_k
        return torch.stack(outputs, dim=1)
