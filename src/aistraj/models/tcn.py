"""Causal temporal convolutional network with a direct multi-horizon head (ADR 0028).

The history passes through a linear input projection and then a stack of residual blocks.
Each block has two causal 1-D convolutions with kernel 3 and the same dilation. The
dilations are 1, 2, 4, 8 and 16, so the receptive field is 125 steps. That covers the
30-minute history with room to spare. Causality comes from left padding only. Position
``t`` of the output depends on history steps ``0..t`` and on nothing later. Weight norm is
used instead of normalisation over time, because a LayerNorm or GroupNorm over the
sequence axis would let later steps leak into earlier positions.

The final time step is the summary of the history. A static projection is added to it, as
in the seq2seq model. A linear layer then maps it to ``horizon * OUT_DIM`` values, which
are reshaped to (B, horizon, OUT_DIM). This is the same direct, non-autoregressive
multi-horizon output as the Transformer, and it uses the same raw layout as
``aistraj.models.heads``.

Contract matches ``seq2seq.RNNSeq2Seq``. The teacher-forcing arguments are accepted and
ignored, because nothing here is autoregressive.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from aistraj.models import heads

OUT_DIM = 5
KERNEL = 3
DILATIONS = (1, 2, 4, 8, 16)


class CausalConv1d(nn.Module):
    """1-D convolution over (B, C, L) that sees only the current and earlier steps."""

    def __init__(self, channels: int, kernel: int, dilation: int) -> None:
        super().__init__()
        self.left_pad = (kernel - 1) * dilation
        self.conv = weight_norm(nn.Conv1d(channels, channels, kernel, dilation=dilation))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left_pad, 0)))


class ResidualBlock(nn.Module):
    """Two causal convolutions with a residual connection and dropout."""

    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(channels, KERNEL, dilation)
        self.conv2 = CausalConv1d(channels, KERNEL, dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dropout(F.gelu(self.conv1(x)))
        h = self.dropout(self.conv2(h))
        return x + h


class TCNForecaster(nn.Module):
    """Causal dilated TCN encoder with one direct head for all horizon steps."""

    def __init__(
        self,
        input_dim: int = 6,
        static_dim: int = 10,
        channels: int = 96,
        dropout: float = 0.1,
        horizon: int = 30,
        use_static: bool = True,
        head: Literal["gaussian", "mdn"] = "gaussian",
        mdn_components: int = heads.MDN_COMPONENTS,
    ) -> None:
        super().__init__()
        if head not in ("gaussian", "mdn"):
            raise ValueError(f"head must be 'gaussian' or 'mdn', got {head!r}")
        self.channels = channels
        self.horizon = horizon
        self.use_static = use_static
        self.head_kind = head
        self.mdn_components = mdn_components
        self.out_dim = OUT_DIM if head == "gaussian" else heads.mdn_out_dim(mdn_components)

        # Input standardisation statistics, as in seq2seq.RNNSeq2Seq. They are buffers, so
        # they are saved with the weights. The identity default leaves inputs unchanged
        # until the training loop sets train-split statistics (see set_input_stats).
        self.register_buffer("seq_mean", torch.zeros(input_dim))
        self.register_buffer("seq_std", torch.ones(input_dim))
        self.register_buffer("static_mean", torch.zeros(static_dim))
        self.register_buffer("static_std", torch.ones(static_dim))

        self.input_proj = nn.Linear(input_dim, channels)
        self.blocks = nn.ModuleList(ResidualBlock(channels, d, dropout) for d in DILATIONS)
        if use_static:
            self.static_proj = nn.Linear(static_dim, channels)
        self.head = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Dropout(dropout),
            nn.Linear(channels, horizon * self.out_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        # The mean rows start at exactly zero, so the untrained model predicts constant
        # velocity (mu = y_cv). Small random weights on the scale rows keep sigma varied.
        last = self.head[-1]
        nn.init.normal_(last.weight, std=1e-3)
        nn.init.zeros_(last.bias)
        # The flat head output is (horizon, out_dim) row-major, so the rows of every horizon
        # step are a column slice of the (horizon, out_dim, channels) view.
        weight = last.weight.view(self.horizon, self.out_dim, self.channels)
        with torch.no_grad():
            if self.head_kind == "gaussian":
                weight[:, :2].zero_()
            else:
                k = self.mdn_components
                weight[:, heads.mdn_untrained_rows(k)].zero_()
                last.bias.view(self.horizon, self.out_dim)[:, heads.mdn_mean_rows(k)].copy_(
                    heads.mdn_mean_bias(k)
                )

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

    def encode(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Per-position features of the standardised history, shape (B, channels, L)."""
        h = self.input_proj(x_seq).transpose(1, 2)
        for block in self.blocks:
            h = block(h)
        return h

    def forward(
        self,
        x_seq: torch.Tensor,
        x_static: torch.Tensor,
        target_resid: torch.Tensor | None = None,
        teacher_forcing: float = 0.0,
    ) -> torch.Tensor:
        x_seq = (x_seq - self.seq_mean) / self.seq_std
        x_static = (x_static - self.static_mean) / self.static_std
        summary = self.encode(x_seq)[:, :, -1]
        if self.use_static:
            summary = summary + self.static_proj(x_static)
        return self.head(summary).view(-1, self.horizon, self.out_dim)
