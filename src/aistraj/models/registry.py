"""Name-to-model lookup, so configs can pick an architecture by string."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from torch import nn

from aistraj.models.seq2seq import RNNSeq2Seq
from aistraj.models.tcn import TCNForecaster
from aistraj.models.traisformer import TrAISformer
from aistraj.models.transformer import TransformerForecaster

_FACTORIES: dict[str, Callable[..., nn.Module]] = {
    "gru_seq2seq": partial(RNNSeq2Seq, cell="gru"),
    "lstm_seq2seq": partial(RNNSeq2Seq, cell="lstm"),
    "transformer": TransformerForecaster,
    "tcn": TCNForecaster,
    "traisformer": TrAISformer,
}

MODEL_NAMES: tuple[str, ...] = tuple(_FACTORIES)

# Models that follow the residual-over-CV gaussian/MDN contract (ADR 0011). TrAISformer is a
# token classifier with its own loss and sampler, so it is registered but not in this set.
RESIDUAL_MODEL_NAMES: tuple[str, ...] = tuple(n for n in MODEL_NAMES if n != "traisformer")


def build_model(name: str, **kwargs) -> nn.Module:
    """Build the model registered under ``name`` with the given constructor kwargs."""
    try:
        factory = _FACTORIES[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}") from None
    return factory(**kwargs)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
