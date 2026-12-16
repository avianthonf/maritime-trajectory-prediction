"""Fast CPU tests for the deep forecasters (shapes, static ablation, teacher forcing, fit)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from aistraj.models import heads
from aistraj.models.registry import (
    MODEL_NAMES,
    RESIDUAL_MODEL_NAMES,
    build_model,
    count_parameters,
)
from aistraj.models.seq2seq import RNNSeq2Seq
from aistraj.models.transformer import TransformerForecaster

# The tensors here are tiny, so one thread is fastest and avoids contention with other jobs
# on the shared 4-core machine (4 threads measured 100x slower under load).
torch.set_num_threads(1)

B = 4
T = 30
# Overfit check: 16 random samples at lr 3e-3 for 100 steps. Measured final/initial loss
# ratios: GRU 0.12, LSTM 0.00, Transformer 0.00. With 64 samples the GRU ratio was 0.46
# and the Transformer 0.36, too close to the 0.5 limit for a stable test.
OVERFIT_N = 16
OVERFIT_LR = 3e-3
H_LIST = [10, 20, 30]


def _rnn(cell: str, **kwargs) -> RNNSeq2Seq:
    torch.manual_seed(0)
    return RNNSeq2Seq(cell=cell, **kwargs)


def _inputs(batch: int = B, hist: int = 30, seed: int = 1):
    gen = torch.Generator().manual_seed(seed)
    x_seq = torch.randn(batch, hist, 6, generator=gen)
    x_static = torch.randn(batch, 10, generator=gen)
    return x_seq, x_static


def _fit(model: nn.Module, x_seq, x_static, target, steps: int, lr: float) -> list[float]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        raw = model(x_seq, x_static)
        loss = ((raw[..., :2] - target) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    return losses


@pytest.mark.parametrize("cell", ["gru", "lstm"])
@pytest.mark.parametrize("hist", H_LIST)
def test_rnn_output_shape(cell: str, hist: int) -> None:
    model = _rnn(cell, dropout=0.0)
    x_seq, x_static = _inputs(hist=hist)
    out = model(x_seq, x_static)
    assert out.shape == (B, T, 5)
    assert out.dtype == torch.float32


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_rnn_static_ablation_ignores_static(cell: str) -> None:
    model = _rnn(cell, use_static=False)
    model.eval()  # dropout off, so only the static input could change the output
    x_seq, x_static = _inputs()
    out_a = model(x_seq, x_static)
    out_b = model(x_seq, torch.randn_like(x_static) * 10)
    assert torch.equal(out_a, out_b)


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_rnn_static_path_changes_output(cell: str) -> None:
    model = _rnn(cell)
    x_seq, x_static = _inputs()
    target = torch.randn(B, T, 2) * 0.5
    _fit(model, x_seq, x_static, target, steps=1, lr=1e-2)  # give the weights non-trivial values
    out_a = model(x_seq, x_static)
    out_b = model(x_seq, x_static + 1.0)
    assert not torch.allclose(out_a, out_b)


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_rnn_teacher_forcing_uses_target(cell: str) -> None:
    model = _rnn(cell, dropout=0.0)
    model.eval()
    x_seq, x_static = _inputs()
    target = torch.randn(B, T, 2)
    free = model(x_seq, x_static, target_resid=target, teacher_forcing=0.0)
    forced = model(x_seq, x_static, target_resid=target, teacher_forcing=1.0)
    assert forced.shape == (B, T, 5)
    # The first step has no previous residual, so the outputs can only differ from step 2 on.
    assert torch.allclose(free[:, 0], forced[:, 0])
    assert not torch.allclose(free[:, 1:], forced[:, 1:])


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_rnn_is_deterministic_with_seed(cell: str) -> None:
    x_seq, x_static = _inputs()
    out_a = _rnn(cell)(x_seq, x_static)
    out_b = _rnn(cell)(x_seq, x_static)
    assert torch.equal(out_a, out_b)


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_rnn_untrained_output_near_zero(cell: str) -> None:
    model = _rnn(cell)
    model.eval()
    x_seq, x_static = _inputs()
    out = model(x_seq, x_static)
    assert float(out[..., 0:2].detach().abs().mean()) < 0.05


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_rnn_default_parameter_budget(cell: str) -> None:
    n = sum(p.numel() for p in _rnn(cell).parameters())
    assert n <= 500_000


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_rnn_overfits_random_target(cell: str) -> None:
    model = _rnn(cell, dropout=0.0)
    gen = torch.Generator().manual_seed(2)
    x_seq = torch.randn(OVERFIT_N, 30, 6, generator=gen)
    x_static = torch.randn(OVERFIT_N, 10, generator=gen)
    target = torch.randn(OVERFIT_N, T, 2, generator=gen) * 0.5
    losses = _fit(model, x_seq, x_static, target, steps=100, lr=OVERFIT_LR)
    assert losses[-1] < 0.5 * losses[0]


def _transformer(**kwargs) -> TransformerForecaster:
    torch.manual_seed(0)
    return TransformerForecaster(**kwargs)


@pytest.mark.parametrize("hist", H_LIST)
def test_transformer_output_shape(hist: int) -> None:
    model = _transformer(dropout=0.0)
    x_seq, x_static = _inputs(hist=hist)
    out = model(x_seq, x_static)
    assert out.shape == (B, T, 5)
    assert out.dtype == torch.float32


def test_transformer_static_ablation_ignores_static() -> None:
    model = _transformer(use_static=False)
    model.eval()
    x_seq, x_static = _inputs()
    assert torch.equal(model(x_seq, x_static), model(x_seq, torch.randn_like(x_static) * 10))


def test_transformer_static_path_changes_output() -> None:
    model = _transformer()
    x_seq, x_static = _inputs()
    target = torch.randn(B, T, 2) * 0.5
    _fit(model, x_seq, x_static, target, steps=1, lr=1e-2)
    assert not torch.allclose(model(x_seq, x_static), model(x_seq, x_static + 1.0))


def test_transformer_ignores_teacher_forcing_args() -> None:
    model = _transformer(dropout=0.0)
    model.eval()
    x_seq, x_static = _inputs()
    target = torch.randn(B, T, 2)
    base = model(x_seq, x_static)
    assert torch.equal(base, model(x_seq, x_static, target_resid=target, teacher_forcing=1.0))


@pytest.mark.parametrize("use_static", [True, False])
def test_transformer_attention_rows_sum_to_one(use_static: bool) -> None:
    model = _transformer(use_static=use_static, dropout=0.0)
    model.eval()
    x_seq, x_static = _inputs(hist=20)
    raw, attn = model(x_seq, x_static, return_attention=True)
    assert raw.shape == (B, T, 5)
    assert attn.shape == (B, T, 20)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(B, T), atol=1e-5)


def test_transformer_default_parameter_budget() -> None:
    assert sum(p.numel() for p in _transformer().parameters()) <= 500_000


def test_transformer_is_deterministic_with_seed() -> None:
    x_seq, x_static = _inputs()
    assert torch.equal(_transformer()(x_seq, x_static), _transformer()(x_seq, x_static))


def test_transformer_untrained_output_near_zero() -> None:
    model = _transformer()
    model.eval()
    x_seq, x_static = _inputs()
    assert float(model(x_seq, x_static)[..., 0:2].detach().abs().mean()) < 0.05


def test_transformer_overfits_random_target() -> None:
    model = _transformer(dropout=0.0)
    gen = torch.Generator().manual_seed(2)
    x_seq = torch.randn(OVERFIT_N, 30, 6, generator=gen)
    x_static = torch.randn(OVERFIT_N, 10, generator=gen)
    target = torch.randn(OVERFIT_N, T, 2, generator=gen) * 0.5
    losses = _fit(model, x_seq, x_static, target, steps=100, lr=OVERFIT_LR)
    assert losses[-1] < 0.5 * losses[0]


def test_registry_names() -> None:
    assert MODEL_NAMES == ("gru_seq2seq", "lstm_seq2seq", "transformer", "tcn", "traisformer")
    assert MODEL_NAMES[:4] == RESIDUAL_MODEL_NAMES


@pytest.mark.parametrize("name", RESIDUAL_MODEL_NAMES)
def test_registry_builds_each_model_with_forward_shape(name: str) -> None:
    model = build_model(name, dropout=0.0, horizon=T)
    x_seq, x_static = _inputs(hist=20)
    assert model(x_seq, x_static).shape == (B, T, 5)


@pytest.mark.parametrize("name", RESIDUAL_MODEL_NAMES)
def test_registry_default_models_within_budget(name: str) -> None:
    assert count_parameters(build_model(name)) <= 500_000


def test_registry_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        build_model("no_such_model")


def test_registry_lstm_is_lstm_cell() -> None:
    model = build_model("lstm_seq2seq")
    assert isinstance(model, RNNSeq2Seq) and model.cell == "lstm"


def test_count_parameters_counts_trainable_only() -> None:
    model = nn.Linear(3, 2)
    assert count_parameters(model) == 8
    model.weight.requires_grad_(False)
    assert count_parameters(model) == 2


@pytest.mark.parametrize("name", RESIDUAL_MODEL_NAMES)
def test_untrained_mean_equals_constant_velocity(name: str) -> None:
    # The mean is y_cv + 100 * raw[..., 0:2], so an untrained model must give exactly zero
    # there, not merely a small value. This is the residual-over-CV contract (ADR 0011).
    torch.manual_seed(0)
    model = build_model(name)
    model.eval()
    x_seq, x_static = _inputs()
    raw = model(x_seq, x_static)
    assert torch.equal(raw[..., 0:2], torch.zeros_like(raw[..., 0:2]))
    y_cv = torch.randn(B, T, 2) * 1000.0
    mu, _, _ = heads.gaussian_from_raw(raw, y_cv)
    assert torch.equal(mu, y_cv)


def test_transformer_standardisation_is_applied_identically() -> None:
    # The loop calls set_input_stats when standardize_inputs is on. Without the method that
    # option silently did nothing for the Transformer (the loop checks hasattr).
    model = _transformer(dropout=0.0)
    model.set_input_stats(
        torch.full((6,), 3.0),
        torch.full((6,), 2.0),
        torch.full((10,), -1.0),
        torch.full((10,), 4.0),
    )
    model.eval()
    x_seq, x_static = torch.randn(4, 30, 6) * 2 + 3, torch.randn(4, 10) * 4 - 1
    raw_out = model(x_seq, x_static)
    twin = _transformer(dropout=0.0)
    twin.load_state_dict(model.state_dict())
    twin.set_input_stats(torch.zeros(6), torch.ones(6), torch.zeros(10), torch.ones(10))
    twin.eval()
    z_seq, z_static = (x_seq - 3.0) / 2.0, (x_static + 1.0) / 4.0
    assert torch.allclose(raw_out, twin(z_seq, z_static), atol=1e-5)
    assert hasattr(model, "set_input_stats")
    assert "seq_mean" in model.state_dict()


def test_transformer_query_std_sets_decoder_query_scale() -> None:
    default = _transformer()
    small = _transformer(query_std=0.02)
    assert float(default.query.weight.detach().std()) > 0.5
    assert float(small.query.weight.detach().std()) < 0.05
