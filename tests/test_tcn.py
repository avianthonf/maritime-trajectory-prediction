"""Fast CPU tests for the causal TCN forecaster: shapes, causality, budget, static path."""

from __future__ import annotations

import pytest
import torch

from aistraj.models.registry import build_model, count_parameters
from aistraj.models.tcn import DILATIONS, KERNEL, TCNForecaster

torch.set_num_threads(1)

B = 4
T = 30


def _tcn(**kwargs) -> TCNForecaster:
    torch.manual_seed(0)
    return TCNForecaster(**kwargs)


def _inputs(batch: int = B, hist: int = 30, seed: int = 1):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(batch, hist, 6, generator=gen), torch.randn(batch, 10, generator=gen)


@pytest.mark.parametrize("hist", [10, 20, 30])
def test_tcn_output_shape(hist: int) -> None:
    model = _tcn(dropout=0.0)
    x_seq, x_static = _inputs(hist=hist)
    out = model(x_seq, x_static)
    assert out.shape == (B, T, 5)
    assert out.dtype == torch.float32


def test_tcn_receptive_field_covers_history() -> None:
    # Each block has two causal convolutions with the same dilation, each adding
    # (kernel - 1) * dilation steps to the receptive field.
    receptive = 1 + sum(2 * (KERNEL - 1) * d for d in DILATIONS)
    assert receptive >= 30


def test_tcn_is_causal_per_position() -> None:
    # Changing history step t must leave the features at positions before t untouched.
    model = _tcn(dropout=0.0)
    model.eval()
    x_seq, _ = _inputs()
    t = 17
    changed = x_seq.clone()
    changed[:, t] += 5.0
    base = model.encode((x_seq - model.seq_mean) / model.seq_std)
    moved = model.encode((changed - model.seq_mean) / model.seq_std)
    assert torch.equal(base[:, :, :t], moved[:, :, :t])
    assert not torch.allclose(base[:, :, t:], moved[:, :, t:])


def test_tcn_output_depends_on_earliest_history_step() -> None:
    # The forecast reads the last position, whose receptive field reaches back over the
    # whole 30-step history, so the oldest step must reach the output.
    model = _tcn(dropout=0.0)
    model.eval()
    x_seq, x_static = _inputs()
    changed = x_seq.clone()
    changed[:, 0] += 5.0
    assert not torch.allclose(model(x_seq, x_static), model(changed, x_static))


def test_tcn_static_ablation_ignores_static() -> None:
    model = _tcn(use_static=False)
    model.eval()
    x_seq, x_static = _inputs()
    assert torch.equal(model(x_seq, x_static), model(x_seq, torch.randn_like(x_static) * 10))


def test_tcn_static_path_changes_output() -> None:
    model = _tcn()
    model.eval()
    x_seq, x_static = _inputs()
    assert not torch.allclose(model(x_seq, x_static), model(x_seq, x_static + 1.0))


def test_tcn_ignores_teacher_forcing_args() -> None:
    model = _tcn(dropout=0.0)
    model.eval()
    x_seq, x_static = _inputs()
    target = torch.randn(B, T, 2)
    assert torch.equal(
        model(x_seq, x_static), model(x_seq, x_static, target_resid=target, teacher_forcing=1.0)
    )


def test_tcn_is_deterministic_with_seed() -> None:
    x_seq, x_static = _inputs()
    assert torch.equal(_tcn()(x_seq, x_static), _tcn()(x_seq, x_static))


def test_tcn_untrained_output_near_zero_mean() -> None:
    model = _tcn()
    model.eval()
    x_seq, x_static = _inputs()
    out = model(x_seq, x_static)
    assert torch.equal(out[..., 0:2], torch.zeros_like(out[..., 0:2]))


def test_tcn_parameter_budget_is_about_a_third_of_a_million() -> None:
    n = count_parameters(build_model("tcn", channels=96))
    assert 200_000 <= n <= 500_000


def test_tcn_set_input_stats_matches_pre_standardised_inputs() -> None:
    model = _tcn(dropout=0.0)
    model.set_input_stats(
        torch.full((6,), 3.0),
        torch.full((6,), 2.0),
        torch.full((10,), -1.0),
        torch.full((10,), 4.0),
    )
    model.eval()
    x_seq, x_static = torch.randn(4, 30, 6) * 2 + 3, torch.randn(4, 10) * 4 - 1
    twin = _tcn(dropout=0.0)
    twin.load_state_dict(model.state_dict())
    twin.set_input_stats(torch.zeros(6), torch.ones(6), torch.zeros(10), torch.ones(10))
    twin.eval()
    z_seq, z_static = (x_seq - 3.0) / 2.0, (x_static + 1.0) / 4.0
    assert torch.allclose(model(x_seq, x_static), twin(z_seq, z_static), atol=1e-5)
