"""Fast CPU tests for the TrAISformer tokeniser, causal model, sampler and registry entry."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from aistraj.geo import to_heading_frame
from aistraj.models.registry import build_model, count_parameters
from aistraj.models.traisformer import (
    ATTR_RANGES,
    COV_EPS_M2,
    DT_S,
    KN_TO_MS,
    N_BINS,
    TrAISformer,
    _wrap_deg,
    bin_centres,
    covariance_floor,
    future_kinematics,
    to_bins,
    tokens_from_window,
)

torch.set_num_threads(1)

H = 30
Z = 30
ANCHOR = H - 1  # index of the anchor step inside a 60-step track


def _small(**kwargs) -> TrAISformer:
    torch.manual_seed(0)
    cfg = {"n_layer": 1, "emb_dims": (8, 8, 8, 8), "n_head": 2, "dropout": 0.0}
    cfg.update(kwargs)
    return TrAISformer(**cfg)


def _tracks(n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic windows shaped like aistraj.data.windows: X_seq (n, 30, 6) and Y (n, 30, 2).

    Each track has a random speed and a constant turn rate. Positions are integrated in the
    frame of the anchor (course 0), so the heading frame is (north, -east). The anchor is
    the last history step, as in the real windows.
    """
    rng = np.random.default_rng(seed)
    speed = rng.uniform(4.0, 25.0, n)  # knots
    rate = rng.uniform(-3.0, 3.0, n)  # degrees per minute
    steps = np.arange(2 * H) - ANCHOR
    bearing = np.radians(rate[:, None] * steps[None, :])  # course, relative to anchor course
    dist = speed[:, None] * KN_TO_MS * DT_S
    east = np.cumsum(dist * np.sin(bearing), axis=1)
    north = np.cumsum(dist * np.cos(bearing), axis=1)
    east = east - east[:, ANCHOR : ANCHOR + 1]
    north = north - north[:, ANCHOR : ANCHOR + 1]
    hx, hy = north, -east
    rel = bearing[:, :H]
    minutes = np.broadcast_to(np.arange(H - 1, -1, -1) / 30.0, (n, H))
    x_seq = np.stack(
        [
            hx[:, :H] / 1000.0,
            hy[:, :H] / 1000.0,
            np.broadcast_to(speed[:, None] / 10.0, (n, H)),
            np.sin(rel),
            np.cos(rel),
            minutes,
        ],
        axis=-1,
    ).astype(np.float32)
    y = np.stack([hx[:, H:], hy[:, H:]], axis=-1).astype(np.float32)
    return torch.from_numpy(x_seq), torch.from_numpy(y)


# Bins


@pytest.mark.parametrize(
    ("k", "n_bins_k", "half_width"),
    # Half of each bin width: x and y are 100 m bins, speed 1 kn, course 5 degrees.
    [(0, 600, 50.0), (1, 300, 50.0), (2, 30, 0.5), (3, 72, 2.5)],
)
def test_bin_round_trip_within_half_a_bin(k: int, n_bins_k: int, half_width: float) -> None:
    lo, hi = ATTR_RANGES[k]
    values = torch.linspace(lo + 1e-3, hi - 1e-3, 2001)
    wrap = k == 3
    idx = to_bins(values, lo, hi, n_bins_k, wrap=wrap)
    back = bin_centres(idx, lo, hi, n_bins_k)
    # For angles, compare on the circle: the difference is taken modulo 360.
    err = _wrap_deg(back - values).abs() if wrap else (back - values).abs()
    assert err.max().item() <= half_width + 1e-2
    assert idx.min().item() >= 0 and idx.max().item() < n_bins_k


def test_out_of_range_values_clip_to_edge_bins() -> None:
    idx = to_bins(torch.tensor([-1e6, 1e6]), -30000.0, 30000.0, 600)
    assert idx.tolist() == [0, 599]
    idx = to_bins(torch.tensor([-50.0, 99.0]), 0.0, 30.0, 30)
    assert idx.tolist() == [0, 29]


def test_angle_wraps_across_the_seam() -> None:
    idx = to_bins(torch.tensor([179.9, -179.9, 180.0, -180.0]), -180.0, 180.0, 72, wrap=True)
    assert idx.tolist() == [71, 0, 0, 0]
    centres = bin_centres(torch.tensor([71, 0]), -180.0, 180.0, 72)
    gap = _wrap_deg(centres[1].double() - centres[0].double()).item()
    assert gap == pytest.approx(5.0, abs=1e-4)  # adjacent bins on the circle


def test_history_course_is_read_from_sin_and_cos() -> None:
    rel = math.radians(30.0)
    x = torch.zeros(1, H, 6)
    x[..., 3] = math.sin(rel)
    x[..., 4] = math.cos(rel)
    tokens = tokens_from_window(x)
    assert tokens.shape == (1, H, 4)
    assert int(tokens[0, 0, 3]) == 42  # (30 + 180) / 360 * 72


def test_tokens_shapes_with_and_without_future() -> None:
    x, y = _tracks(3)
    assert tokens_from_window(x).shape == (3, H, 4)
    assert tokens_from_window(x, y).shape == (3, H + Z, 4)


# Kinematics of the future steps


def test_constant_velocity_track_has_zero_course_and_true_speed() -> None:
    speed_kn = 12.0
    step = speed_kn * KN_TO_MS * DT_S
    y = torch.zeros(1, Z, 2)
    y[0, :, 0] = step * torch.arange(1, Z + 1, dtype=torch.float32)
    v, c = future_kinematics(y)
    assert torch.allclose(v, torch.full_like(v, speed_kn), atol=1e-4)
    assert torch.allclose(c, torch.zeros_like(c), atol=1e-4)


@pytest.mark.parametrize("turn_deg", [30.0, -30.0])
def test_turn_course_sign_matches_history_convention(turn_deg: float) -> None:
    # Track with anchor course 100 and every segment on bearing 100 + turn_deg. A clockwise
    # (starboard) turn must give +turn_deg, as the history's cog - cog0 does.
    cog0 = 100.0
    speed_kn = 10.0
    step = speed_kn * KN_TO_MS * DT_S
    bearing = math.radians(cog0 + turn_deg)
    east = step * math.sin(bearing) * np.arange(1, Z + 1)
    north = step * math.cos(bearing) * np.arange(1, Z + 1)
    x, y_left = to_heading_frame(east, north, cog0)
    y = torch.tensor(np.stack([x, y_left], axis=-1), dtype=torch.float32)[None]
    v, c = future_kinematics(y)
    assert torch.allclose(c, torch.full_like(c, turn_deg), atol=1e-2)
    assert torch.allclose(v, torch.full_like(v, speed_kn), atol=1e-3)


def test_starboard_turn_has_negative_y_in_heading_frame() -> None:
    # The heading frame's y points to port, so a starboard track curves to negative y.
    x, y_left = to_heading_frame(np.array([1000.0]), np.array([1000.0]), 0.0)
    assert x[0] == pytest.approx(1000.0)
    assert y_left[0] == pytest.approx(-1000.0)


# Model


def test_forward_returns_four_history_logits() -> None:
    model = _small()
    x, _ = _tracks(4)
    out = model(x, torch.zeros(4, 10))
    assert isinstance(out, tuple) and len(out) == 4
    for lg, n in zip(out, N_BINS, strict=True):
        assert lg.shape == (4, H, n)


def test_forward_rejects_wrong_history_length() -> None:
    model = _small()
    x, _ = _tracks(2)
    with pytest.raises(ValueError, match="expected history"):
        model(x[:, :20])


def test_loss_is_scalar_and_equals_sum_of_log_bins_for_uniform_logits() -> None:
    model = _small()
    for head in model.heads:
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
    x, y = _tracks(3)
    loss = model.loss(x, y)
    assert loss.dim() == 0
    expected = sum(math.log(n) for n in N_BINS)
    assert loss.item() == pytest.approx(expected, rel=1e-5)


def test_loss_backpropagates() -> None:
    model = _small()
    x, y = _tracks(3)
    loss = model.loss(x, y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_causality_future_token_does_not_change_earlier_logits() -> None:
    model = _small()
    model.eval()
    x, _ = _tracks(2)
    tokens = tokens_from_window(x)
    j = 15
    changed = tokens.clone()
    for k, n in enumerate(N_BINS):
        changed[:, j, k] = (changed[:, j, k] + 7) % n
    base = model.logits(tokens)
    moved = model.logits(changed)
    for lb, lm in zip(base, moved, strict=True):
        assert torch.allclose(lb[:, :j], lm[:, :j], atol=1e-6)
        assert not torch.allclose(lb[:, j:], lm[:, j:], atol=1e-6)


def test_overfits_a_handful_of_windows() -> None:
    model = _small()
    x, y = _tracks(8, seed=1)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    with torch.no_grad():
        start = model.loss(x, y).item()
    for _ in range(150):
        opt.zero_grad()
        loss = model.loss(x, y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        end = model.loss(x, y).item()
    assert end < 0.5 * start, f"loss {start:.3f} -> {end:.3f}"


# Sampling and forecasting


def test_sample_shape_and_range() -> None:
    model = _small()
    x, _ = _tracks(3)
    samples = model.sample(x, n_samples=4)
    assert samples.shape == (4, 3, Z, 2)
    assert samples.dtype == torch.float32
    assert (samples[..., 0].abs() <= 30000.0).all()
    assert (samples[..., 1].abs() <= 15000.0).all()


def test_sample_with_top_k_runs() -> None:
    model = _small()
    x, _ = _tracks(2)
    assert model.sample(x, n_samples=2, top_k=5).shape == (2, 2, Z, 2)


def test_temperature_zero_is_deterministic() -> None:
    model = _small()
    x, _ = _tracks(2)
    a = model.sample(x, n_samples=2, temperature=0.0, jitter=False)
    b = model.sample(x, n_samples=2, temperature=0.0, jitter=False)
    assert torch.equal(a, b)
    # With argmax decoding every sample of a window is identical.
    assert torch.equal(a[0], a[1])


def test_pick_draws_on_the_generator_device(monkeypatch: pytest.MonkeyPatch) -> None:
    # No GPU here, so spy on multinomial: it must receive the probabilities on the generator's
    # device (the one that raises on a CPU/CUDA mismatch), and the bin must come back on the
    # logits' device.
    seen: list[torch.device] = []
    real = torch.multinomial

    def spy(probs, num_samples, replacement=False, *, generator=None):
        seen.append(probs.device)
        return real(probs, num_samples, replacement, generator=generator)

    monkeypatch.setattr(torch, "multinomial", spy)
    logits = torch.zeros(4, 5)
    gen = torch.Generator(device="cpu").manual_seed(0)
    idx = TrAISformer._pick(logits, 1.0, None, gen)
    assert seen == [torch.device("cpu")]
    assert idx.shape == (4,) and idx.device == logits.device
    # Without a generator the draw stays on the logits' device.
    seen.clear()
    TrAISformer._pick(logits, 1.0, None, None)
    assert seen == [logits.device]


def test_generator_seed_gives_repeatable_samples() -> None:
    model = _small()
    x, _ = _tracks(2)
    a = model.sample(x, n_samples=3, generator=torch.Generator().manual_seed(5))
    b = model.sample(x, n_samples=3, generator=torch.Generator().manual_seed(5))
    c = model.sample(x, n_samples=3, generator=torch.Generator().manual_seed(6))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_forecast_shapes_symmetric_positive_definite_and_inside_box() -> None:
    model = _small()
    x, _ = _tracks(3)
    mu, cov, samples = model.forecast(x, n_samples=8)
    assert mu.shape == (3, Z, 2)
    assert cov.shape == (3, Z, 2, 2)
    assert samples.shape == (8, 3, Z, 2)
    assert mu.dtype == cov.dtype == torch.float32
    assert torch.allclose(cov, cov.transpose(-1, -2), atol=1e-3)
    torch.linalg.cholesky(cov.double())  # raises if any covariance is not positive definite
    assert (mu[..., 0].abs() <= 30000.0).all() and (mu[..., 1].abs() <= 15000.0).all()


def test_forecast_median_and_floor() -> None:
    # Jitter off: the samples carry no quantisation variance, so the bin floor is the covariance.
    model = _small()
    x, _ = _tracks(2)
    mu, cov, _ = model.forecast(x, n_samples=1, point="median", jitter=False)
    floor_x = (ATTR_RANGES[0][1] - ATTR_RANGES[0][0]) / N_BINS[0]
    floor_y = (ATTR_RANGES[1][1] - ATTR_RANGES[1][0]) / N_BINS[1]
    assert torch.allclose(cov[..., 0, 0], torch.full_like(cov[..., 0, 0], floor_x**2 / 12.0))
    assert torch.allclose(cov[..., 1, 1], torch.full_like(cov[..., 1, 1], floor_y**2 / 12.0))
    with pytest.raises(ValueError, match="point must be"):
        model.forecast(x, n_samples=2, point="max")


def test_collapsed_jittered_samples_have_bin_variance_not_double() -> None:
    # temperature=0 collapses every sample onto the same bin centre, so the only spread is the
    # uniform jitter within the bin. Its variance is w^2/12 (833 m^2 for 100 m bins). The floor
    # must not add that again: the diagonal should be near 833, not near 1667.
    model = _small()
    x, _ = _tracks(2)
    gen = torch.Generator().manual_seed(1)
    _, cov, _ = model.forecast(x, n_samples=64, temperature=0.0, jitter=True, generator=gen)
    width_x = (ATTR_RANGES[0][1] - ATTR_RANGES[0][0]) / N_BINS[0]
    width_y = (ATTR_RANGES[1][1] - ATTR_RANGES[1][0]) / N_BINS[1]
    target = torch.tensor([width_x**2 / 12.0, width_y**2 / 12.0])
    diag = torch.diagonal(cov, dim1=-2, dim2=-1)  # (B, T, 2)
    # Averaged over windows and steps the estimate is tight: within 25% of w^2/12, not ~2x.
    mean_ratio = diag.mean(dim=(0, 1)) / target
    assert ((mean_ratio > 0.75) & (mean_ratio < 1.25)).all(), mean_ratio
    # A single cell has about 18% sampling noise at 64 samples, so only a loose bound per cell.
    cell_ratio = diag / target
    assert ((cell_ratio > 0.5) & (cell_ratio < 1.5)).all()


def test_covariance_floor_depends_on_jitter() -> None:
    widths = (100.0, 50.0)
    assert covariance_floor(widths, jitter=True) == [COV_EPS_M2, COV_EPS_M2]
    no_jitter = covariance_floor(widths, jitter=False)
    assert no_jitter[0] == pytest.approx(100.0**2 / 12.0 + COV_EPS_M2)
    assert no_jitter[1] == pytest.approx(50.0**2 / 12.0 + COV_EPS_M2)


# Registry


def test_registry_builds_traisformer() -> None:
    model = build_model("traisformer", n_layer=1, emb_dims=(8, 8, 8, 8), n_head=2, dropout=0.0)
    assert isinstance(model, TrAISformer)
    assert model.head_kind == "traisformer"
    assert count_parameters(model) > 0
    x, _ = _tracks(2)
    assert model(x, torch.zeros(2, 10))[0].shape == (2, H, N_BINS[0])
