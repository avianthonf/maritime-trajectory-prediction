"""TrAISformer-style discrete autoregressive forecaster (Nguyen and Fablet, arXiv 2109.03958).

Why this model exists: the other deep models regress one Gaussian per minute. TrAISformer
instead discretises every time step into four categorical attributes (x, y, speed, course),
the "four-hot" token of the paper. A causal Transformer models the joint sequence with
cross entropy, and the forecast is a set of samples drawn one step at a time. The sample
cloud can be multimodal and skewed, which the Gaussian head cannot represent.

Tokens. Each time step is four attributes: x and y in metres in the heading frame of the
anchor (``geo.to_heading_frame``: x along the anchor course, y to port), speed in knots, and
course in degrees relative to the anchor course (compass sense, clockwise positive). History
steps come from ``X_seq`` (see ``aistraj.data.windows``). Future steps come from ``Y``, and
their speed and course are derived from the displacement over one 60 s step, so that they
mean the same thing as the history's speed and course.

Forecasting. The model is run on the sequence so far, the last position's logits are
sampled for each attribute independently, and the sampled bins are appended. Sampling is
repeated for each of the 30 future steps. Samples of x and y are placed at the bin centre
plus uniform jitter within the bin, so the sample cloud is continuous.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

DT_S = 60.0  # one step of the windows is one minute
KN_TO_MS = 1852.0 / 3600.0  # one knot in metres per second, exactly

N_BINS = (600, 300, 30, 72)
# (lo, hi) per attribute: x and y in metres, speed in knots, course in degrees (wraps).
ATTR_RANGES = ((-30000.0, 30000.0), (-15000.0, 15000.0), (0.0, 30.0), (-180.0, 180.0))


COV_EPS_M2 = 1e-6  # diagonal epsilon (m^2) that keeps a collapsed covariance positive definite


def _wrap_deg(deg: torch.Tensor) -> torch.Tensor:
    """Wrap angles in degrees into [-180, 180)."""
    return torch.remainder(deg + 180.0, 360.0) - 180.0


def covariance_floor(xy_widths, jitter: bool) -> list[float]:
    """Diagonal added to a sample covariance, in m^2 per axis (x, y).

    With jitter on, every sample already carries uniform noise within its bin, so the sample
    covariance contains the quantisation variance w^2/12 per axis. Adding it again would count
    it twice, so only the epsilon is added. With jitter off the samples sit on bin centres and
    carry no quantisation variance, so w^2/12 is added here.
    """
    if jitter:
        return [COV_EPS_M2, COV_EPS_M2]
    return [w * w / 12.0 + COV_EPS_M2 for w in xy_widths]


def to_bins(values, lo: float, hi: float, n: int, wrap: bool = False) -> torch.Tensor:
    """Index of the uniform bin of ``values`` over [lo, hi) split into ``n`` bins.

    Values outside the range are clipped to the edge bins. With ``wrap=True`` (for angles)
    values are first wrapped onto the circle, so that hi and lo are the same point and
    values just past either edge land in the opposite edge bins.
    """
    v = torch.as_tensor(values, dtype=torch.float64)
    span = hi - lo
    if wrap:
        offset = torch.remainder(v - lo, span)
        idx = torch.floor(offset / span * n).long()
        return idx.clamp(0, n - 1)
    idx = torch.floor((v.clamp(lo, hi) - lo) / span * n).long()
    return idx.clamp(0, n - 1)


def bin_centres(idx, lo: float, hi: float, n: int) -> torch.Tensor:
    """Centre value of each bin index, as float32."""
    width = (hi - lo) / n
    idx = torch.as_tensor(idx, dtype=torch.float64)
    return (lo + (idx + 0.5) * width).to(torch.float32)


def future_kinematics(y) -> tuple[torch.Tensor, torch.Tensor]:
    """Speed (knots) and course (degrees, relative to the anchor) of each future step.

    ``y`` is (B, T, 2) future positions in metres in the heading frame. Step k's
    displacement is taken from step k-1, with the anchor (0, 0) as the step before step 1.
    The heading frame has x along the anchor course and y to port, so the displacement's
    compass bearing relative to the course is atan2(east, north) = atan2(-y, x). This is the
    same sign convention as the history's cog - cog0, so a starboard turn gives positive
    course in both.

    The history's speed and course come from the receiver's SOG and COG, while the future's
    come from the displacement over one 60 s step. The two are not the same quantity in
    principle. On the test split the measured difference is small: median 0.47 deg of course
    and 0.11 kn of speed.
    """
    y = torch.as_tensor(y, dtype=torch.float32)
    prev = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], dim=1)
    d = y - prev
    speed_kn = torch.linalg.norm(d, dim=-1) / DT_S / KN_TO_MS
    course = torch.rad2deg(torch.atan2(-d[..., 1], d[..., 0]))
    return speed_kn, _wrap_deg(course)


def tokens_from_window(x_seq, y=None) -> torch.Tensor:
    """Four-hot tokens, LongTensor of shape (B, L, 4) with L = 30 (history) or 60 (with y).

    ``x_seq`` is (B, 30, 6) as built by ``aistraj.data.windows``: columns 0-4 are used, and
    column 5 (minutes before the anchor) is implied by the step order.
    """
    x = torch.as_tensor(x_seq, dtype=torch.float32)
    xs = x[..., 0] * 1000.0
    ys = x[..., 1] * 1000.0
    vs = x[..., 2] * 10.0
    cs = torch.rad2deg(torch.atan2(x[..., 3], x[..., 4]))
    if y is not None:
        fut = torch.as_tensor(y, dtype=torch.float32)
        fv, fc = future_kinematics(fut)
        xs = torch.cat([xs, fut[..., 0]], dim=1)
        ys = torch.cat([ys, fut[..., 1]], dim=1)
        vs = torch.cat([vs, fv], dim=1)
        cs = torch.cat([cs, fc], dim=1)
    (x_lo, x_hi), (y_lo, y_hi), (v_lo, v_hi), (c_lo, c_hi) = ATTR_RANGES
    return torch.stack(
        [
            to_bins(xs, x_lo, x_hi, N_BINS[0]),
            to_bins(ys, y_lo, y_hi, N_BINS[1]),
            to_bins(vs, v_lo, v_hi, N_BINS[2]),
            to_bins(cs, c_lo, c_hi, N_BINS[3], wrap=True),
        ],
        dim=-1,
    )


class TrAISformer(nn.Module):
    """Causal Transformer over four-hot tokens, trained by cross entropy.

    Each time step embeds its four attributes with separate tables and concatenates them,
    so d_model is the sum of ``emb_dims``. A learned position embedding and a pre-norm stack
    of causal encoder layers follow, then a final LayerNorm and one linear head per attribute.
    Position i predicts the token at i + 1.

    ``input_dim``, ``static_dim`` and ``target_resid`` are accepted only so the model can
    be built and called like the other forecasters. The paper uses no static features, and
    the tokens are discrete, so no input standardisation is applied.
    """

    head_kind = "traisformer"

    def __init__(
        self,
        n_bins: tuple[int, int, int, int] = N_BINS,
        ranges: tuple[tuple[float, float], ...] = ATTR_RANGES,
        emb_dims: tuple[int, int, int, int] = (128, 128, 64, 64),
        n_layer: int = 4,
        n_head: int = 8,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        max_len: int = 60,
        history: int = 30,
        horizon: int = 30,
        input_dim: int = 6,
        static_dim: int = 10,
    ) -> None:
        super().__init__()
        if max_len < history + horizon:
            raise ValueError(f"max_len {max_len} must cover history + horizon")
        d_model = sum(emb_dims)
        if d_model % n_head:
            raise ValueError(f"d_model {d_model} must be divisible by n_head {n_head}")
        self.n_bins = tuple(n_bins)
        self.ranges = tuple(tuple(r) for r in ranges)
        # Bin widths of x and y in metres. Jitter and the covariance floor both use them.
        self.xy_widths = tuple(
            (hi - lo) / n for (lo, hi), n in zip(self.ranges[:2], self.n_bins[:2], strict=True)
        )
        self.history = history
        self.horizon = horizon
        self.max_len = max_len
        self.input_dim = input_dim
        self.static_dim = static_dim

        self.embeds = nn.ModuleList(
            nn.Embedding(n, e) for n, e in zip(self.n_bins, emb_dims, strict=True)
        )
        self.pos = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model,
            n_head,
            dim_feedforward=dim_feedforward or 4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer,
            num_layers=n_layer,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        # Upper-triangular -inf mask: position i attends to positions 0..i only.
        causal = torch.triu(torch.full((max_len, max_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", causal, persistent=False)
        self.heads = nn.ModuleList(nn.Linear(d_model, n) for n in self.n_bins)

    def hidden(self, tokens: torch.Tensor) -> torch.Tensor:
        """Final hidden states (B, L, d_model) for tokens (B, L, 4)."""
        length = tokens.shape[1]
        if length > self.max_len:
            raise ValueError(f"sequence length {length} exceeds max_len {self.max_len}")
        parts = [emb(tokens[..., k]) for k, emb in enumerate(self.embeds)]
        h = torch.cat(parts, dim=-1) + self.pos.weight[:length]
        h = self.drop(h)
        mask = self.causal_mask[:length, :length]
        return self.blocks(h, mask=mask, is_causal=True)

    def logits(self, tokens: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Four logit tensors (B, L, n_k), one per attribute, one position per input step."""
        h = self.hidden(tokens)
        return tuple(head(h) for head in self.heads)

    def _check_history(self, x_seq: torch.Tensor) -> None:
        if x_seq.shape[1] != self.history:
            raise ValueError(f"expected history {self.history}, got {x_seq.shape[1]}")

    def forward(
        self,
        x_seq: torch.Tensor,
        x_static: torch.Tensor | None = None,
        target_resid: torch.Tensor | None = None,
        teacher_forcing: float = 0.0,
    ) -> tuple[torch.Tensor, ...]:
        """Logits of the history tokens only: four tensors (B, 30, n_k). Other arguments unused."""
        self._check_history(torch.as_tensor(x_seq))
        return self.logits(tokens_from_window(x_seq))

    def loss(self, x_seq: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Next-token cross entropy, summed over the four attributes.

        The 60-token sequence (history then future) is fed in without its last token. Position
        i then predicts token i + 1 for i = 0..58, which is the same as the paper. Each
        attribute's cross entropy is averaged over batch and positions, and the four are summed.
        """
        tokens = tokens_from_window(x_seq, y)
        logits = self.logits(tokens[:, :-1])
        total = logits[0].new_zeros(())
        for k, lg in enumerate(logits):
            target = tokens[:, 1:, k]
            total = total + F.cross_entropy(lg.reshape(-1, lg.shape[-1]), target.reshape(-1))
        return total

    @staticmethod
    def _pick(
        logits: torch.Tensor,
        temperature: float,
        top_k: int | None,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        """One bin per row from (N, n_k) logits: argmax at temperature 0, else a sample."""
        if temperature == 0:
            return logits.argmax(dim=-1)
        logits = logits / temperature
        if top_k is not None:
            kth = torch.topk(logits, min(top_k, logits.shape[-1])).values[..., -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        # torch.multinomial needs its generator and its input on one device. The generator
        # may be on CPU while the model is on CUDA, so sample where the generator lives and
        # move the drawn bin back to the logits' device.
        gen_device = generator.device if generator is not None else probs.device
        idx = torch.multinomial(probs.to(gen_device), 1, generator=generator)
        return idx.squeeze(-1).to(probs.device)

    @torch.no_grad()
    def sample(
        self,
        x_seq: torch.Tensor,
        n_samples: int = 16,
        temperature: float = 1.0,
        top_k: int | None = None,
        jitter: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample future trajectories in metres, shape (n_samples, B, horizon, 2).

        Each step runs the full model on the tokens so far and samples the four attributes of
        the next step. The output keeps only x and y, as metres in the heading frame.
        ``temperature=0`` takes the argmax, so the result is deterministic when ``jitter`` is
        off. Jitter is uniform within each bin and draws from ``generator`` when given.
        """
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        x = torch.as_tensor(x_seq, dtype=torch.float32)
        self._check_history(x)
        was_training = self.training
        self.eval()
        try:
            batch = x.shape[0]
            # Sample-major repeat: row s * B + b is sample s of window b.
            seq = tokens_from_window(x).repeat(n_samples, 1, 1)
            hist_len = seq.shape[1]
            for _ in range(self.horizon):
                h = self.hidden(seq)[:, -1]
                step = torch.stack(
                    [self._pick(head(h), temperature, top_k, generator) for head in self.heads],
                    dim=-1,
                )
                seq = torch.cat([seq, step.unsqueeze(1)], dim=1)
            future = seq[:, hist_len:, :2]
            out = []
            for k in range(2):
                lo, hi = self.ranges[k]
                n = self.n_bins[k]
                out.append(bin_centres(future[..., k], lo, hi, n))
            xy = torch.stack(out, dim=-1)
            if jitter:
                widths = torch.tensor(self.xy_widths, device=xy.device, dtype=xy.dtype)
                gen_device = generator.device if generator is not None else xy.device
                noise = torch.rand(xy.shape, generator=generator, device=gen_device) - 0.5
                xy = xy + noise.to(xy.device, xy.dtype) * widths
            return xy.reshape(n_samples, batch, self.horizon, 2)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def forecast(
        self,
        x_seq: torch.Tensor,
        x_static: torch.Tensor | None = None,
        n_samples: int = 16,
        point: str = "mean",
        jitter: bool = True,
        **sample_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Point forecast, covariance and the samples: (mu (B,T,2), cov (B,T,2,2), samples).

        ``point`` is "mean" or "median" (coordinate-wise). The covariance is the sample
        covariance about mu plus ``covariance_floor(xy_widths, jitter)``: with jitter on, the
        quantisation variance is already in the samples and only an epsilon is added; with
        jitter off, bin_width^2 / 12 per axis is added. Either way it stays positive definite
        when the samples collapse.
        """
        samples = self.sample(x_seq, n_samples=n_samples, jitter=jitter, **sample_kwargs)
        if point == "mean":
            mu = samples.mean(dim=0)
        elif point == "median":
            mu = torch.quantile(samples, 0.5, dim=0)
        else:
            raise ValueError(f"point must be 'mean' or 'median', got {point!r}")
        diff = samples - mu
        dof = max(n_samples - 1, 1)
        cov = torch.einsum("nbti,nbtj->btij", diff, diff) / dof
        floor = covariance_floor(self.xy_widths, jitter)
        cov = cov + torch.diag(torch.tensor(floor, dtype=cov.dtype))
        return mu, cov, samples
