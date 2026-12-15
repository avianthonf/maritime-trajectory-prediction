# 07. TrAISformer: reimplementation details

- Status: research note, no code written, nothing run.
- Scope: Nguyen and Fablet, "TrAISformer - A Transformer Network with Sparse Augmented Data
  Representation and Cross Entropy Loss for AIS-based Vessel Trajectory Prediction".
  Paper: <https://arxiv.org/abs/2109.03958>, text read from the arXiv HTML rendering of v4
  <https://arxiv.org/html/2109.03958v4>. Code: <https://github.com/CIA-Oceanix/TrAISformer>.
- Access date for every source below: 2026-12-15.
- Notation: "paper S.x" means that section of the arXiv v4 HTML. "code" links are the raw
  files on branch `main`; line numbers refer to those raw files (fetched 2026-12-15).
- Where a fact is not in the paper or the code I say "not stated". Where I derived a number
  myself from the code, I say "derived".

## 0. Sources and access log

| Source | URL | HTTP | Used for |
|---|---|---|---|
| arXiv abstract page | <https://arxiv.org/abs/2109.03958> | 200 | Title, submission date (8 Sep 2021). No journal reference found in the page text. |
| arXiv PDF | <https://arxiv.org/pdf/2109.03958> | 200 | Downloaded (17.6 MB) to a scratch folder; not parsed. The HTML rendering was used instead. |
| arXiv HTML v4 | <https://arxiv.org/html/2109.03958v4> | 200 | All paper facts (text extracted from the HTML; "arXiv:2109.03958v4 [cs.AI] 03 Jan 2024"). |
| README | <https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/README.md> | 200 | Data source, data format, km vs nmi note. |
| config | <https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py> | 200 | All hyperparameters (`Config`). |
| models | <https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py> | 200 | Embeddings, transformer, heads, loss, optimiser. |
| trainers | <https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trainers.py> | 200 | `sample()`, LR schedule, checkpointing. |
| utils | <https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/utils.py> | 200 | Haversine, top-k and vicinity masks. |
| datasets | <https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/datasets.py> | 200 | Dataset clamp and padding. |
| trAISformer (main script) | <https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py> | 200 | Pickle loading, track filter, evaluation loop, horizon labels. |
| GeoTrackNet csv2pkl.py | <https://raw.githubusercontent.com/CIA-Oceanix/GeoTrackNet/master/data/csv2pkl.py> | 200 | Upstream preprocessing named in the README. Its active configuration is Aruba, not DMA. |
| Wikipedia, Nautical mile | <https://en.wikipedia.org/wiki/Nautical_mile> | 200 | Secondary source: international nautical mile = 1,852 m. Used only for km conversions. |
| NIST SP 811 App. B.8 | <https://physics.nist.gov/Pubs/SP811/appenB8.html> | 200 | Fetched; no nautical-mile text found. Not used. |
| NOAA nautical mile | <https://oceanservice.noaa.gov/facts/nautical-mile.html> | 200 | Fetched; no matching text. Not used. |
| GitHub API contents of the repo | <https://api.github.com/repos/CIA-Oceanix/TrAISformer/contents> | 403 | Session has no GitHub access for this repo; repo file list could not be read. |
| GitHub repo web page | <https://github.com/CIA-Oceanix/TrAISformer> | 403 | Same; not readable through the proxy. |
| NIST non-SI units page | <https://physics.nist.gov/cuu/Units/nonSI.html> | 404 | Not used. |

Project files read (repo-relative paths, not URLs): `configs/data_vessel.yaml`,
`docs/decisions/0006-windowing-and-history.md`, `docs/data_card.md` (sections 3 and 4),
`docs/environment.md` (line 68), `docs/research/01-dataset.md` (section 4a),
`docs/research/SUMMARY.md`.

## 1. Input representation ("four-hot")

- Definition. Each attribute (lat, lon, SOG, COG) is discretised into bins and one-hot
  encoded. The four one-hot vectors are concatenated into one "four-hot" vector h_t
  (eq. 3; Algorithm 1). Source: [paper S.III-A](https://arxiv.org/html/2109.03958v4).
- Bins (paper). Resolution 0.01 deg for lat and lon, 1 knot for SOG, 5 deg for COG.
  Source: [paper S.IV-A, Hyper-parameters](https://arxiv.org/html/2109.03958v4).
- Bins (code). `lat_size = 250`, `lon_size = 270`, `sog_size = 30`, `cog_size = 72`.
  Source: [config_trAISformer.py:44-47](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py).
  Check: 2.5 deg / 250 = 0.01 deg (lat), 2.7 deg / 270 = 0.01 deg (lon), so the code
  matches the paper. SOG: 30 bins up to 30 kn gives 1 kn bins; COG: 72 bins gives 5 deg.
  The 30 kn ceiling matches paper S.IV-A ("SOG >= 30 knots" removed).
- Value ranges.
  - Lat/lon box: lat 55.5 to 58.0 N, lon 10.3 to 13.0 E
    ([paper S.IV-A](https://arxiv.org/html/2109.03958v4);
    [config:55-58](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
  - Max SOG: 30 kn (paper Algorithm 1 takes SOG_max as input; code `sog_size = 30`,
    config:46). The model also stores `self.sog_range = 30.` (models.py:149), which the
    forward pass does not use.
  - COG: 0 to 360 deg (paper Algorithm 1, `onehot(COG, 0, 360, N_COG)`).
- Quantisation in the code. Index = floor(x * size) for a normalised value x in [0, 1)
  ([models.py:256-259](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)).
  Values are clamped to 0.9999 ([datasets.py:66](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/datasets.py)).
  The degree-to-[0, 1) normalisation is not in this repo (see section 5).
- Embedding sizes per attribute. Lat 256, lon 256, SOG 128, COG 128
  ([paper S.IV-A](https://arxiv.org/html/2109.03958v4);
  [config:50-53](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
- Combination. Concatenation, not sum. Paper: e_t is "the concatenation of e_t^att"
  ([paper S.III-A](https://arxiv.org/html/2109.03958v4)). Code:
  `torch.cat((lat, lon, sog, cog), dim=-1)`
  ([models.py:309](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)).
- Total d_model = 256 + 256 + 128 + 128 = 768
  ([paper S.IV-A](https://arxiv.org/html/2109.03958v4) states 768;
  [config:92](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
- Implementation note. The code uses four `nn.Embedding` lookups indexed by bin number
  ([models.py:161-164](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)).
  This is equivalent to multiplying each one-hot vector by its embedding matrix. The
  paper calls the mapping "one-to-one" (S.III-A).
- Coarse bins. The paper merges three consecutive bins for a coarse four-hot vector
  (S.IV-A; Algorithm 3). The code does not do this; see section 3.

## 2. Architecture

- Family. Decoder-only, causal transformer, "akin to the GPT models"
  ([paper S.III-B](https://arxiv.org/html/2109.03958v4)). Code is based on minGPT
  ([README:5](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/README.md),
  [models.py:19-20](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)).
- Causality. Lower-triangular mask over `max_seqlen x max_seqlen`, applied with `-inf`
  before softmax
  ([models.py:55-56, 68-70](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)).
  The paper text does not mention a causal mask ("not stated" in the paper; code only).
- Layers and heads. 8 layers, 8 heads
  ([paper S.IV-A](https://arxiv.org/html/2109.03958v4);
  [config:89-90](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
  Head size 768 / 8 = 96 (derived; models.py:44 asserts only that 768 is divisible by 8).
- Block. Pre-LayerNorm. Attention then MLP, each with a residual connection. MLP is
  Linear(768, 3072), GELU, Linear(3072, 768), Dropout
  ([models.py:79-97](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)).
  The paper does not describe the block (code only).
- Dropout. Embedding, attention and residual dropout each 0.1
  ([config:94-96](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
  Paper: not stated.
- Positional encoding. A learned absolute position embedding of shape (1, 120, 768),
  initialised to zeros and not touched by the weight init
  ([models.py:167](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py),
  init at models.py:189-196). Paper: not stated.
- Output head. One Linear(768, 622, bias=False) producing 250 + 270 + 30 + 72 logits, then
  split into the four heads
  ([models.py:176-179, 317-318](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)).
- Initialisation. Normal(0, 0.02) for Linear and Embedding weights, zero biases, LayerNorm
  gamma 1 and beta 0 ([models.py:189-196](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)).
- Parameter count. Not stated in the paper. The paper says only that TrAISformer has
  "~300 times more parameters" than the next most complex benchmark model (S.V, text
  reference to a table that is missing from the HTML). Derived by hand from the config
  (not executed): embeddings 146,176; positions 120 x 768 = 92,160; 8 blocks at 7,087,872
  each = 56,702,976; final LayerNorm 1,536; head 477,696; blur kernel 3. Total
  **57,420,547** (derived). The code logs the exact count at runtime
  ([models.py:184](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)).

## 3. Loss

- Paper. Cross entropy over the four-hot target, summed over the L predicted steps
  (eq. 7, [paper S.III-C](https://arxiv.org/html/2109.03958v4)). The four heads are
  treated as independent categoricals (product of heads).
- Code, base loss. One `F.cross_entropy` per head (reduction none)
  ([models.py:325-336](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)).
  Combined as the plain sum of the four per-head losses
  ([models.py:374-375](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)).
  Padded positions are masked, then averaged over valid positions and over the batch
  ([models.py:377-380](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)).
- Multi-resolution term (paper). Eq. 8 adds beta times a cross entropy on a coarse
  version of the four-hot target. The coarse logits come from a `conv1d` with kernel
  [1/3, 1/3, 1/3] and stride 3 applied to the logits, giving N/3 bins
  ([paper S.III-C, Algorithm 3](https://arxiv.org/html/2109.03958v4)). Value of beta:
  not stated.
- Multi-resolution term (code). Not a coarse-bin loss. The code applies a fixed
  [1/3, 1/3, 1/3] kernel with replicate padding and stride 1 to the softmax
  probabilities, twice (`blur_n = 2`), then takes NLL against the original bins at full
  resolution, added with weight `blur_loss_w = 1.0`
  ([models.py:133-137, 338-372](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py);
  [config:71-74](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
  Its bin count is not reduced to N/3.
- Algorithm 2 in the paper writes the total as a product of the four CE terms. Eq. 7 and
  the code use a sum. See section 9.

## 4. Inference

- Procedure. Autoregressive. At each step: run the model on the whole context, take the
  last position's logits, sample one bin per head, convert the four bin indices to a
  point, append the point to the context, repeat
  ([paper S.III-C, eq. 9, Algorithm 4](https://arxiv.org/html/2109.03958v4);
  [trainers.py:43-108](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trainers.py)).
- Sampling. Plain categorical sampling (`torch.multinomial`) when `sample=True`
  ([trainers.py:90-94](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trainers.py)).
  The evaluation loop uses `sample=True`
  ([trAISformer.py:146](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py)).
  The deterministic variant takes argmax per head
  ([trainers.py:95-99](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trainers.py));
  this is "No-Stoch" in the paper (S.IV-B). The four heads are independent in the model,
  so per-head argmax equals the joint argmax (my reasoning, from the independence in S.III-C).
- Top-k. The paper does not mention top-k (not stated). Code default `top_k = 10`
  ([config:66](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)),
  applied to all four heads
  ([trainers.py:77-81](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trainers.py);
  [utils.py:79-83](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/utils.py)).
  It keeps the k largest logits; the rest are set to -inf.
- Vicinity mask. Not in the paper. Code default `sample_mode = "pos_vicinity"` with
  `r_vicinity = 40` ([config:65, 67](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
  For lat and lon only, bins with |index - index of the last input token| >= r/2 = 20 are
  set to -inf
  ([trainers.py:71-75](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trainers.py);
  [utils.py:85-99](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/utils.py)).
  Arithmetic (mine): 20 bins of 0.01 deg is about 22 km of latitude.
- Temperature. 1.0 in the evaluation call
  ([trAISformer.py:145](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py);
  default at [trainers.py:46](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trainers.py)).
  Paper: not stated.
- Number of samples N. 16
  ([paper S.IV-A](https://arxiv.org/html/2109.03958v4);
  [config:32](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py);
  [trAISformer.py:141](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py)).
- Feedback value (bin midpoint or bin centre?). The bin centre, with no noise inside the
  bin. Code: value = (index + 0.5) / size, with `d2inf_pred = 0.5`
  ([trainers.py:62, 101-103](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trainers.py)).
  The paper says the same: "we use the mid-points of the bins" (S.III-A) and the inverse
  of the four-hot is "pseudo-inverse" (Algorithm 4).
- Point forecast. The paper gives no point-forecast rule. It reports best-of-N only (see
  below). The point forecast in the code is the per-step minimum over the 16 samples'
  errors, which is an oracle that uses the ground truth.
- Best-of-N, exactly.
  - Paper text (S.IV-A): "for each model, we sampled N predictions for each target
    trajectory and reported the best result."
  - Paper (S.IV-B, on Fig. 7): for probabilistic models, "we report among 16 sampled
    trajectories the one closest to the real trajectory." This reads as one whole
    trajectory per target.
  - Code
    ([trAISformer.py:153-163](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py)):
    haversine error per position, per sample. Then `error_ens.min(dim=-1)` takes the
    minimum over the 16 samples separately at each time step. The masked mean over
    tracks is then taken at each step.
  - Difference. A per-step minimum is at most the error of any single whole-trajectory
    choice, so the code's number is equal to or lower than the paper's wording would give.
    Mean-of-samples is different again: the code computes it (`error_ens.mean`,
    trAISformer.py:157) but does not report it.
- Output of the released evaluation. A plot only
  ([trAISformer.py:168-194](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py)).
  No CSV or table is written.

## 5. Data

- Provider. Danish Maritime Authority (DMA)
  ([paper S.IV-A](https://arxiv.org/html/2109.03958v4);
  [README:18](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/README.md)).
- Period. 1 Jan 2019 to 31 Mar 2019; about 712 million raw messages
  ([paper S.IV-A](https://arxiv.org/html/2109.03958v4)).
- Region. Rectangle (55.5 N, 10.3 E) to (58.0 N, 13.0 E)
  ([paper S.IV-A](https://arxiv.org/html/2109.03958v4);
  [config:55-58](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
- Vessel types. "cargo and tanker vessels" ([paper S.IV-A](https://arxiv.org/html/2109.03958v4)).
  The `CARGO_TANKER_ONLY` flag in GeoTrackNet's `csv2pkl.py` is in its Aruba configuration
  ([csv2pkl.py:195-200](https://raw.githubusercontent.com/CIA-Oceanix/GeoTrackNet/master/data/csv2pkl.py)).
- Preprocessing, as listed in the paper (S.IV-A):
  1. Remove SOG >= 30 kn.
  2. Remove moored or at-anchor vessels.
  3. Remove observations within 1 nmi of the coastline.
  4. Split voyages at gaps longer than 2 h (contiguous voyage: maximum interval below 2 h).
  5. Remove voyages with fewer than 20 points or shorter than 4 h.
  6. Remove messages with empirical speed above 40 kn.
  7. Down-sample to a 10-minute rate.
  8. Split voyages longer than 20 h.
  The code does not contain these steps. The GeoTrackNet script has a 2000 m coastline
  distance and a 30 kn SOG ceiling, but only in its Aruba configuration
  ([csv2pkl.py:81, 190](https://raw.githubusercontent.com/CIA-Oceanix/GeoTrackNet/master/data/csv2pkl.py)).
  This matches the existing note `docs/research/01-dataset.md` section 4b.
- Time step. 10 minutes ([paper S.II](https://arxiv.org/html/2109.03958v4): "we fix the
  time step at 10 minutes"). The code's figure axis divides the step index by 6 and labels
  it hours ([trAISformer.py:169](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py)),
  which also implies 10 minutes per step.
- History length. 3 h, i.e. 18 steps ([paper S.IV-A](https://arxiv.org/html/2109.03958v4);
  `init_seqlen = 18`, [config:34](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
- Horizon. Up to 15 h in the paper ([paper S.IV-A](https://arxiv.org/html/2109.03958v4)).
  Reported at 1, 2 and 3 h (Table I). The code evaluates 24 steps after the history
  (`max_seqlen = init_seqlen + 6*4 = 42`, [trAISformer.py:130](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py)),
  which is 4 h at 10 minutes per step.
- Training sequence. Maximum 120 steps, i.e. 20 h
  ([config:35](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py);
  [trAISformer.py:98](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py)
  adds one step for the input/target shift).
- Split. By time, not by vessel. Train 1 Jan to 10 Mar 2019; validation 11 to 20 Mar; test
  21 to 31 Mar ([paper S.IV-A](https://arxiv.org/html/2109.03958v4)). The split is
  not by vessel, and the paper does not say whether vessels overlap between sets.
- Code track filters. Leading part before SOG > 0.05 (normalised) is removed; tracks with
  NaN are dropped; tracks with length <= `min_seqlen = 36` are dropped
  ([trAISformer.py:72, 80-86](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py);
  [config:36](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
  36 steps at 10 minutes is 6 h, which conflicts with the paper's 4 h minimum (see section 9).
- Input normalisation. The model expects lat, lon, SOG and COG already scaled to [0, 1)
  ([datasets.py:34-40 docstring](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/datasets.py)).
  The scaling constants are not in the repo. The README says the processed data is in
  `./data/ct_dma/` with raw fields `[lat, lon, sog, cog, unix_timestamp, mmsi]`
  ([README:21-22](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/README.md)).
  Whether that folder is in the repo could not be checked (403).
- Upstream conversion. The README points to GeoTrackNet's `csv2pkl.py` for the DMA
  conversion ([README:19](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/README.md)).
  That script's active configuration is Aruba, with no DMA section. The DMA conversion is
  therefore unverified.

## 6. Training

- Optimiser. AdamW ([paper S.IV-A](https://arxiv.org/html/2109.03958v4);
  [models.py:241](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)).
  Betas (0.9, 0.95) ([config:101](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
  Weight decay 0.1, applied only to Linear and Conv1d weights; not to biases, LayerNorm,
  embeddings or the position embedding
  ([models.py:198-242](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py);
  [config:103](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
- Learning rate. 6e-4 ([paper S.IV-A](https://arxiv.org/html/2109.03958v4);
  [config:100](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
- Schedule. Linear warm-up over 10,240 units (`warmup_tokens = 512*20`,
  [config:106](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)),
  then cosine decay to a floor of 10% of the base rate. The progress counter is
  `(seqs >= 0).sum()`, which counts every scalar entry of the batch, including padding and
  all four attributes, not positions
  ([trainers.py:207-218](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trainers.py)).
  `final_tokens = 2 * N_train * 120` is set at runtime
  ([trAISformer.py:107](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py)).
  Paper: "cyclic cosine decay learning rate scheduler" (S.IV-A). The code has one cosine
  pass with no restarts.
- Batch size. 32 ([config:31](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
  Paper: not stated.
- Epochs. 50 ([paper S.IV-A](https://arxiv.org/html/2109.03958v4);
  [config:30](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)).
- Model selection. Checkpoint with the lowest validation loss is kept
  ([trainers.py:261-277](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trainers.py)).
  Paper: "50 epochs with early stopping" (S.IV-A). The code has no patience counter.
- Gradient clipping. Norm 1.0
  ([config:102](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py);
  [trainers.py:203](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trainers.py)).
- Maximum sequence length. 120 steps in training
  ([config:35](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py));
  20 h in the paper ([S.IV-A](https://arxiv.org/html/2109.03958v4)).
- Seed. 42 ([trAISformer.py:53](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py)).
  Paper: not stated.
- Hardware and time. One GTX 1080 Ti; about 60 minutes to process 10 days of test data
  ([paper S.IV-A](https://arxiv.org/html/2109.03958v4)).

## 7. Reported results

Metric. Great-circle (haversine) distance between predicted and true position, with Earth
radius R ([paper eq. 10, S.IV-A](https://arxiv.org/html/2109.03958v4)). The paper does not
state the value of R; the code uses R = 6371 km
([utils.py:70](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/utils.py)).
The paper reports nautical miles; the code reports km
([README:27](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/README.md)).
Table values are "mean prediction performance" with the best-of-16 rule above.

Table I (paper S.IV-B, nmi as printed; km derived with 1 nmi = 1.852 km, from the
[Wikipedia secondary source](https://en.wikipedia.org/wiki/Nautical_mile)):

| Model | 1 h (nmi) | 2 h (nmi) | 3 h (nmi) |
|---|---|---|---|
| LSTM_seq2seq | 5.83 | 8.39 | 11.64 |
| Conv_seq2seq | 4.23 | 6.77 | 9.66 |
| LSTM_seq2seq_att | 3.35 | 6.41 | 9.65 |
| Clustering_LSTM_seq2seq_att [18] | 0.78 | 1.93 | 3.66 |
| GeoTrackNet [45] | 0.72 | 1.59 | 2.67 |
| **TrAISformer** | **0.48** | **0.94** | **1.64** |
| TrAISformer_No-Stoch | 1.28 | 2.88 | 5.02 |

TrAISformer in km (derived): 1 h = 0.889 km, 2 h = 1.741 km, 3 h = 3.037 km.

- The paper's own text (S.IV-B) states that the 1 h to 3 h errors are "average" values with
  the best-of-16 rule; for the clustering model [18] the paper notes a best-case subset.
- Visibility horizon (paper S.IV-B): TrAISformer stays below 10 nmi up to 9.67 h; best
  benchmark LSTM_seq2seq_att up to 1.67 h. The conclusion repeats "9-hour-ahead prediction
  error below 10 nmi" (S.V).
- 10, 20 and 30 minutes: not stated in the text. Fig. 6 plots the curve from 10 min to 15 h,
  but the figure's values are not given in the text.

Table II, ablation (paper S.IV-C, nmi):

| Variant | 1 h | 2 h | 3 h |
|---|---|---|---|
| Standard transformer (raw lat, lon, SOG, COG; MSE) | 4.75 | 8.36 | 11.40 |
| Four-hot without embedding (MLP; MSE) | 5.02 | 9.69 | 15.04 |
| Four-hot embedding, regression (MSE) loss | 5.53 | 10.64 | 16.06 |
| TrAISformer | 0.48 | 0.94 | 1.64 |

## 8. Adaptation to our project

Our setting, from the repo:
- Windows on a 1-minute grid, 30 min history (30 steps), 30 min future (30 steps), stride
  5 min, drop windows with median SOG below 1 kn
  ([configs/data_vessel.yaml, `resample`, `windows`](/home/user/maritime-trajectory-prediction/configs/data_vessel.yaml);
  [ADR 0006](/home/user/maritime-trajectory-prediction/docs/decisions/0006-windowing-and-history.md)).
- Reported horizons +10, +20, +30 min.
- Box lat 55.0 to 58.0 N, lon 10.3 to 13.0 E
  ([configs/data_vessel.yaml, `clean.bbox`](/home/user/maritime-trajectory-prediction/configs/data_vessel.yaml);
  [docs/data_card.md section 3](/home/user/maritime-trajectory-prediction/docs/data_card.md)).
- Period 1 to 28 March 2024, not the paper's 2019 period
  ([docs/data_card.md:16, 42, 46-48](/home/user/maritime-trajectory-prediction/docs/data_card.md)).
- Class A vessels only, all types
  ([configs/data_vessel.yaml, `keep_mobile_types`](/home/user/maritime-trajectory-prediction/configs/data_vessel.yaml)).
- Vessel-only split (`split.mode: "vessel"`, ADR 0026)
  ([configs/data_vessel.yaml, `split`](/home/user/maritime-trajectory-prediction/configs/data_vessel.yaml)).
- Input arrays are heading-frame metres, not absolute lat/lon
  ([docs/data_card.md section 4, step 4](/home/user/maritime-trajectory-prediction/docs/data_card.md)).

Departures we will be forced to make. Effects on error are my reasoning, not measured.

| # | Paper | Ours | Forced by | Likely effect on error |
|---|---|---|---|---|
| D1 | 10-minute step ([S.II](https://arxiv.org/html/2109.03958v4)) | 1-minute step | `resample.interval_s: 60` (ADR 0005) | At 10 kn a vessel moves about 0.31 km per minute (10 x 1.852 / 60; derived), so a 0.01 deg lat bin (about 1.11 km) holds a vessel for several steps. Most targets repeat the same bin, so the classifier learns "stay" often. Effect on 10 to 30 min error is unknown. |
| D2 | 3 h history, 18 steps ([S.IV-A](https://arxiv.org/html/2109.03958v4)) | 30 min history, 30 steps | ADR 0006 (CPU budget) | The paper argues that long history is needed at waypoints ([S.IV-B, Fig. 8](https://arxiv.org/html/2109.03958v4)). Expect larger error at turns and where the route is ambiguous. No paper ablation on history length. |
| D3 | Horizons 1, 2, 3 h, up to 15 h | 10, 20, 30 min | Project brief | Errors at 10 to 30 min are much smaller than the paper's 1 to 3 h numbers. Not comparable with Table I. No 10 to 30 min numbers exist in the paper text. |
| D4 | Box lat 55.5 to 58.0 N (2.5 deg) | Box lat 55.0 to 58.0 N (3.0 deg) | ADR 0003 (Øresund) | At 0.01 deg, 300 lat bins instead of 250 (our 3.0 deg); lon stays at 270. Larger output head. Effect on error not known. |
| D5 | Cargo and tanker ([S.IV-A](https://arxiv.org/html/2109.03958v4)) | Class A, all types | `keep_mobile_types` | More heterogeneous behaviour (fishing, passenger, pilot boats). Likely more multimodal stop and start patterns; direction of the error change unknown. |
| D6 | Filters: SOG >= 30 kn removed, 2 h voyage gap, voyages >= 4 h, implied speed > 40 kn, moored removed ([S.IV-A](https://arxiv.org/html/2109.03958v4)) | `sog_max_valid_kn 50`, `implied_speed_max_kn 40`, `voyage_gap_min 10`, `min_voyage_min 60`, median SOG < 1 kn dropped | `configs/data_vessel.yaml` | Shorter voyages and more windows; the stationary filter is stricter than the paper's moored filter. SOG range 0 to 50 kn means our SOG head needs more bins or clipping at 30 kn (decision needed; see D10). |
| D7 | Time split, vessels may overlap ([S.IV-A](https://arxiv.org/html/2109.03958v4)) | Vessel-only split | ADR 0026 | A held-out vessel is harder than a held-out day. Expect higher test error than the paper's numbers, even before the model change. |
| D8 | Best-of-16 per step in code; best-of-16 per trajectory in the text | Must choose one rule and report it | Evaluation honesty | Per-step minimum is an oracle and lower than any single chosen sample. Report mean-of-samples and the best-of-16 per trajectory, both labelled. See `docs/research/SUMMARY.md` item 6. |
| D9 | About 57.4 M parameters (derived, section 2) | At most about 1 M parameters per model | [docs/environment.md:68](/home/user/maritime-trajectory-prediction/docs/environment.md) | Roughly 57 times smaller. Our model will be far smaller than the paper's, so expect higher error than Table I; the size of the gap is not known. |
| D10 | Absolute lat/lon bins, 1 kn SOG, 5 deg COG ([S.III-A, S.IV-A](https://arxiv.org/html/2109.03958v4)) | Heading-frame metres, SOG/10, sin and cos of COG relative to the anchor ([docs/data_card.md section 4](/home/user/maritime-trajectory-prediction/docs/data_card.md)) | Our representation | The four-hot grid is fixed in absolute lat/lon. Heading-frame inputs can still be used, but the output must be binned in absolute lat/lon (or the grid must be rotated per window). This needs an ADR. |
| D11 | Midpoint feedback, bin 0.01 deg | Same | Paper method ([S.III-A](https://arxiv.org/html/2109.03958v4)) | Quantisation: the paper quotes "around 0.15 nmi" (0.28 km) for a 0.01 deg bin, which is a quarter of the bin width (derived; the paper also says the error is "half of the resolution", which would be 0.3 nmi, 0.56 km). Relative to 10 to 30 min errors this is a material floor. |
| D12 | Coarse multi-resolution loss, N/3 bins, beta ([S.III-C, Alg. 3](https://arxiv.org/html/2109.03958v4)) | Code's blur on probabilities, weight 1.0 ([models.py:338-372](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)) | Choice | Two different things. Choose one and record it in an ADR. Effect not known. |
| D13 | No top-k, no vicinity, temperature not stated | Code defaults: top-k 10, vicinity 20 bins each side, temperature 1.0 ([config:65-67](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)) | Code default | At 1-minute steps the vicinity (about 22 km of latitude) rarely binds for ship speeds (derived). Top-k may matter for diversity. Test both or drop. |
| D14 | Training sequences up to 120 steps (20 h, [config:35](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)) | 60 steps (30 history + 30 future) | Our window design | Shorter context and a shorter learned position table. The model can look back only 30 min, so long-range waypoint context (paper S.IV-B, Fig. 8) is unavailable. |
| D15 | Eval: 24 steps (code) | 30 steps | Our horizon | Make the horizon index explicit. The released code's "1 h" label is at position index 24, which is 7 steps after the last observed frame under 10-minute steps (section 9). |

## 9. Discrepancies between the paper and the released code

| # | Item | Paper | Code | Consequence |
|---|---|---|---|---|
| X1 | Coarse loss | Coarse N/3 logits via conv1d stride 3 ([S.III-C, Alg. 3](https://arxiv.org/html/2109.03958v4)) | Blur of probabilities, same bins, NLL ([models.py:338-372](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)) | Not the same loss. Choose explicitly. |
| X2 | Loss combination | Algorithm 2 writes the total as a product of the four CE terms | Sum of the four CE terms ([models.py:374-375](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/models.py)) | Sum is the right form for a joint NLL of independent heads. Treat Algorithm 2's product as a typo (my reasoning). |
| X3 | Best-of-N | "Best result" per trajectory, and "one closest to the real trajectory" ([S.IV-A, S.IV-B](https://arxiv.org/html/2109.03958v4)) | Per time step minimum over 16 samples ([trAISformer.py:153-163](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py)) | Code is lower or equal to the paper's wording. Do not compare the code's number with a per-trajectory oracle. |
| X4 | Horizon index | "1 h" = 6 steps after the history (my reading of L steps in S.III-C; the paper does not spell out its index) | Labels `pred_errors[6]` as 1 h, `[12]` as 2 h, `[18]` as 3 h ([trAISformer.py:169-188](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py)) | `pred_errors[k]` is the position at index 18 + k. The last observed frame is index 17. So `[6]` is 7 steps (70 min) after the last observed frame, `[12]` is 13 steps and `[18]` is 19 steps (derived from the code). The released plot's time axis starts at the first predicted step. Our horizon definition must be "steps after the last observed frame". |
| X5 | De-normalisation constants | Not stated in the paper | `v_ranges = [2, 3, 0, 0]`, `v_roi_min = [lat_min, -7, 0, 0]` ([trAISformer.py:128-129](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py)) | Config box is 2.5 deg lat and 2.7 deg lon from 10.3 E ([config:55-58](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)). The code uses 2 and 3, with a lon offset of -7. The lon offset does not change haversine (only differences and cos(lat) enter). The scale mismatch changes the km numbers by up to about 20% in lat and about 11% in lon, if the pkl used the config box. Whether the pkl used other constants is unverified. Do not reuse these constants. |
| X6 | Track length filter | Remove voyages shorter than 4 h ([S.IV-A](https://arxiv.org/html/2109.03958v4)) | Keep tracks with length > 36 steps ([trAISformer.py:86](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py); [config:36](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/config_trAISformer.py)) | At 10 minutes per step, 36 steps is 6 h, not 4 h. Unexplained; the upstream filter is not in the repo. |
| X7 | LR schedule | "cyclic cosine decay" ([S.IV-A](https://arxiv.org/html/2109.03958v4)) | One cosine decay, no restarts ([trainers.py:207-218](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trainers.py)) | Different. |
| X8 | Early stopping | "50 epochs with early stopping" ([S.IV-A](https://arxiv.org/html/2109.03958v4)) | 50 epochs, best validation checkpoint kept, no patience ([trainers.py:261-277](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trainers.py)) | Same in effect only if the paper also kept the best checkpoint. |
| X9 | Evaluation horizon | Up to 15 h ([S.IV-A](https://arxiv.org/html/2109.03958v4)) | 24 steps (4 h) ([trAISformer.py:130](https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/trAISformer.py)) | The released script does not reproduce the 15 h curve. |
| X10 | Midpoint error | Quoted as 0.15 nmi for 0.01 deg, described as "half of the resolution" ([S.III-A](https://arxiv.org/html/2109.03958v4)) | Not in the code | Half a 0.01 deg bin is 0.3 nmi (0.56 km). 0.15 nmi is a quarter bin, the mean error for a uniform position in the bin (derived). The paper does not say which. |
| X11 | Journal | IEEE Access, 2024 (brief) | Not stated in the fetched arXiv text | Journal version not checked. |

## 10. Not stated, unverified, or not checked

- Not stated in the paper: dropout, batch size, positional encoding, causal mask, block
  structure, top-k, vicinity, temperature, seed, beta, parameter count (only "~300 times"),
  the 10, 20 and 30 minute errors.
- Not stated in the paper and not in the code: the degree-to-[0, 1) normalisation of the
  pickles; the DMA CSV-to-pickle conversion; the train/val/test vessel membership.
- Unverified: the journal version (IEEE Access). Only the arXiv v4 text was read.
- Unverified: whether `data/ct_dma/` and `requirements.yml` are in the repo (GitHub access
  403).
- Unverified: the exact numbers of Table I under the paper's own horizon convention (the
  paper does not give its step index).
- Unverified: the 1 nmi = 1,852 m value rests on a secondary source (Wikipedia). NIST and
  NOAA pages fetched did not contain it.
- Not run: no model, script or evaluation was executed. The parameter count is derived by
  hand from the config. The km numbers are conversions of the paper's nmi values.
- Figure values (Fig. 6, Fig. 7, Fig. 8) were not read as data.
- The GeoTrackNet script was read only for its active configuration (Aruba).
- Existing notes checked for agreement: `docs/research/01-dataset.md` section 4a and
  `docs/research/SUMMARY.md` items 4, 6 and 7. No contradiction with this note found.
