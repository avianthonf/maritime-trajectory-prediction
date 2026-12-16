# Vessel trajectory prediction from AIS data

Deep Learning course project (PAAML506, VIT MSc AI/ML), problem P02. The project forecasts
where a ship will be 10, 20 and 30 minutes ahead, from Danish Maritime Authority (DMA) AIS
data.

## Summary

The project forecasts vessel positions 10, 20 and 30 minutes ahead. The data are one month
of Class A AIS position reports (March 2024) from a box south of Denmark, covering the
Kattegat and the Øresund (lat 55.0 to 58.0 N, lon 10.3 to 13.0 E). Five deep sequence
models are compared: a GRU encoder-decoder, an LSTM encoder-decoder, a non-autoregressive
Transformer, a temporal convolutional network (TCN) and a GRU with a mixture-density head
(GRU+MDN). A three-seed GRU+MDN ensemble is the main deep model; its headline point forecast is a
geometric median of the mixture (ADR 0036). The models are compared
with four simple references: stay still, constant velocity (CV), constant turn rate (CTRV) and a
Kalman filter. Split conformal calibration turns each forecast into 50% and 90% regions.

On the test split (157,924 windows from 417 vessels), every deep model and the ensemble has a
lower mean error than CV at all three horizons, and the paired 95% CIs exclude zero. The
ensemble's mean error is 11.6%, 14.1% and 16.0% lower than CV's at +10, +20 and +30 min. The
median is different. The ensemble's mean forecast has a higher median than CV at +10 and +20 min
(104.7 and 342.1 m against 96.0 and 335.0 m) and a lower one at +30 min (707.4 against 738.7 m).
The headline point forecast is the geometric median of the mixture (ADR 0036). Its median is
lower than CV's at all three horizons: 92.8, 319.2 and 684.5 m against 96.0, 335.0 and 738.7 m,
with paired 95% CIs that exclude zero. The +10 min gain (3.1 m) is about the size of the causal
anchor shift in CV's median (3.4 m), so it is not settled (see Limitations). A past-only gate that
sends straight tracks to CV does not close the gap for the ensemble's mean forecast (ADR 0035).
The 90% conformal regions of the deep models and the ensemble cover 89.5% to 90.8% of test
windows, against a nominal 90%.

## Headline results

Source: [`reports/RESULTS.md`](reports/RESULTS.md) (evaluation `configs/eval_vessel_v5.yaml`). Errors are
haversine displacement errors in metres on the test split. The mean and median are shown with
95% CIs from a vessel-cluster bootstrap (1000 resamples). The CI is a percentile interval
(ADR 0013). Values are from `reports/results/bootstrap.csv`.

| Model | +10 min mean [95% CI] | +10 min median [95% CI] | +20 min mean [95% CI] | +20 min median [95% CI] | +30 min mean [95% CI] | +30 min median [95% CI] |
|---|---|---|---|---|---|---|
| `stay_still` | 2,899 [2,720, 3,100] | 3,138 [2,989, 3,294] | 5,683 [5,316, 6,081] | 6,189 [5,872, 6,509] | 8,371 [7,840, 8,974] | 9,167 [8,669, 9,658] |
| `cv` | 347 [292, 410] | 96 [90, 104] | 1,048 [897, 1,221] | 335 [307, 371] | 1,963 [1,705, 2,248] | 739 [669, 838] |
| `ctrv` | 446 [382, 523] | 146 [137, 159] | 1,416 [1,257, 1,605] | 566 [523, 622] | 2,631 [2,393, 2,920] | 1,256 [1,160, 1,375] |
| `kalman` | 369 [313, 435] | 110 [103, 119] | 1,084 [930, 1,260] | 367 [338, 408] | 2,009 [1,748, 2,300] | 792 [717, 896] |
| `gru` | 315 [273, 365] | 109 [102, 118] | 921 [822, 1,033] | 346 [320, 381] | 1,684 [1,538, 1,845] | 718 [660, 800] |
| `lstm` | 315 [274, 364] | 107 [99, 115] | 921 [824, 1,031] | 342 [317, 376] | 1,681 [1,536, 1,846] | 708 [651, 784] |
| `transformer` | 318 [275, 367] | 102 [94, 111] | 934 [832, 1,045] | 344 [318, 380] | 1,712 [1,561, 1,879] | 723 [664, 810] |
| `tcn` | 307 [267, 356] | 105 [98, 115] | 900 [806, 1,006] | 350 [323, 385] | 1,662 [1,526, 1,821] | 733 [672, 811] |
| `gru_mdn` (seed 0) | 312 [271, 360] | 107 [99, 116] | 918 [817, 1,029] | 344 [318, 377] | 1,680 [1,533, 1,847] | 712 [652, 790] |
| `ensemble` (3 GRU+MDN seeds) | 306 [266, 352] | 105 [98, 113] | 900 [805, 1,009] | 342 [316, 377] | 1,648 [1,505, 1,800] | 707 [649, 787] |

90% conformal coverage on the test split, at the same horizons (nominal 90%), from
`reports/results/coverage.csv`:

| Model | +10 min | +20 min | +30 min |
|---|---|---|---|
| `cv` | 90.0% | 89.4% | 89.7% |
| `gru` | 90.0% | 90.3% | 89.9% |
| `lstm` | 90.6% | 90.7% | 90.6% |
| `transformer` | 90.2% | 90.8% | 90.6% |
| `tcn` | 89.7% | 89.9% | 90.3% |
| `gru_mdn` (seed 0) | 89.6% | 89.8% | 89.5% |
| `ensemble` | 89.7% | 90.1% | 89.8% |

Test split: 157,924 windows from 417 vessels, covering 1 to 28 March 2024. Calibration split:
108,553 windows from 237 vessels. Train has 800,052 windows from 1,808 vessels, and early
stopping (`val_es`) has 47,085 windows from 106 vessels. The split is by vessel only: a hash of
the MMSI puts each vessel in one split (ADR 0026). No vessel appears in two splits. The earlier
vessel-and-date split (ADR 0008) is kept as an option. See [`docs/data_card.md`](docs/data_card.md).

## Point forecast for the median (ADR 0036)

Values are in metres on the test split. Point-forecast values are from
[`reports/results/point_forecast/summary_test.csv`](reports/results/point_forecast/summary_test.csv).
Paired differences from CV are from
[`reports/results/point_forecast/paired_test.csv`](reports/results/point_forecast/paired_test.csv)
(vessel-cluster bootstrap, 1000 resamples, percentile 95% CI).

| Horizon | CV mean | Point forecast mean | Mean difference [95% CI] | CV median | Point forecast median | Median difference [95% CI] |
|---|---|---|---|---|---|---|
| +10 min | 347 | 302 | -44.9 [-67.4, -26.9] | 96.0 | 92.8 | -3.1 [-4.8, -0.6] |
| +20 min | 1,048 | 896 | -151.5 [-247.5, -75.9] | 335.0 | 319.2 | -15.7 [-26.2, -3.5] |
| +30 min | 1,963 | 1,651 | -311.2 [-499.3, -153.4] | 738.7 | 684.5 | -54.3 [-88.8, -23.5] |

The point forecast was not rescored with the causal anchor (see Limitations).

All four sanity checks in `reports/results/sanity.json` pass. They are: baselines beat stay still;
error grows with the horizon; conformal coverage is within 5 points of nominal; no vessel is
shared between splits. See Limitations below for what the results do not show.

## Hero figure

![Mean displacement error at +10, +20 and +30 minutes for the models in the main evaluation, with 95% bootstrap bands](reports/figures/error_vs_horizon.png)

Mean displacement error at +10, +20 and +30 minutes, with 95% bootstrap bands (made by
`scripts/make_figures.py`; see [`reports/figures/README.md`](reports/figures/README.md)).

A single voyage with every model's forecast is animated in
[`reports/figures/case_voyage.gif`](reports/figures/case_voyage.gif). The full list of figures
is in [`reports/figures/README.md`](reports/figures/README.md).

Interactive views (open the HTML files in a browser; the 3D view loads plotly from a CDN):

- [`reports/maps/cases.html`](reports/maps/cases.html): the case panels on a map.
- [`reports/maps/trajectory_3d.html`](reports/maps/trajectory_3d.html): a 3D space-time view of four cases.
- [`reports/maps/trips.html`](reports/maps/trips.html): an animated map of one busy test period.

## Quickstart (CPU, about 10 seconds on the sample)

Requirements: `uv`, Python 3.11 or later. The project runs on CPU. No GPU and no network
access to the AIS data are needed for this part.

```bash
uv sync                 # installs the locked environment (uv.lock)
make quickstart         # the committed sample, end to end: windows, a 2-epoch GRU, the table
uv run streamlit run app/streamlit_app.py --server.headless true --server.port 8501
```

`make quickstart` runs [`scripts/quickstart.py`](scripts/quickstart.py) on
`data/sample/ais_sample.csv`. It writes the split files to `data/processed/sample/`, trains a
tiny GRU for two epochs into `runs/quickstart/`, and evaluates it with stay still, constant
velocity (CV) and CTRV into `runs/eval_quickstart/`. It prints one table of mean and median
displacement error and 50 % and 90 % coverage, and then the command that starts the app. It
printed this table on 2026-12-14 (the values are for the sample and are not a result):

```
     model horizon  mean err (m)  median err (m)  cov 50%  cov 90%
stay_still  10 min        3244.0          3392.0     0.58      1.0
stay_still  20 min        6525.0          6783.0     0.58      1.0
stay_still  30 min        9834.0         10175.0     0.58      1.0
        cv  10 min         382.0            51.0     0.58      1.0
        cv  20 min         902.0           103.0     0.58      1.0
        cv  30 min        1444.0           198.0     0.58      1.0
      ctrv  10 min         547.0           108.0     0.58      1.0
      ctrv  20 min        1718.0           328.0     0.58      1.0
      ctrv  30 min        2968.0           644.0     0.58      1.0
       gru  10 min         385.0            59.0     0.58      1.0
       gru  20 min         905.0           113.0     0.58      1.0
       gru  30 min        1445.0           196.0     0.58      1.0
```

The sample has three vessels and twelve windows, so every split uses the same windows. The
output says `DEMO ONLY`, and the sanity checks for shared vessels and conformal coverage
fail by design. See [ADR 0033](docs/decisions/0033-quickstart-sample.md).

The app opens at <http://localhost:8501/>. It shows the four baselines and the GRU from
`runs/quickstart/`. No model file is committed, so the GRU appears only after `make quickstart`
has run on your clone. It needs the test set that `make quickstart` writes.

**Tests and checks.** `make test` runs the unit tests, without network access, in about one
minute. The quickstart and demo tests run on the sample.

```bash
make test                          # = uv run pytest -m "not slow"
make lint                          # ruff check and ruff format --check
uv run pre-commit run --all-files  # the pre-commit hooks
```

## Full pipeline

The pipeline needs the DMA archive for March 2024 (28 daily zip files). The download step
is resumable. Commands are listed in the order they run. The vessel-only build
(`configs/data_vessel.yaml`, ADR 0026) gives the build hash `773ce47f2150`, and the
results use that build. The earlier vessel-and-date build (`configs/data.yaml`) gives
`b8df54efb1b3`.

| Step | Command | Time (measured or given) |
|---|---|---|
| 1. Download and ingest the daily archives | `uv run python scripts/download_ais.py --config configs/download.yaml` | Depends on the network. Not timed here. |
| 2. Build the split windows | `uv run python scripts/build_dataset.py --config configs/data_vessel.yaml --period main` | About 5 min after the download (project brief) |
| 3. Fit the Kalman noise terms on train | `uv run python scripts/fit_kalman.py --train data/processed/773ce47f2150/main/train.npz --out runs/kalman/kalman.json` | Not timed here |
| 4. Train each deep model (CPU) | `uv run python scripts/train.py --config configs/models/gru.yaml --data-dir data/processed/773ce47f2150/main --set name=main_gru --set threads=2` | About 8 to 10 min per epoch per model on 2 threads (project brief). A run stops after 5 epochs without improvement in validation ADE, or at 30 epochs. |
| 4b. Other models | Same as step 4 with `configs/models/lstm.yaml` (`name=main_lstm`), `configs/models/transformer.yaml` (`name=main_transformer`), `configs/models/tcn.yaml` and `configs/models/gru_mdn.yaml` | As step 4 |
| 5. Evaluate all models on test | `uv run python scripts/evaluate.py --config configs/eval_vessel_v5.yaml` | Not timed here |
| 6. Write the results tables | `uv run python scripts/make_results_md.py --results reports/results --out reports/RESULTS.md` | Not timed here |
| 6b. Fill the table blocks in the report, slides and RESULTS | `uv run python scripts/make_report_tables.py` | Not timed here; the block markers are in `reports/*.md` (ADR 0044) |
| 7. Make the figures | `OMP_NUM_THREADS=1 uv run python scripts/make_figures.py` (all optional figures; `--no-<name>` skips one) | Not timed here |
| 8. Build the report PDF | `bash scripts/build_report_pdf.sh` (writes `reports/report.pdf`, fails if 1,000,000 bytes or more; ADR 0048) | About 2 s on this machine |
| 9. Build the slides PDF | `CHROME_PATH=/opt/pw-browsers/chromium-1243/chrome-linux64/chrome npx --yes @marp-team/marp-cli@latest reports/slides.md --pdf --allow-local-files -o reports/slides.pdf` (run from the repository root) | About 4 s (measured in this session) |

Notes on the pipeline:

- The converged models behind the results were trained on Modal T4 GPUs. `scripts/modal_train.py`
  runs `scripts/train.py` on a Modal GPU, with checkpoints on a Modal Volume (ADR 0032). Seeds 0,
  1 and 2 were trained for GRU, LSTM, Transformer, TCN and GRU+MDN. The cost is in
  `docs/modal_costs.md`. Step 4 is the CPU route for a short run.
- `configs/eval_vessel_v5.yaml` names the run folders `runs/v_*` that step 4 (or the Modal runs)
  write. Those folders are not committed. The committed tables in `reports/results/` are the
  outputs of that evaluation and of the other configs listed below.
- Other evaluation configs: `configs/eval_vessel_v5_seeds.yaml` (the per-seed results in
  `reports/results/seeds/`), `configs/eval_ablations_v2.yaml` (the v2 ablations in
  `reports/results/ablations_v2/`). The past-only gate is run with `scripts/hybrid_gate.py`, which
  takes the three GRU+MDN seed folders (results in `reports/results/hybrid/`).
- Steps 8 and 9 need these tools: Node.js 22 or later, ImageMagick (`convert`), a Chromium
  binary (set `CHROMIUM` or use the default path in the script), pandoc 3.1 or later, poppler
  (`pdfinfo`), and `npx` for Marp. The measured versions are in `docs/environment.md`.
- Steps 2 and 4 are resumable. A re-run skips finished days, finished periods and finished runs.
- The ablation configs are in `configs/ablations/` and `configs/sweeps/`. The summary is in
  `reports/RESULTS.md` and `reports/results/ablations_v2/`.
- Step 6 overwrites its whole output file, but `reports/RESULTS.md` also holds hand-written
  sections (the median and point-forecast discussion, and the seed and ablation prose) that the
  generator does not produce. Run step 6 to a temporary file and copy only the generated blocks.

## Syllabus mapping

| Module | Topic | Where it is implemented |
|---|---|---|
| Module 2 | L2 regularisation through AdamW weight decay (`1e-4` in the configs) | `src/aistraj/train/loop.py` (optimiser set-up); `configs/models/*.yaml` (`weight_decay`) |
| Module 2 | Dropout | `src/aistraj/models/seq2seq.py` (`dropout`: between the recurrent layers and before the output layer); `src/aistraj/models/transformer.py` (`input_dropout`, and dropout on the attention and feed-forward outputs of the encoder and decoder layers) |
| Module 2 | Early stopping on validation ADE | `src/aistraj/train/loop.py` (`patience`, `bad_epochs`); ADR [0020](docs/decisions/0020-select-metric-val-ade.md) |
| Module 2 | Adam and AdamW | `src/aistraj/train/loop.py` (`torch.optim.AdamW`, with linear warm-up then cosine decay) |
| Module 2 | Initialisation, including the zero-init residual head | `src/aistraj/models/seq2seq.py` (`_init_weights`: the mean rows start at zero, so the untrained model predicts constant velocity); `src/aistraj/models/transformer.py` (`_init_weights`, same rule for the head) |
| Module 3 | Transformer encoder-decoder with an attention map | `src/aistraj/models/transformer.py` (`TransformerForecaster`, `return_attention`); `src/aistraj/viz/figures.py` (`attention_map`); figure `reports/figures/attention_map.png` |
| Module 3 | Transfer learning: cargo and tanker to passenger and HSC, fine-tune against scratch | `src/aistraj/train/loop.py` (`init_from`); `configs/ablations/transfer_pretrain.yaml`, `transfer_finetune.yaml`, `transfer_scratch.yaml`; `configs/eval_transfer.yaml`; ADR [0016](docs/decisions/0016-transfer-learning-experiment.md). Rerun on the vessel-only build `773ce47f2150`, three seeds per arm, passenger and HSC subset: [`reports/results/transfer_v/RESULTS.md`](reports/results/transfer_v/RESULTS.md). At +30 min, fine-tuned 2,570 m (± 72) against scratch 2,576 m (± 30) and CV 3,264 m: no transfer benefit (ADR [0040](docs/decisions/0040-transfer-on-vessel-only-split.md)), and the coverage sanity check fails in that run. The earlier window-split results are superseded ([`reports/results/superseded/transfer/`](reports/results/superseded/transfer/RESULTS.md)). |
| Module 4 | GRU and LSTM seq2seq | `src/aistraj/models/seq2seq.py` (`RNNSeq2Seq`, with `cell="gru"` or `cell="lstm"`); `configs/models/gru.yaml`, `configs/models/lstm.yaml`; ADR [0010](docs/decisions/0010-deep-models.md) |
| Module 4 | Teacher forcing schedule | `src/aistraj/train/loop.py` (`teacher_forcing_ratio`: linear decay from `tf_start` to 0 over `tf_decay_epochs`); `src/aistraj/models/seq2seq.py` (teacher forcing per sample and step). The code default is `tf_start: 0.5`. The model configs set `tf_start: 0.0`, a free-running decoder. The comment in `configs/models/gru.yaml` says teacher forcing hurt with the robust loss (ADR [0021](docs/decisions/0021-robust-mean-loss.md)). |

## Repository layout

| Path | Contents |
|---|---|
| `src/aistraj/` | The package: `data/` (ingest, clean, resample, windows, splits), `models/` (baselines, seq2seq, transformer, heads), `train/` (loop, data, predict), `eval/` (metrics, conformal, bootstrap, run), `viz/` (figures, maps, report) |
| `scripts/` | Entry points: download, build dataset, Kalman fit, train, evaluate, results tables, figures, ablations, sample generator. `scripts/gpu/` holds the GPU path (see `docs/gpu.md`). |
| `configs/` | YAML configs for the data build, download, models, evaluation and ablations |
| `tests/` | pytest tests. Slow tests carry the `slow` marker. |
| `data/sample/` | Tiny committed sample used by the tests. All other data is git-ignored. |
| `app/` | Streamlit demo |
| `reports/` | `report.md` and `report.pdf` (the written report), `slides.md` (Marp deck), `RESULTS.md`, `results/` (CSVs, including `seeds/`, `ablations/`, `ablations_v2/`, `hybrid/`, `transfer_v/` and `transfer_v_fullcalib/`), `figures/` and `maps/` (interactive HTML) |
| `docs/` | `data_card.md`, `environment.md`, `gpu.md`, `escalations.md`, `research/`, `decisions/` (ADRs) |

## Limitations

- **The test is on the same month.** The split is by vessel only (ADR 0026), so the test
  vessels share all 28 days with the training vessels. Most test windows also share a route with
  training: 105,682 of 157,924 (66.9%) have a training window within 1 km and 300 m RMS over six
  track points (`reports/results/route_novelty/route_share.csv`, ADR 0045). The results do not
  test how the models generalise to a later month. A later-month test (VES-4) is in progress and
  is not reported here.
- **The anchor uses a later fix.** At t0 the interpolated anchor uses a fix after t0 in 88.5% of
  windows (`docs/eda/03-split-integrity-leakage.md`). Rescoring the same checkpoints with a causal
  anchor, without retraining, raises the CV median by 3.4, 6.3 and 8.7 m at +10, +20 and +30 min
  (`reports/results/causal_anchor/shift_summary.csv`, ADR 0045). The ensemble's median rises by
  3.6, 6.3 and 8.9 m. Across the six deep models the median rises by +3.2 to +12.9 m and the mean
  by +6.4 to +11.9 m. The point forecast was not rescored, so its +10 min gain of 3.1 m is not
  shown to survive the causal anchor.
- **Median gap on straight tracks.** Straight segments use the future-track label, an analysis
  label only (`reports/results/point_forecast/by_manoeuvre_test.csv`). For the ensemble's mean
  forecast, CV has the lower median on straight segments at all three horizons: 73.2 against 81.2 m
  at +10 min, 218.0 against 242.6 m at +20 min, and 414.5 against 456.2 m at +30 min. For the point
  forecast the straight-track median is within 3 m of CV's: 2.5 m lower at +10 min (95% CI -3.3 to
  -1.1) and not distinguishable from CV at +20 and +30 min. The past-only gate does not close the
  ensemble gap (ADR 0035). See [`reports/RESULTS.md`](reports/RESULTS.md).
- **Windows with a near-zero reported speed.** 323 of 157,924 test windows (0.20%) have a reported
  SOG under 1 kn at the anchor, while the vessel moved faster than 5 kn over the preceding 5
  minutes (`reports/figures/README.md`). These windows are kept in the results.
- **Quality flags are rare.** Six test windows (0.004%) fail the implied-speed check, and none fail
  the SOG check (`reports/results/flags.json`). The unflagged subset moves each mean by at most 1 m
  (`reports/results/summary_unflagged.csv`).
- **Three seeds per model.** The seed spread is small next to the gap to CV, but three seeds give
  no formal test of the differences between the deep models. The ablations use three seeds per arm
  and no intervals.
- **One region and one month.** The data cover the Kattegat and Øresund box in March 2024, for
  Class A vessels only. Results may not hold for other waters, seasons or vessel classes.
  The DMA terms of use have not been read (see `docs/data_card.md`, section 2).
- **CI is blocked by billing.** The GitHub Actions workflow does not run. Lint, format and tests
  are run locally before each merge instead (ADR [0017](docs/decisions/0017-local-checks-while-ci-blocked.md)).

## Documents

- [`reports/RESULTS.md`](reports/RESULTS.md): all result tables, the paired differences from CV,
  coverage, breakdowns by ship group, speed band, manoeuvre and density, the robust summaries, the
  seed, ablation and past-only gate sections, and the sanity checks.
- [`reports/report.md`](reports/report.md): the written report. The PDF build is [`reports/report.pdf`](reports/report.pdf).
- [`reports/slides.md`](reports/slides.md): the presentation deck (Marp).
- [`reports/results/ablations_v2/`](reports/results/ablations_v2/): the final ablations, three seeds per arm (history length, static features, loss). Summary in `reports/RESULTS.md`.
- [`reports/results/superseded/ablations/RESULTS.md`](reports/results/superseded/ablations/RESULTS.md): the earlier ablations at reduced scale (history length, static features, loss, uncertainty method).
- [`reports/results/hybrid/`](reports/results/hybrid/) and [ADR 0035](docs/decisions/0035-past-only-cv-gate.md): the past-only CV gate, a negative result.
- [`reports/results/transfer_v/RESULTS.md`](reports/results/transfer_v/RESULTS.md): transfer learning on the vessel-only build (ADR 0040); the superseded vessel-and-date results are in [`reports/results/superseded/transfer/`](reports/results/superseded/transfer/).
- [`reports/results/traisformer/`](reports/results/traisformer/) and [ADR 0039](docs/decisions/0039-traisformer-adaptation.md): a TrAISformer adaptation on the vessel-only build, one seed, that reached the 30-epoch cap. Its mean is below CV's at all three horizons (330, 978 and 1,807 m against 347, 1,048 and 1,963 m), and its median is above CV's at all three (131, 450 and 946 m against 96.0, 335.0 and 738.7 m).
- [`docs/decisions/`](docs/decisions/README.md): architecture and process decisions. The index lists every ADR.
- [`docs/data_card.md`](docs/data_card.md): data source, processing, splits and counts.
- [`docs/environment.md`](docs/environment.md): measured compute environment and sizing budgets.
