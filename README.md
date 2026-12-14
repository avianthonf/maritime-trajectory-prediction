# Vessel trajectory prediction from AIS data

Deep Learning course project (PAAML506, VIT MSc AI/ML), problem P02. The project forecasts
where a ship will be 10, 20 and 30 minutes ahead, from Danish Maritime Authority (DMA) AIS
data.

## Summary

The project forecasts vessel positions 10, 20 and 30 minutes ahead. The data are one month
of Class A AIS position reports (March 2024) from a box south of Denmark, covering the
Kattegat and the Øresund (lat 55.0 to 58.0 N, lon 10.3 to 13.0 E). Three deep sequence
models are compared: a GRU encoder-decoder, an LSTM encoder-decoder and a non-autoregressive
Transformer. They are compared with four simple references: stay still, constant velocity
(CV), constant turn rate (CTRV) and a Kalman filter. Split conformal calibration turns each
model's forecast into 50% and 90% regions. On the test split, the three deep models have a
lower mean error than CV at all three horizons (paired 95% CIs exclude zero). Their 90%
regions cover 88.7% to 90.6% of test windows. CV covers 84.0% to 86.0%.

## Headline results

Source: [`reports/RESULTS.md`](reports/RESULTS.md). Errors are haversine displacement errors in
metres on the test split. The mean is shown with its 95% CI from a vessel-cluster bootstrap
(1000 resamples). The CI is a percentile interval (ADR 0013).

| Model | +10 min mean [95% CI] | +10 min median [95% CI] | +20 min mean [95% CI] | +20 min median [95% CI] | +30 min mean [95% CI] | +30 min median [95% CI] |
|---|---|---|---|---|---|---|
| `stay_still` | 2,648 [2,397, 2,911] | 2,915 [2,511, 3,202] | 5,153 [4,643, 5,695] | 5,618 [4,706, 6,318] | 7,522 [6,716, 8,381] | 8,196 [6,847, 9,375] |
| `cv` | 418 [323, 523] | 101 [86, 125] | 1,252 [973, 1,569] | 370 [304, 499] | 2,262 [1,812, 2,784] | 820 [652, 1,103] |
| `ctrv` | 519 [409, 643] | 153 [131, 189] | 1,562 [1,298, 1,875] | 604 [504, 786] | 2,723 [2,354, 3,124] | 1,294 [1,090, 1,579] |
| `kalman` | 444 [345, 556] | 120 [104, 148] | 1,289 [1,005, 1,612] | 415 [340, 546] | 2,305 [1,853, 2,836] | 884 [718, 1,157] |
| `gru` | 350 [283, 421] | 114 [99, 138] | 932 [800, 1,067] | 366 [316, 431] | 1,602 [1,425, 1,781] | 724 [637, 816] |
| `lstm` | 345 [283, 411] | 115 [99, 137] | 931 [799, 1,065] | 365 [319, 424] | 1,589 [1,412, 1,766] | 706 [628, 798] |
| `transformer` | 354 [288, 422] | 113 [95, 140] | 946 [818, 1,081] | 366 [314, 434] | 1,615 [1,441, 1,803] | 716 [625, 808] |

90% conformal coverage on the test split, at the same horizons (nominal 90%):

| Model | +10 min | +20 min | +30 min |
|---|---|---|---|
| `cv` | 84.5% | 84.0% | 86.0% |
| `gru` | 88.7% | 89.3% | 90.1% |
| `lstm` | 89.2% | 89.3% | 90.3% |
| `transformer` | 88.8% | 89.5% | 90.6% |

Test split: 37,099 windows from 175 vessels, dated 2024-03-23 to 2024-03-28. Calibration split:
15,558 windows from 78 vessels, dated 2024-03-19 to 2024-03-22. Splits are by vessel (a hash
of the MMSI) and by date. No vessel appears in two splits. See
[`docs/data_card.md`](docs/data_card.md) and ADR 0008.

Not every sanity check in `reports/RESULTS.md` passes. The conformal coverage check (within
5 points of nominal) fails for CV, CTRV and the Kalman filter. See Limitations below.

## Hero figure

![Mean displacement error at +10, +20 and +30 minutes for all seven models, with 95% bootstrap bands](reports/figures/error_vs_horizon.png)

Mean displacement error at +10, +20 and +30 minutes for all seven models, with 95% bootstrap
bands (made by `scripts/make_figures.py`).

A single voyage with every model's forecast is animated in
[`reports/figures/case_voyage.gif`](reports/figures/case_voyage.gif). The full list of figures
is in [`reports/figures/README.md`](reports/figures/README.md).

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
is resumable. Commands are listed in the order they run. Replace `<hash>` with the config hash
of the data build. The committed configs give `b8df54efb1b3`.

| Step | Command | Time (measured or given) |
|---|---|---|
| 1. Download and ingest the daily archives | `uv run python scripts/download_ais.py --config configs/download.yaml` | Depends on the network. Not timed here. |
| 2. Build the split windows | `uv run python scripts/build_dataset.py --period main` | About 5 min after the download (project brief) |
| 3. Fit the Kalman noise terms on train | `uv run python scripts/fit_kalman.py --train data/processed/<hash>/main/train.npz --out runs/kalman/kalman.json` | Not timed here |
| 4. Train each deep model | `uv run python scripts/train.py --config configs/models/gru.yaml --data-dir data/processed/<hash>/main --set name=main_gru --set threads=2` | About 8 to 10 min per epoch per model on 2 threads (project brief). A run stops after 5 epochs without improvement in validation ADE, or at 30 epochs. |
| 4b. Other models | Same as step 4 with `configs/models/lstm.yaml` (`name=main_lstm`) and `configs/models/transformer.yaml` (`name=main_transformer`) | As step 4 |
| 5. Evaluate all models on test | `uv run python scripts/evaluate.py --config configs/eval.yaml --set data_dir=data/processed/<hash>/main` | About 28 min (project brief) |
| 6. Write the results tables | `uv run python scripts/make_results_md.py --results reports/results --out reports/RESULTS.md` | Not timed here |
| 7. Make the figures | `OMP_NUM_THREADS=1 uv run python scripts/make_figures.py --results reports/results --runs runs --data-dir data/processed/<hash>/main --out reports/figures --no-map` | Not timed here |

Notes on the pipeline:

- `configs/eval.yaml` lists only the four baselines. The three deep-model entries are
  commented out in that file. Enable them, with `run_dir` set to `runs/main_gru`,
  `runs/main_lstm` and `runs/main_transformer`, before step 5.
- The committed tables in `reports/results/` are a copy of the main evaluation run
  (`runs/eval_main_v2`, not committed). `make_figures.py` reads the run folder because the
  case figures also need the per-window errors, which are too large to commit.
- Steps 2 and 4 are resumable. A re-run skips finished days, finished periods and finished runs.
- Run-by-run results for the ablations (`configs/ablations/`) are produced by
  `scripts/run_ablations.py`. They are not in `reports/RESULTS.md`.

### Demo app

```bash
uv run streamlit run app/streamlit_app.py --server.headless true --server.port 8599
```

Open <http://localhost:8599/>. The app needs a processed `test.npz`, from step 2, or the
quickstart sample from `make quickstart`. It shows the quickstart GRU in `runs/quickstart/` by
default. Set `AISTRAJ_RUNS` to an empty string for the four baselines only. See
[`app/README.md`](app/README.md) for the environment variables.

## Syllabus mapping

| Module | Topic | Where it is implemented |
|---|---|---|
| Module 2 | L2 regularisation through AdamW weight decay (`1e-4` in the configs) | `src/aistraj/train/loop.py` (optimiser set-up); `configs/models/*.yaml` (`weight_decay`) |
| Module 2 | Dropout | `src/aistraj/models/seq2seq.py` (`dropout`: between the recurrent layers and before the output layer); `src/aistraj/models/transformer.py` (`input_dropout`, and dropout on the attention and feed-forward outputs of the encoder and decoder layers) |
| Module 2 | Early stopping on validation ADE | `src/aistraj/train/loop.py` (`patience`, `bad_epochs`); ADR [0020](docs/decisions/0020-select-metric-val-ade.md) |
| Module 2 | Adam and AdamW | `src/aistraj/train/loop.py` (`torch.optim.AdamW`, with linear warm-up then cosine decay) |
| Module 2 | Initialisation, including the zero-init residual head | `src/aistraj/models/seq2seq.py` (`_init_weights`: the mean rows start at zero, so the untrained model predicts constant velocity); `src/aistraj/models/transformer.py` (`_init_weights`, same rule for the head) |
| Module 3 | Transformer encoder-decoder with an attention map | `src/aistraj/models/transformer.py` (`TransformerForecaster`, `return_attention`); `src/aistraj/viz/figures.py` (`attention_map`); figure `reports/figures/attention_map.png` |
| Module 3 | Transfer learning: cargo and tanker to passenger and HSC, fine-tune against scratch | `src/aistraj/train/loop.py` (`init_from`); `configs/ablations/transfer_pretrain.yaml`, `transfer_finetune.yaml`, `transfer_scratch.yaml`; `configs/eval_transfer.yaml`; ADR [0016](docs/decisions/0016-transfer-learning-experiment.md). Results: [`reports/results/transfer/RESULTS.md`](reports/results/transfer/RESULTS.md) (fine-tuned 2,886 m vs scratch 3,231 m vs CV 4,515 m mean error at +30 min, 8 passenger test vessels). |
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
| `reports/` | `report.md` and `report.pdf` (the written report), `slides.md` (Marp deck), `RESULTS.md`, `results/` (CSVs, including `ablations/` and `transfer/`) and `figures/` |
| `docs/` | `data_card.md`, `environment.md`, `gpu.md`, `escalations.md`, `research/`, `decisions/` (ADRs) |

## Limitations

- **Conformal coverage on CV, CTRV and the Kalman filter is off by more than 5 points.** The
  90% coverage of CV is 84.0% to 86.0%. The sanity check's maximum deviation is 6.00 points
  for CV, 5.36 for CTRV and 5.48 for the Kalman filter. The deep models stay within 3.5 points.
  The cause is a shift between the calibration days (2024-03-19 to 03-22) and the test
  days (2024-03-23 to 03-28): the mean CV error at +10 min is about 283 m on the calibration
  split and 418 m on the test split, so thresholds fitted on calibration are too tight on test.
- **0.4% of test windows have a reported speed near zero while the vessel was moving.**
  148 of 37,099 test windows have a reported SOG under 1 kn at the anchor, while the vessel moved
  faster than 5 kn over the preceding 5 minutes (`reports/figures/README.md`). These windows
  are kept in the results. Their effect on the error figures has not been separated out.
- **Short, CPU-only training.** The GRU and LSTM trained for 5 epochs and the Transformer for 4
  (from each run's `metrics.csv`). Longer training may change the deep-model results.
- **One region and one month.** The data cover the Kattegat and Øresund box in March 2024, for
  Class A vessels only. Results may not hold for other waters, seasons or vessel classes.
  The DMA terms of use have not been read (see `docs/data_card.md`, section 2).
- **CI is blocked by billing.** The GitHub Actions workflow does not run. Lint, format and tests
  are run locally before each merge instead (ADR [0017](docs/decisions/0017-local-checks-while-ci-blocked.md)).

## Documents

- [`reports/RESULTS.md`](reports/RESULTS.md): all result tables, the paired differences from CV,
  coverage, breakdowns by ship group, speed band and manoeuvre, and the sanity checks.
- [`reports/report.md`](reports/report.md): the written report. The PDF build is [`reports/report.pdf`](reports/report.pdf).
- [`reports/slides.md`](reports/slides.md): the presentation deck (Marp).
- [`reports/results/ablations/RESULTS.md`](reports/results/ablations/RESULTS.md): ablation results (history length, static features, loss, uncertainty method).
- [`reports/results/transfer/RESULTS.md`](reports/results/transfer/RESULTS.md): transfer learning results.
- [`docs/decisions/`](docs/decisions/README.md): architecture and process decisions (ADRs 0001 to 0025).
- [`docs/data_card.md`](docs/data_card.md): data source, processing, splits and counts.
- [`docs/environment.md`](docs/environment.md): measured compute environment and sizing budgets.
