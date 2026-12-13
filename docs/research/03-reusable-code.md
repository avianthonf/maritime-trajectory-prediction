# 03 - Reusable code and libraries (AIS trajectory prediction, PyTorch, CPU)

Date of research: 2026-12-13. Python target: 3.13. Package manager: uv.

## How the facts were gathered (read this first)

- **GitHub API:** `api.github.com` returned HTTP 403 ("GitHub access to this repository is not enabled for this session") for every third-party repo. Repo metadata (stars, last commit, licence) was taken from Firecrawl page scrapes of github.com instead. Those scrapes give stars and the last-commit date, but not a reliable `pushed_at`, `open_issues` or SPDX licence id. Where the licence is not stated, the cell says "not verified".
- **PyPI:** queried via `https://pypi.org/pypi/NAME/json`. Version, `requires_python` and upload date are reliable. The `license` field is often blank or free text; the licence column notes where it was taken from.
- **Python 3.13:** two levels of testing are reported separately.
  - *Real install + import* in a throwaway venv at `/tmp/claude-0/s/757211393584/scratchpad/venvtest/.venv` (Python 3.13.18): pyais 3.3.1, pykalman 0.11.2, pyproj 3.8.0, geographiclib 2.1, haversine 2.9.0, filterpy 2.0.0, scoringrules 0.12.0, omegaconf 2.4.0, zarr 3.4.2, pyarrow 26.0.1, mapie 1.6.0, crepes 0.9.1, properscoring 0.1. All import. `pyproj.CRS.from_epsg(4326)` works.
  - *Dry-run resolve only* (`uv pip install --dry-run`): puncc 0.9.3, trackio 0.47.0, folium 1.0.0, lightning 2.6.6, hydra-core 1.3.8, torch-uncertainty 0.13.0. All resolve on 3.13. Nothing was installed.
  - Not tested: movingpandas, scikit-mobility, traja, aisdb, tensorboard, mlflow, streamlit, gradio, scipy/numpy import (installed as a dependency only), torch (not resolved here).
- Nothing was installed into the project. No git repository was touched.

## Summary table

| # | Candidate | What it does for us | Licence | Maintenance (evidence) | Py3.13 | Weight | Verdict |
|---|---|---|---|---|---|---|---|
| 1a | pyais 3.3.1 | Decodes raw AIS NMEA | MIT | PyPI upload 2026-10-11 | tested OK | small | AVOID (DMA CSVs are already decoded) |
| 1b | MovingPandas 0.23.0 | Trajectory objects on GeoPandas; plotting, stop detection | not verified on PyPI; GitHub active | PyPI 2026-08-09 | not tested (needs geopandas stack) | heavy (geopandas, shapely, folium) | MAYBE (EDA/plots only, not training path) |
| 1c | scikit-mobility 1.3.1 | Mobility analysis (human mobility) | New BSD | PyPI 2022-06-13 | not resolved (pins `<4`, old deps) | very heavy | AVOID |
| 1d | traja | Pandas trajectory analysis | MIT | PyPI 2025-10-23 | not tested | medium | AVOID (pandas-centric, nothing we need) |
| 1e | aisdb 1.7.2 | AIS database + processing | AGPL-3.0 (Snyk) | PyPI 2024-03-09 (latest found); repo activity unconfirmed | not tested (no 3.13 classifier) | heavy, DB | AVOID (AGPL + stale + DB-centric) |
| 1f | TrAISformer (CIA-Oceanix) | Reference PyTorch AIS transformer, minGPT-based | not identified in README ("See LICENSE"; file not read) | last commit 2023-06-18; 211 stars; 15 commits; no releases | not tested | single-file research code | MAYBE (read for ideas; do not copy code) |
| 1g | GeoTrackNet (pycolson, TensorFlow) | Anomaly detector; csv2pkl.py-style preprocessing | not verified | not verified | n/a (TensorFlow) | TF | MAYBE (reference for ROI cropping and trajectory segmentation only) |
| 2a | pyproj 3.8.0 | Lat/lon to local metric frame and back (PROJ) | MIT (upstream; PyPI field blank) | PyPI 2026-09-05; ~1.2k stars | tested OK | medium (bundles PROJ) | REUSE |
| 2b | geographiclib 2.1 | Exact geodesic distance/azimuth for ground-truth metrics | MIT | PyPI 2025-08-21 | tested OK | tiny | REUSE |
| 2c | haversine 2.9.0 | Great-circle distance | MIT | PyPI 2024-11-28 | tested OK | tiny | AVOID as a dependency (5 lines of numpy do it; geographiclib is more exact) |
| 3a | filterpy 2.0.0 | Kalman and other filters, book companion | MIT | PyPI 2026-10-26; ~3.9k stars | tested OK | 13 resolved packages | MAYBE (cross-check only) |
| 3b | pykalman 0.11.2 | Kalman filter with EM fitting | BSD (per licence text) | PyPI 2026-01-31 | tested OK | small | MAYBE (EM fitting not needed; avoid for the baseline) |
| 3c | Hand-written numpy CV Kalman | Baseline, about 50 lines | ours | n/a | n/a | none | REUSE (recommended) |
| 4a | PyTorch (plain) | Models, training loop | BSD-3 | standard | yes | large but required | REUSE (recommended) |
| 4b | Lightning 2.6.6 | Training framework | Apache-2.0 | PyPI 2026-09-10 | dry-run OK (46 packages) | heavy | MAYBE (not recommended for this size) |
| 5a | MAPIE 1.6.0 | Conformal prediction, scikit-learn wrapper | not verified on PyPI (BSD per upstream) | PyPI 2026-10-19 | tested OK | medium | MAYBE (see section 5) |
| 5b | torch-uncertainty 0.13.0 | Uncertainty for deep nets, benchmarks | not verified | PyPI 2026-07-22 | dry-run OK | heavy (torch) | AVOID |
| 5c | crepes 0.9.1 | Conformal predictors incl. normalised regression | BSD (per classifier) | PyPI 2026-06-12 | tested OK | small | MAYBE |
| 5d | puncc 0.9.3 | Conformal regression toolbox | MIT (per classifier) | PyPI 2026-06-23 | dry-run OK | medium | MAYBE (not needed) |
| 5e | properscoring 0.1 | CRPS | Apache | PyPI 2015-11-12 | imports, but SyntaxWarnings | tiny | AVOID (unmaintained; use scoringrules) |
| 5f | scoringrules 0.12.0 | CRPS and other proper scores (numpy/scipy/jax backends) | Apache-2.0 | PyPI 2026-11-08; requires Python >=3.12 | tested OK | small | REUSE |
| 6a | Plain CSV/JSON logs | Metrics per run | ours | n/a | n/a | none | REUSE (recommended) |
| 6b | TensorBoard 2.22.0 | Curves in a browser | Apache-2.0 | PyPI 2026-12-03 | dry-run not run | medium | MAYBE (optional add-on) |
| 6c | trackio 0.47.0 | HF experiment tracking, local dashboard | MIT | PyPI 2026-12-10 (very new) | dry-run OK (28 packages) | medium | MAYBE |
| 6d | MLflow 3.18.1 | Tracking server | Apache-2.0 (per upstream) | PyPI 2026-12-09 | not tested | heavy | AVOID (overkill) |
| 7a | PyYAML + dataclasses | Config | MIT | standard | n/a | tiny | REUSE (recommended) |
| 7b | Hydra 1.3.8 | Config composition, multirun | MIT | PyPI 2026-10-25 | dry-run OK (5 packages) | medium | AVOID (magic we do not need) |
| 7c | OmegaConf 2.4.0 | Typed config, dotlist overrides | BSD | PyPI 2026-10-09 | tested OK | small | MAYBE (only if we want CLI overrides) |
| 8a | numpy `.npz` | Window tensors | BSD-3 | n/a | n/a | none extra | REUSE (windows) |
| 8b | pyarrow 26.0.1 | Parquet for cleaned tracks | Apache-2.0 | PyPI 2026-11-03 | tested OK | medium | REUSE (cleaned tables) |
| 8c | zarr 3.4.2 | Chunked arrays | MIT | PyPI 2026-10-27 | tested OK | medium | AVOID (not needed at our size) |
| 9 | scipy.stats.bootstrap | Bootstrap CIs | BSD-3 | scipy 1.18.1 (PyPI 2026-08-21) | installed; import not separately tested | already a dependency | REUSE |
| 10a | folium 1.0.0 | Maps | MIT | PyPI 2026-11-15 | dry-run OK | small | MAYBE (other researcher covers maps) |
| 10b | Streamlit 1.68.0 | Demo app | Apache-2.0 | PyPI 2026-12-01 | dry-run not run | heavy | AVOID unless the course needs a demo app |
| 10c | Gradio 6.33.0 | Demo UI | Apache-2.0 | PyPI 2026-12-01 | dry-run not run | heavy | AVOID unless the course needs a demo app |

## Section 1: AIS handling

**Key point:** the DMA CSV files are already decoded, so a decoder (pyais) is not needed. The real work is cleaning, sorting, segmenting per MMSI, resampling and windowing. Write that ourselves (around 150 lines of pandas/numpy), using the DMA column schema.

- **pyais** (MIT, 3.3.1, PyPI 2026-10-11, tested on 3.13): good decoder for raw NMEA. Verdict **AVOID** for this project. Optional only if we later need to decode raw messages.
- **MovingPandas** (0.23.0, PyPI 2026-08-09, GitHub active per scrape): built on GeoPandas and Shapely. Good for exploratory plots, stop detection and generalisation, but pulls the whole geo stack into the environment. Verdict **MAYBE**: use only for EDA figures in the report, not in the training pipeline.
- **scikit-mobility** (1.3.1, last PyPI release 2022-06-13): stale, heavy, aimed at human mobility. Verdict **AVOID**.
- **traja** (25.0.1, MIT, PyPI 2025-10-23): pandas-based animal-trajectory tools. Nothing we need. Verdict **AVOID**.
- **aisdb** (1.7.2, PyPI 2024-03-09; AGPL-3.0 per Snyk): database-centric AIS system. Licence is copyleft and the latest release found is about 2.5 years old. Verdict **AVOID**.
- **TrAISformer** (github.com/CIA-Oceanix/TrAISformer): 211 stars, 66 forks, 15 commits, last commit 2023-06-18, no tagged releases. The README says the transformer part is adapted from karpathy/minGPT and that the data are DMA data, with the preprocessing referenced to the GeoTrackNet `csv2pkl.py`. The README does not name the licence ("See LICENSE"), and I did not read the LICENSE file. Verdict **MAYBE**: good reference for the tokenisation / window design of a trajectory transformer and for the DMA column format (it uses `[lat, lon, sog, cog, unix_timestamp, mmsi]`). Do not copy code without first reading its LICENSE and attributing minGPT.
- **GeoTrackNet** (github.com/pycolson/GeoTrackNet, TensorFlow): the official source for the DMA-style `csv2pkl.py` preprocessing that TrAISformer points to. I found it through search snippets only; I did not read the file. Verdict **MAYBE**: read its ROI-cropping and per-MMSI segmentation logic as a reference; re-implement in pandas. Do not use the TensorFlow code.

## Section 2: Geodesy and projections

Recommended approach for the local metric frame (no code reuse needed, but use pyproj for the projection itself):

1. For each track (or each window), set the origin at the first fix (or the window's last observed fix): `lat0, lon0`.
2. Build a CRS string such as `+proj=aeqd +lat_0=<lat0> +lon_0=<lon0> +datum=WGS84 +units=m`.
3. Use `pyproj.Transformer.from_crs("EPSG:4326", aeqd_crs, always_xy=True)` to get x/y in metres (x east, y north), and the inverse transformer to map predictions back to lat/lon.
4. Azimuthal equidistant preserves distance from the centre exactly and is accurate to well under 1% within roughly 100 km of the origin, which covers the Danish waters case. A local ENU frame built on the same origin is an alternative (pymap3d was not evaluated).
5. Use geographiclib (`Geodesic.WGS84.Inverse`) for ground-truth error in metres when evaluating lat/lon outputs, so that the reported errors do not depend on the projection.

- **pyproj 3.8.0** (PyPI 2026-09-05, Python >=3.12, tested on 3.13, about 1.2k stars): verdict **REUSE**.
- **geographiclib 2.1** (MIT, 2025-08-21, tested): verdict **REUSE** for evaluation.
- **haversine 2.9.0** (MIT, tested): verdict **AVOID** as a dependency. The formula is trivial, and geographiclib already gives the exact geodesic.

## Section 3: Kalman filtering

- **filterpy 2.0.0** (MIT, PyPI 2026-10-26, about 3.9k stars, tested): actively released and widely used. Useful as an independent reference to check our own numbers. Verdict **MAYBE** (validation only).
- **pykalman 0.11.2** (BSD, PyPI 2026-01-31, tested): its strength is EM parameter fitting, which we do not need for a fixed constant-velocity model. Verdict **MAYBE** (not for the baseline).
- **Recommendation: hand-write a constant-velocity Kalman filter in numpy** (state `[x, y, vx, vy]` in local metres, about 50 lines, with process noise tied to the time gap between fixes). It is transparent for the report, has no dependency, and the baseline is exactly what the coursework asks for. Cross-check one trajectory against filterpy in a unit test.

## Section 4: Training framework

**Recommendation: plain PyTorch.** Reasons:

- The project is small (a GRU/LSTM seq2seq, a Transformer, two baselines, CPU only). A roughly 150-line training loop with a seed, early stopping and CSV logging is easy to explain in a report.
- Lightning 2.6.6 (Apache-2.0, tested resolve on 3.13 with 46 packages) adds abstractions (`LightningModule`, Trainer, callbacks) that the marker must learn and that give nothing on CPU at this scale. Verdict **MAYBE**, not recommended.

## Section 5: Uncertainty

What we need: calibrated +10/+20/+30 min uncertainty in lat/lon (or local x/y), ideally as a 2-D region, plus a proper scoring rule.

- **MAPIE 1.6.0** (tested on 3.13): conformal prediction wrapper for scikit-learn-style estimators. The docs I could fetch describe regression intervals in general terms only. I could **not** confirm that it supports multi-output (2-D) targets, and a 2022 paper describes it as single-output regression. Verdict **MAYBE**: it fits if we use one model per coordinate, but that is not a 2-D region. We do not need it.
- **torch-uncertainty 0.13.0** (dry-run OK): research benchmark toolkit with many deep-ensemble / Bayesian methods; heavy and more than we need. Verdict **AVOID**.
- **crepes 0.9.1** (tested on 3.13): conformal predictors with normalised (sigma-scaled) regression intervals. Good fit for the Mahalanobis-normalised idea, but 1-D intervals per call. Verdict **MAYBE**.
- **puncc 0.9.3** (dry-run OK): general conformal toolbox. Not needed. Verdict **MAYBE** (not recommended).
- **properscoring 0.1** (2015, tested): imports but emits SyntaxWarnings (`\i` escape sequences) under 3.13. Verdict **AVOID** (unmaintained).
- **scoringrules 0.12.0** (Apache-2.0, PyPI 2026-11-08, requires Python >=3.12, tested): maintained CRPS and proper scores. Verdict **REUSE** for CRPS.

**Recommended approach (hand-write, about 20 lines):**
1. Fit the point model on a training split. Compute residuals on a calibration split as `r = y - yhat` in local metres.
2. Normalise by a predicted scale (or a fixed per-horizon covariance estimated on calibration data): `s = Sigma^(-1/2) r`, with Mahalanobis distance `d = ||s||`.
3. Split conformal: take the `ceil((n+1)(1-alpha))/n` empirical quantile `q` of `d`. The region is the ellipse `{ z : (z - yhat)^T Sigma^{-1} (z - yhat) <= q^2 }`.
4. Report coverage on the test split (target 90%), and average region area per horizon.
5. Score the sampled or Gaussian predictive distribution with scoringrules (CRPS) and report it alongside the Mahalanobis coverage.

This needs no uncertainty library at all, and works the same for GRU, LSTM and Transformer outputs.

## Section 6: Experiment tracking

**Recommendation: plain CSV and JSON per run** (`runs/<name>/metrics.csv`, `config.json`, `git`-free seeds and library versions in the JSON). Load them with pandas for report tables and plots with matplotlib. No server needed, no extra dependency.

- TensorBoard 2.22.0 (Apache-2.0, PyPI 2026-12-03): optional add-on if the team wants live curves; not dry-run tested here.
- trackio 0.47.0 (MIT, PyPI 2026-12-10, dry-run OK): new Hugging Face tracker with a local dashboard. Interesting, but very new; verdict **MAYBE**.
- MLflow 3.18.1: server-based and heavy for a coursework project. Verdict **AVOID**.

## Section 7: Config

**Recommendation: YAML files loaded into dataclasses** (PyYAML, MIT). Each run dumps its resolved config to JSON for reproducibility.

- Hydra 1.3.8 (MIT, dry-run OK): multirun and composition features we do not need; it also changes the working directory by default. Verdict **AVOID**.
- OmegaConf 2.4.0 (BSD, tested): good if we want `--key=value` overrides from the command line. Verdict **MAYBE**.

## Section 8: Data storage

- **Window tensors: `.npz` (numpy).** Zero extra dependency, memory-mapping is simple, and the arrays are small (tens of thousands of windows at most). Verdict **REUSE**.
- **Cleaned track tables: parquet via pyarrow 26.0.1** (Apache-2.0, PyPI 2026-11-03, tested). Verdict **REUSE** for intermediate tables.
- **zarr 3.4.2** (MIT, tested): designed for chunked large arrays; overkill at our size. Verdict **AVOID**.

## Section 9: Statistical testing

- **scipy.stats.bootstrap** (scipy 1.18.1, BSD-3, requires Python >=3.12, already a dependency): use for bootstrap CIs over test trajectories (resample vessels, not windows, to respect dependence). Verdict **REUSE**.

## Section 10: Visualisation and demo (brief)

- **folium 1.0.0** (MIT, dry-run OK): interactive maps. The other researcher covers maps; verdict **MAYBE**.
- **Streamlit 1.68.0** and **Gradio 6.33.0** (Apache-2.0, both on PyPI with 3.13 support): heavy for a course demo. Verdict **AVOID** unless a live demo is a deliverable.
- For report figures use matplotlib (already a dependency of most tools).

## Recommended dependency list

| Package | Purpose | Licence |
|---|---|---|
| numpy | arrays, hand-written Kalman, conformal maths | BSD-3-Clause |
| scipy | bootstrap CIs (`scipy.stats.bootstrap`), quantiles | BSD-3-Clause |
| pandas | cleaning DMA CSVs, per-MMSI grouping, resampling | BSD-3-Clause |
| torch (CPU wheel) | GRU/LSTM seq2seq, Transformer, training loop | BSD-3-Clause |
| pyproj | lat/lon to local azimuthal-equidistant metres and back | MIT |
| geographiclib | exact geodesic distance/azimuth for evaluation | MIT |
| scoringrules | CRPS and proper scores | Apache-2.0 |
| pyarrow | parquet for cleaned tracks | Apache-2.0 |
| PyYAML | YAML config, loaded into dataclasses | MIT |
| matplotlib | report figures | Matplotlib licence (PSF-based, BSD-compatible) |
| pytest | unit tests (projection round trip, Kalman cross-check) | MIT |
| **Optional** | | |
| filterpy | cross-check of the hand-written Kalman filter (tests only) | MIT |
| omegaconf | command-line config overrides, only if wanted | BSD-3-Clause |
| tensorboard | optional training curves | Apache-2.0 |
| folium | optional maps (coordinate with the maps researcher) | MIT |
| mapie | optional, only if a per-coordinate conformal baseline is wanted (multi-output not confirmed) | BSD-3-Clause (upstream; not verified on PyPI this session) |

Not recommended: pyais, MovingPandas (unless EDA), scikit-mobility, traja, aisdb, haversine, properscoring, torch-uncertainty, puncc, Lightning, Hydra, MLflow, zarr, Streamlit, Gradio.

## Attribution we must include

We recommend **no code reuse** from any AIS repo. Everything above is either a library we install (cite it in the report's references) or code we write ourselves. Items that would require attribution if we copied any code:

- **TrAISformer (CIA-Oceanix):** if any file or function is copied or adapted, keep its licence notice (the LICENSE file was not read, so confirm first). Its transformer is adapted from **minGPT** (Andrej Karpathy, MIT licence), so minGPT's MIT notice must also be kept for any copied transformer code.
- **GeoTrackNet (pycolson):** if preprocessing logic is re-implemented closely, cite the GeoTrackNet paper and repo; confirm its licence first (not verified).
- **Papers to cite regardless:** TrAISformer (arXiv:2109.03958), GeoTrackNet (arXiv:2008.05443), the DMA AIS data source (dma.dk).

## What I could not verify

- GitHub-side metadata for all third-party repos (the API returned 403 for unattached repos): exact `pushed_at`, open-issue counts and SPDX ids. I used scraped star counts and last-commit dates. Pushed dates for MovingPandas, filterpy, pyproj and MAPIE were not extracted.
- Licences of MovingPandas, TrAISformer (LICENSE not read), GeoTrackNet, MAPIE (PyPI field blank), torch-uncertainty, aisdb's PyPI field (AGPL taken from Snyk).
- MAPIE multi-output (2-D) support: not found in the docs I could fetch. Treat as unsupported until checked in its source.
- Whether crepes supports multi-output normalised regions: not checked beyond the package classifiers.
- Python 3.13 for movingpandas, scikit-mobility, traja, aisdb, tensorboard, mlflow, streamlit, gradio, and for a torch install (torch was not resolved here; it is expected to support 3.13 with the CPU wheel, but this was not tested).
- Whether GeoTrackNet's `csv2pkl.py` and TrAISformer's preprocessing match the DMA CSV schema of our files (both were reviewed from search snippets and the README only; the scripts themselves were not read).
- Repository activity after the last commit dates seen on the pages.
