# 06. Phase 2 literature check and reuse options

Status: research note. Access date for every source: 2026-12-14. Method: each source below was
opened with a fetch tool and read through a summarising model, so quotes are the fetched text as
returned, not a raw copy. Search snippets were not used as sources. Where a fetch failed, the
entry says so.

Prior notes read first: [SUMMARY](SUMMARY.md), [02 prior work](02-prior-work.md),
[03 reusable code](03-reusable-code.md). The related-work section of [reports/report.md](../../reports/report.md)
already cites EnvShip, the physics-informed Arctic paper and the leakage paper, so they are not repeated as new items.

## A. Papers

### A1. Probabilistic Transformer forecasting on AIS (arXiv 2610.13557)

- Title: "Probabilistic Ship Trajectory Forecasting using Transformer Models on AIS Data". Author: Frederik E. T. Schöller (single author). Submitted 9 Oct 2026. No venue stated.
- Source: <https://arxiv.org/abs/2610.13557> (opened, resolves).
- Method: Transformer and Performer models; nearby traffic encoded as kernel-density heat maps and processed by a CNN; quantile loss for intervals.
- Numbers: none on the abstract page. No dataset, horizon or metric given.
- Quote: "The proposed model architectures are shown to greatly outperform previous work." No quantitative support on the page.
- Problems: the page says "Manuscript written in 2021" against a 2026 submission date.
- Use in our report: **do not cite** for results (no numbers, unverifiable claim, date conflict). Mention only if we list all probabilistic Transformers, with the caveat.

### A2. Multi-vessel interaction-aware prediction (arXiv 2509.01836)

- Title: "Multi-vessel Interaction-Aware Trajectory Prediction and Collision Risk Assessment". Authors: Md Mahbub Alam, Jose F. Rodrigues-Jr, Gabriel Spadon. Submitted 1 Sep 2025. No venue on the page.
- Source: <https://arxiv.org/abs/2509.01836> (opened, resolves).
- Method: transformer that finds neighbour vessels, predicts their paths jointly, and simulates interaction to estimate collision risk.
- Numbers: none on the abstract page. The 02 note quotes ADE values from Table II of the full text (1321 m at 1 h for LSTM-Attn). I did not re-check that table here.
- Quote: "the model demonstrates superior forecasting capabilities beyond traditional single-vessel displacement errors".
- Use in our report: **cite in related work** as interaction-aware work on a different region (Gulf of St Lawrence, tankers, 1 h). Do not use it as a baseline number until the table is checked.

### A3. NaviAIS and NaviLane lane priors (arXiv 2607.18887)

- Title: "NaviAIS: A Scenario-Level Vessel Trajectory Prediction Dataset with Vectorized Lane Priors and the NaviLane Forecasting Framework". Authors: Yuan Gui, Hongchen Luo, Liqi Qu, Longyue Fu, Jiao Wang. Submitted 21 Jul 2026, cs.AI. No venue stated.
- Source: <https://arxiv.org/abs/2607.18887> (opened, resolves).
- Method: hierarchical framework that encodes trajectories and map data, proposes multimodal paths from macro-actions, and ranks them by risk and feasibility.
- Numbers: none on the abstract page.
- Quote: "NaviLane outperforms representative baselines in both single-modal and multimodal settings".
- Use in our report: **cite in related work** as a map-prior dataset. Note that it is multimodal and uses lane maps, which we do not use. Not a baseline.

### A4. M3-Former (arXiv 2609.10559)

- Title: "M3-Former: Multimodal Transformer with Mixture-of-Experts for Long-Term Vessel Trajectory Prediction". Authors: Wenzhe Jin, Haina Tang. Categories cs.LG, cs.CV. No venue.
- Source: <https://arxiv.org/abs/2609.10559> (opened, resolves).
- Method: LLM-encoded static attributes fused with dynamic features; dual-granularity mixture-of-experts; steering-weighted cross-entropy.
- Data and metrics: a Danish AIS dataset; horizons 1 to 4 h; ADE and FDE. On the 4 h task ADE and FDE fall by 4.4% and 5.1% against the strongest baseline. No absolute values on the page.
- Date conflict: the page gives 2 Aug 2026 as v1, while the ID 2609 suggests September 2026. Flagged, not resolved.
- Use in our report: **cite as limitation or related work** only. Horizons are far longer than ours, and the gains are relative with no absolute numbers.

### A5. STGDPM graph diffusion (arXiv 2503.08065)

- Title: "STGDPM: Vessel Trajectory Prediction with Spatio-Temporal Graph Diffusion Probabilistic Model". Authors: Jin Wenzhe, Tang Haina, Zhang Xudong. Submitted 11 Mar 2025. Journal reference: DASFAA 2025, LNCS vol. 15987, pp. 571-586 (2026).
- Source: <https://arxiv.org/abs/2503.08065> (opened, resolves).
- Method: vessel interactions as dynamic graphs; diffusion model that reverses motion uncertainty.
- Numbers: none on the abstract page. Dataset named only as "real Automatic Identification System (AIS) data".
- Quote: "Extensive experiments on real Automatic Identification System (AIS) data validate the superiority of our approach."
- Use in our report: **cite in related work** as a peer-reviewed diffusion and graph method. Its numbers were not extracted, so do not compare against them.

### A6. Leakage-aware evaluation (arXiv 2609.25827)

- Title: "Protocol before progress: Leakage-aware evaluation of AIS-based vessel trajectory prediction". Authors: Zobeir Raisi, Vali Mohammad Nazarzehi Had. Submitted 22 Sep 2026, v2 28 Nov 2026. Accepted manuscript in *Results in Engineering* 32 (2026), article 114381, per the page.
- Source: <https://arxiv.org/abs/2609.25827> (opened, resolves).
- Data: one month each of Danish and US Gulf Coast AIS. Horizon: one hour.
- Numbers (abstract): best-of-16 oracle lowers TrAISformer error by a factor of 2.1 to 3.2, and about three fifths of that is also obtained by a noise-perturbed constant-velocity predictor. Vessel sharing lowers one-hour error for absolute-position models by 23 to 30%. Region hold-outs give absolute-position models 5 to 8 times the constant-velocity error.
- Quote: "Errors measured with shared vessels or an oracle decoder therefore overstate the accuracy".
- Use in our report: **cite in the evaluation section and the limitations.** This is the strongest source for our protocol. Full text was not read, so the split definitions are from the abstract only.

### A7. TrAISformer (arXiv 2109.03958; code CIA-Oceanix/TrAISformer)

- Title: "TrAISformer – A Transformer Network with Sparse Augmented Data Representation and Cross Entropy Loss for AIS-based Vessel Trajectory Prediction". Authors: Duong Nguyen, Ronan Fablet. Versions: v1 8 Sep 2021, v2 5 Jan 2023, v3 14 May 2023, v4 3 Jan 2024. Related DOI 10.1109/ACCESS.2024.3349957 (prefix suggests IEEE Access; the page does not state it).
- Sources: <https://arxiv.org/abs/2109.03958> (opened); <https://arxiv.org/html/2109.03958v4> (opened, text read in two parts); <https://github.com/CIA-Oceanix/TrAISformer> (opened).
- The abstract page does not name DMA. The HTML does: "We tested TrAISformer on a public AIS dataset provided by the Danish Maritime Authority (DMA)", cargo and tanker vessels, 1 Jan to 31 Mar 2019, ROI (55.5, 10.3) to (58.0, 13.0).
- Best-of-N: "we sampled NN predictions for each target trajectory and reported the best result", with N = 16. So Table I values are best-of-16.
- Table I (nmi): 1 h 0.48, 2 h 0.94, 3 h 1.64.
- Abstract: "an average prediction performance below 10 nautical miles up to ~10 hours".
- Code: the GitHub page names no licence in text; it says "See `LICENSE`". The 02 note reports CeCILL-C from the local LICENSE file, which I did not re-check here.
- Use in our report: **cite in related work and in the data section** (DMA source, ROI). Always state best-of-16 next to its numbers. Cite the leakage paper beside it.

### A8. GeoTrackNet (arXiv 1912.00682; required citation)

- Title: "GeoTrackNet – A Maritime Anomaly Detector using Probabilistic Neural Network Representation of AIS Tracks and A Contrario Detection". Authors: Duong Nguyen, Rodolphe Vadaine, Guillaume Hajduch, René Garello, Ronan Fablet. Submitted 2 Dec 2019; v5 8 Feb 2021. Venue: IEEE Transactions on Intelligent Transportation Systems (DOI 10.1109/TITS.2021.3055614, per the page).
- Source: <https://arxiv.org/abs/1912.00682> (opened, resolves).
- Method: neural probabilistic representation of AIS tracks plus an a contrario detector.
- Data: more than 4.2 million AIS messages. The page gives no prediction numbers.
- Quote: "Our model exploits state-of-the-art neural network schemes to learn a probabilistic representation of AIS tracks".
- Use in our report: **cite in related work** (mandatory per the audit). Its 0.72/1.59/2.67 nmi values are only known from TrAISformer's Table I. Do not quote them as GeoTrackNet's own results.

### A9. Survey (arXiv 2505.07374; required survey)

- Title: "AIS Data-Driven Maritime Monitoring Based on Transformer: A Comprehensive Review". Authors: Zhiye Xie, Enmei Tu, Xianping Fu, Guoliang Yuan, Yi Han. Submitted 12 May 2025. Venue: IJCNN 2025 (per the page).
- Source: <https://arxiv.org/abs/2505.07374> (opened, resolves).
- Quote: "The focus is on Transformer-based trajectory prediction methods, behavior detection, and prediction techniques."
- Use in our report: **cite in related work** as the survey. It is Transformer-focused, so pair it with an older survey. Li et al. (2023, Transportation Research Part E) is in the 02 note but was not fetched here.

## B. Libraries

Versions and dates are from the PyPI pages opened on 2026-12-14 unless stated.

### B1. MovingPandas

- Licence: BSD-3-Clause (PyPI). Latest 0.23.0, released 9 Aug 2026. Requires Python >=3.9. Source: <https://pypi.org/project/movingpandas/> (opened). Repo: <https://github.com/movingpandas/movingpandas> (opened; BSD-3 label; no release shown).
- Purpose: "a Python library for movement data exploration and analysis" (GitHub page).
- Use: EDA figures of tracks and stops. Not needed for the model path.
- Minimal API call: **unverified.** The API docs URL returned HTTP 404; the examples page loaded but had no code; the raw LICENSE URL returned 404. I did not confirm a Trajectory constructor call.
- Dependency weight: heavy (GeoPandas and Shapely stack, per 03). Verdict: optional, figures only.

### B2. MAPIE (conformal)

- Licence: BSD-3-Clause (PyPI and GitHub README). Latest 1.6.0, released 19 Oct 2026. Requires Python >=3.10. Sources: <https://pypi.org/project/mapie/> (opened); <https://github.com/scikit-learn-contrib/MAPIE> (opened); <https://raw.githubusercontent.com/scikit-learn-contrib/MAPIE/master/README.md> (opened).
- Purpose: "A scikit-learn-compatible library for estimating prediction intervals and controlling risks, based on conformal predictions."
- Multi-output regression: **not found.** The README mentions multi-label classification only. The API reference pages (`mapie.readthedocs.io/en/latest/generated/mapie.regression.MapieRegressor.html` and `...MapieQuantileRegressor.html`) returned HTTP 404, so I could not confirm the class signatures or the alpha convention.
- Use: a per-coordinate, one-dimensional conformal cross-check only. It does not give a 2-D region.
- Dependency weight: medium (scikit-learn). Verdict: do not adopt. Keep the hand-written split conformal.

### B3. crepes (conformal)

- Licence: BSD (GitHub label "BSD-3-Clause license"). Latest version 0.9.1 on GitHub. Source: <https://github.com/henrikbostrom/crepes> (opened). The PyPI page <https://pypi.org/project/crepes/> failed to load ("A required part of this site couldn't load"), so its release date is **unverified**. The 03 note gives 2026-06-12 from an earlier session; not re-checked.
- Purpose: "Python package for conformal prediction", with "standard, normalized and Mondrian conformal regressors".
- Normalised call (verbatim from README): `rf = WrapRegressor(RandomForestRegressor())`, `de = DifficultyEstimator()`, `de.fit(X_prop_train, y=y_prop_train)`, `rf.calibrate(X_cal, y_cal, de=de)`, `rf.predict_int(X_test, y_min=0)`.
- Limit: it returns one-dimensional intervals per target. No 2-D Mahalanobis region. Multi-output support is not mentioned.
- Dependency weight: small. Verdict: use only as a one-dimensional cross-check of our conformal radius on each axis.

### B4. filterpy (Kalman)

- Licence: MIT (copyright Roger R. Labbe Jr). Latest 2.0.0, released 26 Oct 2026. Source: <https://pypi.org/project/filterpy/> and <https://github.com/rlabbe/filterpy> (both opened).
- Purpose: "This library provides Kalman filtering and various related optimal and non-optimal filtering software written in Python."
- Call (README): `from filterpy.kalman import KalmanFilter`, `KalmanFilter(dim_x=2, dim_z=1)`.
- Use: test-only cross-check of our hand-written constant-velocity Kalman filter (ADR 0009).
- Dependency weight: light. Verdict: keep as a dev or test dependency only.

### B5. lonboard (animated map, Jupyter)

- Licence: MIT. Latest 0.17.0, released 1 Oct 2026. Requires Python >=3.11. Sources: <https://pypi.org/project/lonboard/> and <https://github.com/developmentseed/lonboard> (both opened; PyPI page confirms the fields).
- Purpose: "Fast, interactive geospatial data visualization in Jupyter."
- TripsLayer (opened at <https://developmentseed.org/lonboard/latest/api/layers/trips-layer/>): "renders animated paths that represent moving objects". Needs a GeoArrow LineString column and a `get_timestamps` column with the same nesting. `current_time` is a `datetime`, and its timezone must match the timestamps. `trail_length` defaults to 120.
- Use: a notebook animation of tracks. Not a report-figure tool.
- Dependency weight: medium (GeoArrow and anywidget). Not measured. Verdict: optional, notebook only.

### B6. pydeck and deck.gl TripsLayer

- deck.gl TripsLayer (opened at <https://deck.gl/docs/api-reference/geo-layers/trips-layer>): `getPath` and `getTimestamps` have defaults. `currentTime` defaults to 0. `trailLength` defaults to 120. Warning from the page: timestamps are 32-bit floats, so raw Unix epoch values can lose precision; the page suggests `Math.fround(t)`. Use seconds from the start of each window to avoid this.
- pydeck example (opened at <https://deckgl.readthedocs.io/en/latest/gallery/trips_layer.html>): `pdk.Layer("TripsLayer", ...)` with `get_path="coordinates"`, `get_timestamps="timestamps"`, `trail_length`, `current_time`. The example uses an OpenFreeMap style and needs no Mapbox token. Keys are inferred from the code, not from API text.
- Licence: deck.gl and pydeck are MIT (per the 05 note; not re-verified here).
- Verdict: good for an HTML animated map; no token needed for the open style.

### B7. Plotly 3D (time as height)

- Example (opened at <https://plotly.com/python/3d-line-plots/>): `px.line_3d(df, x="gdpPercap", y="pop", z="year")`. The same call with `x=lon, y=lat, z=time` gives a space-time view with time as height.
- Licence: the page shows no licence, only "Copyright © 2026 Plotly. All rights reserved." Plotly is MIT per the 05 note (not re-verified here).
- Verdict: use for one static 3D figure in the report and the app. Embedded plotly.js makes HTML files large; not measured.

## C. What to add to the report (ranked)

1. Cite GeoTrackNet (arXiv 1912.00682, IEEE TITS) in related work. It is a required citation.
2. Cite TrAISformer (arXiv 2109.03958) for its DMA data and ROI. Say that its Table I numbers are best-of-16 and quote them that way.
3. Cite the survey arXiv 2505.07374 as the survey, with a second survey if one is fetched.
4. Cite the leakage paper arXiv 2609.25827 in the evaluation section and limitations. It supports our single-sample and vessel-disjoint choices.
5. Cite STGDPM (arXiv 2503.08065, DASFAA 2025) in related work as a diffusion and graph method. Do not compare numbers.
6. Cite NaviAIS (arXiv 2607.18887) in related work as a map-prior dataset and method.
7. Cite the multi-vessel interaction paper (arXiv 2509.01836) in related work, with its region and horizon.
8. Cite M3-Former (arXiv 2609.10559) as a limitation: its horizons are 1 to 4 h and its gains are relative. Note the date conflict if cited.
9. Do not cite arXiv 2610.13557 for results: no numbers on the abstract page, an unverified "greatly outperform" claim, and a date conflict.
10. Note in the report that the 10 to 30 min literature is thin (EnvShip, the Arctic PINN paper), as already said in the report's related work.

## D. What to reuse in code (ranked, max 6)

1. crepes, one-dimensional cross-check of the conformal radius per axis: `rf = WrapRegressor(model)`; `de = DifficultyEstimator()`; `de.fit(X_prop_train, y=y_prop_train)`; `rf.calibrate(X_cal, y_cal, de=de)`; `intervals = rf.predict_int(X_test, y_min=0)`. Test only, not a dependency of the main path. The quantile cross-check is not confirmed: MAPIE's quantile class could not be read, so use crepes' interval for the quantile comparison.
2. filterpy, test-only check of the Kalman filter: `from filterpy.kalman import KalmanFilter`; `kf = KalmanFilter(dim_x=4, dim_z=2)` for a [x, y, vx, vy] state with position measurements. The `dim_x`/`dim_z` call is verified from the README; the 4 and 2 values are our state choice.
3. pydeck TripsLayer for an HTML animation: `pdk.Layer("TripsLayer", data, get_path="coordinates", get_timestamps="timestamps", trail_length=600, current_time=t)`, with timestamps in seconds from the window start. Keys are inferred from the gallery code.
4. lonboard TripsLayer for a notebook animation: set `layer.current_time = datetime(2024, 1, 1, 12, 30)` (verified assignment); the geometry needs a GeoArrow LineString and a timestamp list column with the same nesting. Constructor call **unverified**.
5. Plotly 3D space-time view: `px.line_3d(df, x="lon", y="lat", z="t_min")`, with `t_min` as time in minutes. The call pattern is verified from the Plotly docs example; the column names are ours.
6. MovingPandas: no verified call. Do not reuse until the Trajectory call is read from a tutorial page.

## E. Could not verify

- Failed or not reached:
  - <https://pypi.org/project/crepes/> (load error). Used the GitHub README instead.
  - <https://movingpandas.readthedocs.io/en/main/api.html> (HTTP 404).
  - <https://movingpandas.org/examples> (loaded, but only the index page; tutorials not reached).
  - <https://raw.githubusercontent.com/movingpandas/movingpandas/main/LICENSE> (HTTP 404). MovingPandas licence text not read; the PyPI BSD-3 field was used.
  - <https://mapie.readthedocs.io/en/latest/generated/mapie.regression.MapieRegressor.html> and the `MapieQuantileRegressor` page (both HTTP 404).
  - <https://github.com/movingpandas/movingpandas> (landing page; no quick-start).
- Summarised, not read raw: all fetches were passed through a summarising model. Quoted strings are as it returned them. Long pages (TrAISformer HTML) were read in parts; the last 2716 characters were not read.
- Not checked here:
  - Table II numbers of arXiv 2509.01836, and the full text of 2609.25827, 2609.10559 and 2503.08065.
  - TrAISformer's LICENSE file on GitHub (the 02 note reports CeCILL-C from a local clone).
  - Pydeck, deck.gl and plotly licence texts (MIT per the 05 note, not re-verified).
  - The crepes PyPI release date (03 note says 2026-06-12, not re-checked).
  - Whether MAPIE supports multi-output conformal regression (not found; treated as unsupported).
  - The quantile cross-check: no verified MAPIE or crepes quantile call.
- Dates: arXiv 2610.13557 and 2609.10559 have date conflicts with their IDs (noted above). Not resolved.
