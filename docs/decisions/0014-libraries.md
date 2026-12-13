# 0014. Libraries

- Status: Accepted
- Date: 2026-12-13

## Context

Research notes 03 and 05 tested candidate packages on Python 3.13 in a throwaway
environment, and recorded their licences and maintenance (research note 03, summary
table; research note 05, "Recommended stack"). The project needs a small, CPU-only, permissively
licensed set. Two inputs constrain the choice: the DMA CSVs are already decoded, so no AIS
decoder is needed, and TrAISformer's licence is CeCILL-C (research note 02, section 1).

## Options considered

1. **AIS decoding.** `pyais` (MIT, tested) decodes raw NMEA messages. Not needed, because the
   DMA CSVs are already decoded (research note 03, section 1). Rejected.
2. **Trajectory toolkits.** MovingPandas (heavy geo stack, EDA only), scikit-mobility (last
   release 2022), traja (not needed), aisdb (AGPL-3.0, last release 2024).
   Research note 03, section 1. Rejected, except MovingPandas as an optional EDA tool.
3. **Deep learning framework.** Plain PyTorch (chosen) or Lightning 2.6.6 (Apache-2.0, adds
   abstractions that give nothing on CPU at this size). Research note 03, section 4.
4. **Configuration.** YAML loaded into dataclasses (chosen), Hydra (multirun and working-
   directory changes not wanted), or OmegaConf for command-line overrides (optional).
   Research note 03, section 7.
5. **Experiment tracking.** Plain CSV and JSON per run (chosen), TensorBoard (optional),
   trackio (very new), MLflow (server, heavy). Research note 03, section 6.
6. **Uncertainty libraries.** MAPIE, crepes, puncc, torch-uncertainty. Rejected: conformal
   calibration is hand-written (ADR 0012). CRPS and energy scores come from **scoringrules**
   (Apache-2.0, tested), not properscoring, which is unmaintained (research note 03, section 5).
7. **Distance.** `haversine` or geographiclib. geographiclib (chosen), because it is exact on
   WGS84 (research note 03, section 2).
8. **Maps.** folium (chosen), plotly `scattermap`, pydeck (needs a Mapbox token for a
   basemap), kepler.gl (heavy config), bokeh (more code per layer). Research note 05,
   section 1a.
9. **Coastlines for static figures.** Vendored Natural Earth 50 m (chosen, public domain,
   offline), or cartopy with pre-placed data, or contextily tiles (needs network).
   Research note 05, section 3.
10. **Demo app.** Streamlit with streamlit-folium (chosen), or Gradio (no maintained folium
    component found). Research note 05, section 7.

## Decision

The project uses: numpy, pandas, pyarrow (parquet), scipy (bootstrap), PyTorch (CPU wheel),
pyproj (tests and maps), geographiclib, scoringrules, PyYAML with dataclasses, CSV and JSON
run logs, matplotlib, folium with shapely for cones, Streamlit with streamlit-folium, and a
vendored Natural Earth 50 m coastline. MP4 is written with matplotlib's FFMpegWriter (ffmpeg
as an external binary) and GIF with PillowWriter. **TrAISformer is used only as a design
reference. No code is copied from it.**

## Why

- Every chosen package is permissively licensed (MIT, BSD, Apache-2.0, or public domain for
  Natural Earth). AGPL-3.0 is excluded.
- The set is small, so the CPU environment installs quickly and the locked environment stays
  reproducible (ADR 0002).
- Each choice removes one moving part from the report: plain PyTorch, CSV logs, and a hand-
  written Kalman filter and conformal step are easy to explain and to test.

## Consequences

- If any TrAISformer code is copied later, its CeCILL-C notice and the minGPT notice for the
  transformer must be kept. That needs a new ADR first.
- The demo app adds about 34 MB of installed packages. It is in the plan (PLAN.md, Phase 5),
  so the cost is accepted.
- Pillow and ffmpeg licences were not checked from source (research note 05, section 9).
  Check them before the report is published.
- folium loads Leaflet from a CDN. Vendoring it for offline use is untested (research note 05).
- The scoringrules energy-score signature is checked against its documentation before use
  (ADR 0013).
