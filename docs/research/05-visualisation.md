# 05 Visualisation stack for AIS vessel forecasting (+10/+20/+30 min, uncertainty ellipses)

Research date: 2026-12-13. Target: Python 3.13, CPU only, managed with uv. Deliverables: interactive HTML maps, GIF/MP4 animations, colour-blind-safe static report figures with coastlines, and a small CPU demo app.

Test environment used here:
- Python 3.13.18 at `/usr/local/bin/python3.13`, uv 0.11.32 (`/root/.local/bin/uv`), ffmpeg 6.1.1 at `/usr/bin/ffmpeg`.
- Throwaway venv: `/tmp/claude-0/s/757211393584/scratchpad/vizvenv` (created with `uv venv -p 3.13`).
- Test scripts and outputs: `/tmp/claude-0/s/757211393584/scratchpad/research/` and `/tmp/claude-0/s/757211393584/scratchpad/research/code/`. Nothing was written to any git repository.

---

## 0. Verdict in one screen

| Need | Recommendation | Why (verified here unless marked) |
|---|---|---|
| Interactive HTML maps | **folium 1.0.0** (MIT) | Polylines, polygons, tooltips and `LayerControl` all ran in a test. Output HTML is 24 KB. Leaflet loads from a CDN, so an offline build needs vendored JS (see section 1). |
| Metric ellipses | **pyproj** (MIT) azimuthal-equidistant frame centred on the predicted point, then project vertices back to lat/lon | Vertices checked against geodesic inverse distances: exactly 300.0 m and 120.0 m semi-axes, bearings correct. |
| Cones across horizons | **shapely 2.2.0** (BSD-3) convex hull of all ellipse vertices | Tested. |
| Static report maps | **matplotlib 3.11.2** + **pyproj**, with a **vendored Natural Earth coastline** (public domain) | No network needed at build time. Avoids cartopy's runtime download. Cartopy is a valid alternative (section 3). |
| Animation | **matplotlib FuncAnimation**. MP4 via **ffmpeg** (present), GIF via **Pillow** | 60 frames: GIF 56 KB, MP4 9 KB. Both written successfully. |
| Palette | **Okabe-Ito** for the six models, fixed mapping (section 5) | Official Okabe-Ito page is reachable. Hex values confirmed by two secondary sources. |
| Demo app | **Streamlit 1.68.0 + streamlit-folium 0.28.1** | Both install on 3.13. An app with `st_folium` served HTTP 200 and passed its health check here. Gradio is the fallback. |

---

## 0a. Checks run in this session

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | `ffmpeg` on PATH | **Yes**, `/usr/bin/ffmpeg`, version 6.1.1 | `which ffmpeg`; `ffmpeg -version` |
| 2 | folium install on 3.13 | **Yes**, 1.0.0 | `uv pip install folium` in `vizvenv` |
| 3 | cartopy 0.26.0 install on 3.13 | **Yes**, manylinux cp313 wheel | `uv pip install cartopy shapely pyshp` |
| 4 | streamlit 1.68.0, streamlit-folium 0.28.1, gradio 6.33.0, keplergl 0.4.0 install | **All install** | `uv pip install ...` in `vizvenv` |
| 5 | cartopy coastline draw, network on | **Yes**. Cartopy downloaded `ne_50m_coastline.zip` from `https://naturalearth.s3.amazonaws.com/50m_physical/ne_50m_coastline.zip` on first use (DownloadWarning in output). PNG written. | `research/cartopy_test.py`, `research/cartopy_test.png` |
| 6 | cartopy second run (cache) | **Yes**, no download. Cache is at `/root/.local/share/cartopy/shapefiles/natural_earth/physical` (about 1.1 MB for the 50 m coastline set). | `du -sh` and `ls` on that path; second run with `-W error::Warning` still passed |
| 7 | Natural Earth reachable from here | **Yes**. `https://www.naturalearthdata.com/downloads/` and `https://naciscdn.org/naturalearth/` return HTTP 200. | curl status checks |
| 8 | folium demo HTML size and external resources | **23.9 KB**. Leaflet, Bootstrap, FontAwesome and awesome-markers load from CDNs. Basemap tiles come from the network. | `research/folium_demo.html`; `grep` for https URLs |
| 9 | folium tiles warning | folium 1.0.0 warns: "CartoDB tiles now require an API key" (`folium/raster_layers.py:129`). Use OSM tiles or request a key from `https://carto.com/basemaps/apikey/`. | run output |
| 10 | Ellipse geometry | Vertices at bearings 60 and 240 deg are 300.0 m from centre; at 150 and 330 deg are 120.0 m. Other vertices sit between these as expected for an ellipse. | `research/code/check_ellipse.py` (pyproj `Geod.inv`) |
| 11 | matplotlib GIF and MP4 | **Both work**. GIF via `PillowWriter` 55.8 KB; MP4 via `FFMpegWriter` 9.2 KB. 60 frames, 5x4 in at 80 dpi. | `research/code/anim_test.py` |
| 12 | Cone (union and hull) | Works in a metric plane with shapely. | `research/code/anim_test.py` output |
| 13 | rcParams style and palette snippet | **Runs**. Output PDF written. | `research/code/style_test.py` |
| 14 | Compact folium example | **Runs**. HTML written, polygon and LayerControl present. | `research/code/helper/folium_min.py` |
| 15 | Streamlit + streamlit-folium app | **Serves**. Health check `ok`, app HTTP 200. | `research/code/st_app.py` |
| 16 | Gradio Blocks app | **Serves**. HTTP 200 on localhost. | `research/code/gr_app.py` |
| 17 | GitHub API for repo licences | **Blocked** for these repos in this session (403, "GitHub access to this repository is not enabled"). Licences were taken from PyPI metadata or from the raw `LICENSE` file on `raw.githubusercontent.com`, where that worked. | `gh api` output |

Installed size on disk (venv, site-packages): folium 0.8 MB, cartopy 15 MB, keplergl 12 MB, pyproj 22 MB, pydeck 27 MB, matplotlib 30 MB, streamlit 34 MB, gradio 80 MB.

Wheel sizes from the PyPI JSON for the largest cp313 or noarch wheel (approximate; some matplotlib and pyproj entries picked an aarch64 wheel, so treat those two as rough): folium 0.1 MB, geopandas 0.4 MB, pyshp 0.1 MB, shapely 2.3 MB, streamlit-folium 0.5 MB, keplergl 6.7 MB, bokeh 6.7 MB, cartopy 9.5 MB, plotly 9.7 MB, matplotlib about 10.7 MB, pyproj about 10 MB, pydeck 13.1 MB, streamlit 11.4 MB, gradio 31.4 MB. Sources: `https://pypi.org/pypi/<name>/json`.

---

## 1. Interactive maps

### 1a. Comparison

Criteria: polylines and polygons (ellipses), layer toggles per model, tooltips, self-contained HTML size, API token, offline behaviour, licence.

| Library | Version, licence (source) | Polylines and polygons | Layer toggles | Tooltips | HTML size and offline | Token | Verdict |
|---|---|---|---|---|---|---|---|
| **folium** | 1.0.0, MIT (PyPI; `https://raw.githubusercontent.com/python-visualization/folium/HEAD/LICENSE.txt`) | Yes. `PolyLine`, `Polygon` (tested). | Yes. `FeatureGroup` plus `LayerControl` (tested). | Yes. `tooltip=` (tested). | 24 KB HTML. Leaflet and CSS load from CDN, so not offline by default. Vendor Leaflet to make it offline (untested here). | None needed for OSM tiles. CartoDB now needs a key (see 0a row 9). | **Recommended.** |
| **kepler.gl** (`keplergl`) | 0.4.0, MIT (PyPI JSON `license`) | Yes, via GeoJSON and layers. Config is fiddly. Users report that `save_to_html` does not keep a customised config ([Stack Overflow](https://stackoverflow.com/questions/57762753/jupyter-save-to-html-function-does-not-store-config)). | Yes, via the UI filters and layers. | Yes. | Wheel 6.7 MB; resulting HTML size not measured here. Not checked offline. | Basemap token question not verified in this session. | Good for large-scale exploration, not for a fixed report. Docs: [docs.kepler.gl](https://docs.kepler.gl/docs/keplergl-jupyter). |
| **pydeck** (deck.gl) | 0.9.4, Apache-2.0 (PyPI JSON) | Yes (`PathLayer`, `PolygonLayer`). | Partly. Layers toggle by a list of layers, but no built-in control widget. | Yes. | Wheel 13.1 MB. | Basemap **needs a Mapbox token**: "Pass Deck a Mapbox API token to display a basemap" ([deckgl.readthedocs.io/en/latest/deck.html](https://deckgl.readthedocs.io/en/latest/deck.html)). Also documented in [installation](https://deckgl.readthedocs.io/en/latest/installation.html). | Token dependency is a blocker for a student project. |
| **plotly** `scattermap` (MapLibre) | 7.2.0, MIT (PyPI classifier) | Lines via `mode="lines"` in `Scattermap`. Polygon fill not verified here. | Yes, via legend click on traces. | Yes. | Wheel 9.7 MB. Embedded plotly.js makes HTML several MB unless loaded from CDN (not measured). | **No token** for Plotly-provided styles: "no token needed" ([plotly.com/python/tile-map-layers](https://plotly.com/python/tile-map-layers/)). MapLibre is the renderer ([plotly.com/blog/scatter-map-guide](https://plotly.com/blog/scatter-map-guide/)). | Good second choice, especially for animation frames. Polygon ellipses need checking. |
| **bokeh** tiles | 3.10.2, BSD-3 (LICENSE.txt from the bokeh repo, checked via raw URL) | Yes (`patches`, `multi_line`). | Legend click toggles glyphs. | Yes (HoverTool). | Wheel 6.7 MB. Not measured. | Built-in CARTO, ESRI and OSM providers need no key. Google needs a key ([docs.bokeh.org/en/latest/docs/user_guide/topics/geo.html](https://docs.bokeh.org/en/latest/docs/user_guide/topics/geo.html)). | Works, but more code per layer than folium. |

Folium is the least friction for drawing and toggling, and it is MIT with no token for OSM. Plotly `scattermap` is the fallback if you need MapLibre vector rendering or many frames.

### 1b. Recommended example (folium, tested)

Ellipse helper (`ellipse_latlon`) is in section 2. The compact example below runs as written from the helper directory:

```python
import folium
from ellipse import ellipse_latlon  # helper from section 2

track = [
    (55.680, 12.560),
    (55.690, 12.575),
    (55.698, 12.590),
    (55.705, 12.603),
]  # observed (lat, lon)
pred = (55.713, 12.617)  # predicted +10 min
m = folium.Map(location=track[-1], zoom_start=13, tiles="OpenStreetMap")
folium.PolyLine(track, color="#000000", weight=4, tooltip="observed").add_to(m)
cv = folium.FeatureGroup(name="constant velocity +10 min").add_to(m)
folium.PolyLine([track[-1], pred], color="#56B4E9", dash_array="6,6").add_to(cv)
folium.Polygon(
    ellipse_latlon(*pred, 300, 120, 60),
    color="#56B4E9",
    fill_opacity=0.25,
    tooltip="1-sigma ellipse",
).add_to(cv)
folium.LayerControl(collapsed=False).add_to(m)
m.save("folium_min.html")
```

Output: `/tmp/claude-0/s/757211393584/scratchpad/research/code/helper/folium_min.html` (19 KB). The `folium_demo.py` script in `/tmp/claude-0/s/757211393584/scratchpad/research/code/` makes the full two-model version (23.9 KB).

Offline note: for a truly offline HTML, use `tiles=None` and vendor `leaflet.js`/`leaflet.css` into the output (folium lets you inject these through `m.get_root().header`). This was not tested here. The current output still references CDN URLs (listed in 0a row 8).

---

## 2. Metric ellipses and uncertainty cones

Principle: build the ellipse in a local metric frame, then convert vertices back to lat/lon. Use an azimuthal-equidistant (`aeqd`) projection centred on the predicted point. In that frame, distances from the centre are true, so the ellipse axes are in metres.

```python
# ellipse.py (saved as research/code/helper/ellipse.py)
import math
from pyproj import Transformer, CRS


def ellipse_latlon(lat0, lon0, sx_m, sy_m, heading_deg=0.0, n=64):
    """(lat, lon) vertices of an ellipse centred on (lat0, lon0).
    sx_m: semi-axis along heading (m); sy_m: semi-axis across heading (m).
    heading_deg: bearing of the sx axis, degrees clockwise from north."""
    aeqd = CRS.from_proj4(f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m")
    to_ll = Transformer.from_crs(aeqd, "EPSG:4326", always_xy=True)
    th = math.radians(heading_deg)
    pts = []
    for k in range(n):
        t = 2 * math.pi * k / n
        u, v = sx_m * math.cos(t), sy_m * math.sin(t)
        x = u * math.sin(th) + v * math.cos(th)  # east
        y = u * math.cos(th) - v * math.sin(th)  # north
        lon, lat = to_ll.transform(x, y)
        pts.append((lat, lon))
    return pts
```

Verification (`research/code/check_ellipse.py`): with `sx_m=300, sy_m=120, heading_deg=60`, `pyproj.Geod.inv` gives distance 300.0 m at bearings 60 and 240, and 120.0 m at bearings 150 and 330. This confirms the frame and the rotation.

Caveats:
- The aeqd frame gives exact distances from the centre. Tangential distances and shape away from the centre are approximate, which is fine for ellipses of tens of kilometres at most. For larger ellipses, compute each vertex with `Geod.fwd` (WGS84 geodesic) from the centre at the desired bearing and the sampled radius.
- Get sigma axes from the model's predicted covariance (or from residual quantiles for a calibrated band). Map its eigenvectors to `heading_deg` and the sqrt of the eigenvalues to `sx_m` and `sy_m`.

### Cones

A cone across horizons is the convex hull of all ellipse vertices from +10, +20 and +30 min (plus the start point). In the test, `shapely` union and hull of the three concentric ellipses agreed (area 16 937 m2, bounds about 115 m by 56 m):

```python
from shapely.geometry import MultiPoint


def cone(ellipses_latlon):  # list of per-horizon vertex lists
    pts = [p for e in ellipses_latlon for p in e]
    return MultiPoint([(lon, lat) for lat, lon in pts]).convex_hull
```

Two caveats:
- Hull in lat/lon is fine for small extents. For accuracy, build the hull in the metric frame centred on the track, then project back.
- The convex hull is a convex upper bound. For a tighter, non-convex "tube", use the union of consecutive-horizon hulls (`unary_union` of `cone` of pairs), which is a standard choice for uncertainty corridors. This was not tested here.

Reference for convex hull and union in shapely: [shapely.readthedocs.io](https://shapely.readthedocs.io/) (PyPI `project_urls`; BSD-3 licence: [raw LICENSE.txt](https://raw.githubusercontent.com/shapely/shapely/HEAD/LICENSE.txt)).

---

## 3. Static maps with coastlines

| Option | Licence | Coastline data | Offline and CI | Verdict |
|---|---|---|---|---|
| **cartopy 0.26.0** | BSD-3 (`https://raw.githubusercontent.com/SciTools/cartopy/HEAD/LICENSE`, checked). Python >=3.11 (PyPI). | Natural Earth, downloaded on first use | Works with network (tested). Without network it fails unless data is pre-placed. Pre-placement is supported through `pre_existing_data_dir` ([cartopy config docs](https://scitools.org.uk/cartopy/docs/v0.22/reference/config.html)). Default cache: `~/.local/share/cartopy`. | Good if you need map projections. Pin the data for CI. |
| **geopandas 1.2.1 + contextily 1.7.1** | BSD-3 (`geopandas` LICENSE.txt, raw checked). contextily: BSD-style LICENSE.txt, raw checked. | Basemap tiles from providers | **Needs network** to fetch tiles ([contextily guide](https://contextily.readthedocs.io/en/latest/intro_guide.html) describes downloading). | Use only for final figures made with network. Not for CI. |
| **matplotlib + pyproj + vendored Natural Earth coastline** | matplotlib PSF-style licence (PyPI; `LICENSE/LICENSE` raw checked). pyproj MIT (raw LICENSE checked). Natural Earth is public domain ([terms](https://www.naturalearthdata.com/about/terms-of-use/)). | Commit a pre-clipped coastline file (about 1 MB for the 50 m set, measured as the cartopy cache directory). | **Fully offline and reproducible.** | **Recommended for CI and reproducibility.** Loads a coastline with `pyshp`/`shapely` and draws it as a polygon layer. Not tested end to end here. |

Recommendation: matplotlib plus pyproj, with a vendored Natural Earth coastline file committed to the repository under `data/natural_earth/`. This avoids any network call at figure-build time. If you prefer cartopy, keep the same vendored files and point `pre_existing_data_dir` at them. Pin the Natural Earth version you vendor.

Natural Earth downloads are reachable here: [naturalearthdata.com/downloads](https://www.naturalearthdata.com/downloads/) returns HTTP 200, and the S3 mirror cartopy uses worked.

---

## 4. Animation

| Option | Result here | Notes |
|---|---|---|
| **matplotlib `FuncAnimation` + `PillowWriter` (GIF)** | Works. 60 frames at 5x4 in, 80 dpi: **55.8 KB** | No system binary needed. Pillow is needed (the GIF writer goes through Pillow; see [Pillow docs](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html)). Size grows with frames and pixel size. Estimate, not measured: 150 frames at 640 px wide stays in the low MB range. Cap frames and dpi to stay under 3 MB. |
| **matplotlib `FFMpegWriter` (MP4)** | Works, **9.2 KB** for the same 60 frames | Needs ffmpeg on PATH. Present here (`/usr/bin/ffmpeg`, 6.1.1). Use for the report video. Writer names: [matplotlib animation API](https://matplotlib.org/stable/api/animation_api.html) (`PillowWriter`, `FFMpegWriter`). |
| **folium `TimestampedGeoJson`** | Plugin exists (page checked) | Interactive time slider in HTML, good for a single self-contained map. Depends on the same Leaflet CDN as folium. [docs](https://python-visualization.github.io/folium/latest/user_guide/plugins/timestamped_geojson.html) |
| **plotly animation frames** | Documentation exists ([plotly.com/python/animations](https://plotly.com/python/animations/)) | Interactive HTML with play button. Larger file because of embedded plotly.js. Not measured. |

Recommendation: produce **MP4 (H.264) with FFMpegWriter** for the report and demo video (smallest, and ffmpeg is here). Produce a **GIF with PillowWriter** capped at about 3 MB (fewer frames, 640 px wide) for slides and READMEs. Use the folium `TimestampedGeoJson` only if an interactive HTML time slider is needed.

Animation code pattern (from the tested `anim_test.py`):

```python
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

anim = FuncAnimation(fig, update, frames=n_frames, interval=80)
anim.save("vessels.gif", writer=PillowWriter(fps=12))
anim.save("vessels.mp4", writer=FFMpegWriter(fps=12))
```

---

## 5. Colour-blind-safe palettes and a fixed model mapping

Sources:
- **Okabe-Ito**: [jfly.uni-koeln.de/color](https://jfly.uni-koeln.de/color/) (reachable, HTTP 200). Eight colours: `#E69F00`, `#56B4E9`, `#009E73`, `#F0E442`, `#0072B2`, `#D55E00`, `#CC79A7`, `#000000` (hex list confirmed by [figcanvas.com](https://figcanvas.com/blog/okabe-ito-palette-hex-rgb-wong-prism) and [conceptviz.app](https://conceptviz.app/blog/okabe-ito-palette-hex-codes-complete-reference), which quote the same values).
- **Paul Tol's schemes**: [sronpersonalpages.nl/~pault](https://sronpersonalpages.nl/~pault/) (reachable). Bright, vibrant, muted, high-contrast qualitative schemes, and sequential schemes, all stated colour-blind safe by the author. Use for a sequential colormap (Iridescent or YlOrBr).
- **matplotlib `tableau-colorblind10`**: listed in the [style sheets reference](https://matplotlib.org/stable/gallery/style_sheets/style_sheets_reference.html) (reachable, name confirmed). 10 colours. A good alternative if you want no yellow.
- **viridis / cividis**: perceptually uniform sequential maps, matplotlib built-ins. Use **cividis** when the figure must be readable in greyscale and for colour-vision deficiency. Not separately linked here.

Yellow `#F0E442` is nearly invisible on white. Do not use it for lines. Okabe-Ito does not include grey; grey `#999999` is used as the baseline colour and is distinguished by line style too.

### Fixed model → colour mapping (six models)

Each model also has a unique line style, so the mapping still works in greyscale or for people with colour-vision deficiency.

| Model | Colour | Hex | Line style |
|---|---|---|---|
| Observed (truth) | black | `#000000` | solid |
| Stay-still | grey | `#999999` | dotted `:` |
| Constant velocity | sky blue | `#56B4E9` | dashed `--` |
| CTRV / Kalman | bluish green | `#009E73` | dash-dot `-.` |
| GRU seq2seq | orange | `#E69F00` | solid |
| Transformer | reddish purple | `#CC79A7` | dashed `--` |
| Ensemble | vermilion | `#D55E00` | solid, thicker |

Note: the constant-velocity and Transformer lines both use dashes, so use a different dash pattern or marker if they appear on the same panel. Ensemble uses vermilion rather than blue so it is not confused with sky blue.

### Style guide (rcParams + palette dict, tested in `research/code/style_test.py`)

```python
import matplotlib.pyplot as plt

OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
}
MODEL_COLOURS = {
    "observed": "#000000",
    "stay_still": "#999999",
    "constant_velocity": "#56B4E9",
    "ctrv_kalman": "#009E73",
    "gru_seq2seq": "#E69F00",
    "transformer": "#CC79A7",
    "ensemble": "#D55E00",
}
MODEL_STYLES = {
    "observed": "-",
    "stay_still": ":",
    "constant_velocity": "--",
    "ctrv_kalman": "-.",
    "gru_seq2seq": "-",
    "transformer": "--",
    "ensemble": "-",
}
plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,  # embed TrueType fonts in PDF/PS
        "axes.prop_cycle": plt.cycler(color=list(OKABE_ITO.values())),
    }
)
```

`pdf.fonttype 42` keeps text editable and searchable in PDFs. `figure.figsize` is left to each figure (3.5 in for single-column, 7 in for double-column is a common journal convention, not verified here).

---

## 6. Report figure types for probabilistic forecasting

| Figure | What it shows | Reference or example |
|---|---|---|
| Error vs horizon with CI bands | Median error for +10/+20/+30 min per model, with shaded 50% and 90% bands | matplotlib `fill_between` gallery: [lines_bars_and_markers/fill_between_demo](https://matplotlib.org/stable/gallery/lines_bars_and_markers/fill_between_demo.html) (HTTP 200) |
| Reliability diagram (coverage vs nominal) | Empirical coverage of the predicted ellipse or interval against nominal level, plus the diagonal | scikit-learn calibration docs: [modules/calibration](https://scikit-learn.org/stable/modules/calibration.html) and [calibration_curve](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html) (HTTP 200). Plot coverage-vs-nominal by hand; the sklearn curve is for classifier probabilities. |
| Error CDFs or violin plots | Distribution of horizontal error per model | matplotlib violin gallery: [statistics/violinplot](https://matplotlib.org/stable/gallery/statistics/violinplot.html) (HTTP 200). ECDF: no verified gallery link in this session. |
| Per-category bar chart | Error by vessel type, speed class or traffic density | Standard `ax.bar` with the fixed model palette; no special link needed. |
| Attention heatmap | Attention weight over input time steps (Transformer) | matplotlib annotated heatmap: [images_contours_and_fields/image_annotated_heatmap](https://matplotlib.org/stable/gallery/images_contours_and_fields/image_annotated_heatmap.html) (HTTP 200). Use `cividis` or a Tol sequential map. |

---

## 7. Demo app: Streamlit or Gradio

| | Streamlit 1.68.0 | Gradio 6.33.0 |
|---|---|---|
| Licence | Apache-2.0 (raw `LICENSE`, [streamlit/streamlit](https://raw.githubusercontent.com/streamlit/streamlit/HEAD/LICENSE) checked) | Apache-2.0 (raw `LICENSE`, [gradio-app/gradio](https://raw.githubusercontent.com/gradio-app/gradio/HEAD/LICENSE) checked) |
| Python | >=3.11, installs and imports on 3.13 | >=3.10, installs and imports on 3.13 |
| Install weight | Wheel 11.4 MB; installed 34 MB | Wheel 31.4 MB; installed 80 MB |
| Folium map | **`streamlit-folium` 0.28.1** (MIT, raw LICENSE checked). `st_folium` is bidirectional: it returns `last_clicked` and map state. Documented at [folium.streamlit.app/draw_support](https://folium.streamlit.app/draw_support) and [github.com/randyzwitch/streamlit-folium](https://github.com/randyzwitch/streamlit-folium) (the GitHub page returned 403 here, cited from search results). | No maintained folium component found in this session. Embed the HTML with `gr.HTML` (an iframe). Not click-bidirectional without extra work. |
| Test here | App with `st_folium` served HTTP 200, health check `ok` | Blocks app with a Dropdown served HTTP 200 |

Recommendation: **Streamlit + streamlit-folium.** It gives a vessel picker (selectbox) and a bidirectional map in about 20 lines, and it runs on CPU. Gradio is the choice if the demo should later move to a Hugging Face Space and does not need map interaction; Gradio is heavier here (about 80 MB installed).

Smoke-test app: `/tmp/claude-0/s/757211393584/scratchpad/research/code/st_app.py`. It is a minimal template only, not the forecast app.

---

## Recommended stack

| Package | Version tested | Use | Licence (source) |
|---|---|---|---|
| folium | 1.0.0 | Interactive HTML maps, layers, tooltips | MIT (PyPI metadata; [LICENSE.txt](https://raw.githubusercontent.com/python-visualization/folium/HEAD/LICENSE.txt)) |
| pyproj | 3.8.0 | Azimuthal-equidistant frame for ellipses, geodesic checks | MIT (raw LICENSE checked; [pyproj on PyPI](https://pypi.org/project/pyproj/)) |
| shapely | 2.2.0 | Ellipse union and convex-hull cones | BSD-3 ([raw LICENSE.txt](https://raw.githubusercontent.com/shapely/shapely/HEAD/LICENSE.txt)) |
| matplotlib | 3.11.2 | Static report figures, FuncAnimation | PSF-style licence ([raw LICENSE/LICENSE](https://raw.githubusercontent.com/matplotlib/matplotlib/HEAD/LICENSE/LICENSE)) |
| Pillow | 13.0.0 | GIF writer | Not checked in this session (HPND-style per the project). |
| ffmpeg | 6.1.1 (system) | MP4 writer | Depends on build. Not checked. Used only as an external binary. |
| Natural Earth coastlines | 50 m coastline | Static maps, vendored | Public domain ([terms](https://www.naturalearthdata.com/about/terms-of-use/)) |
| cartopy (optional) | 0.26.0 | If projections are needed; pin `pre_existing_data_dir` | BSD-3 ([raw LICENSE](https://raw.githubusercontent.com/SciTools/cartopy/HEAD/LICENSE)) |
| streamlit | 1.68.0 | CPU demo app | Apache-2.0 ([raw LICENSE](https://raw.githubusercontent.com/streamlit/streamlit/HEAD/LICENSE)) |
| streamlit-folium | 0.28.1 | Folium map inside Streamlit | MIT ([raw LICENSE](https://raw.githubusercontent.com/randyzwitch/streamlit-folium/HEAD/LICENSE)) |
| pyshp | 3.1.14 | Read the vendored shapefile without cartopy (optional) | Not checked in this session. |
| contextily (optional) | 1.7.1 | Real basemap tiles for final figures only (needs network) | BSD-style ([raw LICENSE.txt](https://raw.githubusercontent.com/geopandas/contextily/HEAD/LICENSE.txt)) |

Not recommended here: kepler.gl (heavy config, unclear save behaviour), pydeck (needs a Mapbox token for a basemap), bokeh (more code per layer for this job; fine if already in use).

---

## Could not verify

- Offline folium: whether vendored Leaflet works end to end. Not tested.
- Plotly `scattermap` polygon fill for ellipses. Not tested.
- kepler.gl and pydeck: basemap token rules were checked for pydeck only. The kepler.gl token rule and resulting HTML sizes were not checked.
- Output size of plotly and kepler HTML: not measured.
- A fully offline run of cartopy from a clean cache (no pre-placed data): not tested. Only the first-use download and the cached second run were tested.
- Natural Earth vendored-file route (matplotlib plus pre-clipped coastline) was not run end to end. Only the cartopy download and the Natural Earth URL reachability were tested.
- Pillow and ffmpeg licences: not checked from source in this session.
- pyshp and matplotlib style sheet licences: pyshp licence not checked.
- ECDF gallery link: the URL I tried returned 404, so no link is given.
- Gradio bidirectional map: no maintained folium component was found. Not tested beyond the Blocks smoke test.
- GitHub repository metadata (licence via API, stars, activity) was not available: the GitHub API is blocked for these repositories in this session, so licence values come from PyPI and raw `LICENSE` files.
- Cone as the convex hull of all horizon vertices is a convex upper bound. Whether it is tight enough for the report needs checking against coverage on held-out data.

## Sources (all reached from this session unless marked)

- folium: [PyPI](https://pypi.org/pypi/folium/json), [repo LICENSE](https://raw.githubusercontent.com/python-visualization/folium/HEAD/LICENSE.txt), [TimestampedGeoJson docs](https://python-visualization.github.io/folium/latest/user_guide/plugins/timestamped_geojson.html), [CARTO key](https://carto.com/basemaps/apikey/)
- kepler.gl: [PyPI](https://pypi.org/project/keplergl/), [Jupyter docs](https://docs.kepler.gl/docs/keplergl-jupyter), [save_to_html issue](https://stackoverflow.com/questions/57762753/jupyter-save-to-html-function-does-not-store-config)
- pydeck: [Deck API](https://deckgl.readthedocs.io/en/latest/deck.html), [installation](https://deckgl.readthedocs.io/en/latest/installation.html)
- plotly: [tile map layers](https://plotly.com/python/tile-map-layers/), [scatter map guide](https://plotly.com/blog/scatter-map-guide/), [Mapbox to MapLibre](https://plotly.com/python/mapbox-to-maplibre/), [animations](https://plotly.com/python/animations/)
- bokeh: [geo and tile providers](https://docs.bokeh.org/en/latest/docs/user_guide/topics/geo.html)
- cartopy: [config (pre_existing_data_dir)](https://scitools.org.uk/cartopy/docs/v0.22/reference/config.html), [repo LICENSE](https://raw.githubusercontent.com/SciTools/cartopy/HEAD/LICENSE)
- Natural Earth: [terms of use](https://www.naturalearthdata.com/about/terms-of-use/), [downloads](https://www.naturalearthdata.com/downloads/)
- contextily: [intro guide](https://contextily.readthedocs.io/en/latest/intro_guide.html), [repo LICENSE](https://raw.githubusercontent.com/geopandas/contextily/HEAD/LICENSE.txt)
- geopandas: [site](https://geopandas.org), [repo LICENSE](https://raw.githubusercontent.com/geopandas/geopandas/HEAD/LICENSE.txt)
- shapely: [docs](https://shapely.readthedocs.io/), [repo LICENSE](https://raw.githubusercontent.com/shapely/shapely/HEAD/LICENSE.txt)
- matplotlib: [animation API](https://matplotlib.org/stable/api/animation_api.html), [style sheets](https://matplotlib.org/stable/gallery/style_sheets/style_sheets_reference.html), [fill_between](https://matplotlib.org/stable/gallery/lines_bars_and_markers/fill_between_demo.html), [violin](https://matplotlib.org/stable/gallery/statistics/violinplot.html), [annotated heatmap](https://matplotlib.org/stable/gallery/images_contours_and_fields/image_annotated_heatmap.html), [licence](https://raw.githubusercontent.com/matplotlib/matplotlib/HEAD/LICENSE/LICENSE)
- Pillow: [image file formats](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html)
- pyproj: [PyPI](https://pypi.org/project/pyproj/), [repo LICENSE](https://raw.githubusercontent.com/pyproj4/pyproj/HEAD/LICENSE)
- Palettes: [Okabe-Ito](https://jfly.uni-koeln.de/color/), [Paul Tol](https://sronpersonalpages.nl/~pault/), [Okabe-Ito hex reference](https://figcanvas.com/blog/okabe-ito-palette-hex-rgb-wong-prism)
- scikit-learn calibration: [modules/calibration](https://scikit-learn.org/stable/modules/calibration.html), [calibration_curve](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html)
- Streamlit: [docs](https://docs.streamlit.io/), [repo LICENSE](https://raw.githubusercontent.com/streamlit/streamlit/HEAD/LICENSE)
- streamlit-folium: [repo](https://github.com/randyzwitch/streamlit-folium) (cited from search results; 403 here), [draw example](https://folium.streamlit.app/draw_support), [repo LICENSE](https://raw.githubusercontent.com/randyzwitch/streamlit-folium/HEAD/LICENSE)
- Gradio: [site](https://gradio.app/), [repo LICENSE](https://raw.githubusercontent.com/gradio-app/gradio/HEAD/LICENSE)
