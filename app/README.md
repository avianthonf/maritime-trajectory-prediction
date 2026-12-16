# Demo app: vessel trajectory forecasts

A Streamlit page that shows one window of a test voyage. It draws the history, the true
track and each model's forecast on a map. For each model it shades the 50 % and 90 % regions
at +10, +20 and +30 minutes, and it gives the displacement error and the inference time.

The app runs on the CPU. It shows the four baselines (stay still, constant velocity, constant
turn rate and a Kalman filter) and, by default, the GRU in `runs/quickstart/`. That run is a
two-epoch model trained on the sample, written locally by `make quickstart` (no model file is
committed to git). Its forecasts are a demonstration only.

## Run it

From the repository root, after `uv sync`. With no data yet, first write the sample test set:

```bash
make quickstart   # about 20 s on CPU; writes data/processed/sample/test.npz and runs/quickstart
uv run streamlit run app/streamlit_app.py --server.headless true --server.port 8501
```

Then open <http://localhost:8501/>. The page shows a warning that the data are demo data.

The examples below need full-pipeline outputs. Without `AISTRAJ_DATA`, the app reads `data/processed/773ce47f2150/main/test.npz` if it exists, otherwise `data/processed/sample/test.npz` (written by `make quickstart`). Without `AISTRAJ_RUNS`, it reads `runs/quickstart` (written by `make quickstart`).

With the processed main dataset (after the full pipeline in the README), the app uses its
`test.npz` instead:

```bash
uv run streamlit run app/streamlit_app.py --server.headless true --server.port 8599
```

With run models of your own (and the Kalman parameters of a run directory):

```bash
AISTRAJ_RUNS=runs/v_gru_s0,runs/kalman_vessel uv run streamlit run app/streamlit_app.py
```

## Inputs

| Variable | Meaning | Default |
|---|---|---|
| `AISTRAJ_DATA` | Path to a `test.npz`, as written by `make_windows`. | The processed main test set, then `data/processed/sample/test.npz` (from `make quickstart`). |
| `AISTRAJ_RUNS` | Comma-separated run directories. A directory may hold `best.pt` (a run model) and `kalman.json` (Kalman parameters). Set it to an empty string for baselines only. | `runs/quickstart` (written by `make quickstart`). If it is missing, the page says to run `make quickstart` and shows the baselines. |
| `AISTRAJ_CALIB` | JSON file of `{model_key: ConformalCalibrator.to_dict()}`. | None. Models are calibrated on `calib.npz` beside the test set. |
| `AISTRAJ_THREADS` | Torch threads for inference. | `1` |

A run directory that is missing, has no `best.pt` or `kalman.json`, or holds a checkpoint
that will not load is not an error. The app lists the problem under "Model loading and
data" and carries on with the other models. Two run directories with the same architecture
keep the first.

The sidebar picks a window by index, or at random (seeded) within a ship group and a speed
band. Run-model keys are the architecture (`gru`, `lstm`, `transformer`), so a run directory
is shown under the name of its architecture.

## Offline use

The Python app makes no network calls. The map itself is a folium page: Leaflet is loaded
from a CDN and the base map comes from OpenStreetMap tiles, so a browser needs network access
to draw the map and its base tiles. The forecasts and the error table work without it.

The quickstart test set `data/processed/sample/test.npz` and the quickstart run in
`runs/quickstart/` are generated locally by `make quickstart` and are git-ignored. Nothing
the app needs is committed; a fresh clone runs `make quickstart` once (about 20 s on CPU).
