# Demo app: vessel trajectory forecasts

A Streamlit page that shows one window of a test voyage. It draws the history, the true
track and each model's forecast on a map. For each model it shades the 50 % and 90 % regions
at +10, +20 and +30 minutes, and it gives the displacement error and the inference time.

The app runs on the CPU. With no run directory it works from the four baselines alone
(stay still, constant velocity, constant turn rate and a Kalman filter).

## Run it

From the repository root, after `uv sync`:

```bash
uv run streamlit run app/streamlit_app.py --server.headless true --server.port 8599
```

Then open <http://localhost:8599/>.

With run models (and the Kalman parameters of a run directory):

```bash
AISTRAJ_RUNS=runs/main_gru,runs/kalman uv run streamlit run app/streamlit_app.py
```

## Inputs

| Variable | Meaning | Default |
|---|---|---|
| `AISTRAJ_DATA` | Path to a `test.npz`, as written by `make_windows`. | The processed test set, then `data/sample/test.npz`. |
| `AISTRAJ_RUNS` | Comma-separated run directories. A directory may hold `best.pt` (a run model) and `kalman.json` (Kalman parameters). | None: baselines only. |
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

To run from `data/sample/`, put a `test.npz` there (or set `AISTRAJ_DATA`). The repository
does not commit a sample `.npz`, so one must be generated locally from the processed data.
