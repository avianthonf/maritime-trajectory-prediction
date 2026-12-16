# Compute environment

This document records what the project's compute environment actually is, measured
by running commands inside the container on 2026-12-13. Every number below comes
from a command listed in the "Commands used" section. If a number changes, re-run
the commands and update this file in the same commit as the change that depends on it.

## Measured environment

| Item | Measured value | Command |
|---|---|---|
| OS | Ubuntu 24.04.5 LTS (noble), `ID=ubuntu` | `cat /etc/os-release` |
| Kernel / arch | Linux 6.18.44-fc-v1607, x86_64 | `uname -a` |
| Python | 3.13.18 (system `python3`) | `python3 --version` |
| uv | 0.11.32 at `/root/.local/bin/uv` | `uv --version` |
| CPU cores | 4 | `nproc` |
| CPU model | Intel(R) Xeon(R) Processor @ 2.10GHz | `lscpu \| grep "Model name"` |
| RAM | 15 GiB total, 14 GiB available, no swap | `free -h` |
| Disk (root) | 252 GB size; 58-60 GB available (12 GB used at second reading, 9.3 GB at first) | `df -h .` |
| GPU | none: `nvidia-smi: command not found` | `nvidia-smi` |
| pandoc | 3.1.3 | `pandoc --version \| head -1` |
| Node.js | v22.23.5 (needs 22 or later: `build_report_pdf.sh` uses the global `WebSocket`) | `node -v` |
| ImageMagick | 6.9.12-98 Q16 (`convert`) | `convert -version \| head -1` |
| poppler (`pdfinfo`) | 24.02.0 | `pdfinfo -v 2>&1 \| head -1` |
| Chromium (PDF printer) | Google Chrome for Testing 158.0.8127.88 at `/opt/pw-browsers/chromium-1243/chrome-linux64/chrome` | `/opt/pw-browsers/chromium-1243/chrome-linux64/chrome --version` |
| Marp CLI (slides) | v4.5.1, fetched with `npx --yes @marp-team/marp-cli@latest` | `npx --yes @marp-team/marp-cli@latest --version` |

Measurement note: the disk-used figure moved between two readings in the same
session (9.3 GB, then 12 GB), so the available-space budget below uses the lower
figure (58 GB) as the reference.

## Network reachability (from inside the container)

Each probe used `curl` with a 10 second timeout through the agent proxy.

| Host | Result | Command |
|---|---|---|
| https://aisdata.ais.dk/ | **Fails.** HTTPS does not complete: `http_code=000`, curl exit 35 (TLS failure) after 14.6 s on the re-probe; the first probe timed out at 10 s (curl exit 28). | `curl -s -o /dev/null -w 'http_code=%{http_code} time=%{time_total}s\n' --max-time 15 https://aisdata.ais.dk/` |
| http://aisdata.ais.dk/ | **Works.** HTTP 200 in 0.35 s. The directory listing is an HTML page, not XML. | `curl -s -o /dev/null -w 'http_code=%{http_code} time=%{time_total}s\n' --max-time 15 http://aisdata.ais.dk/` |
| http://aisdata.ais.dk.s3.amazonaws.com/?prefix=2025 | **Works.** Returns S3 XML `ListBucketResult` with `<Key>` and `<Size>` (for example `2025/aisdk-2025-01-01.zip`, `<Size>480492379</Size>`). This is the machine-readable listing to use. | `curl -s --max-time 20 "http://aisdata.ais.dk.s3.amazonaws.com/?prefix=2025" \| head -c 500` |
| http://aisdata.ais.dk/?list-type=2&prefix=aisdk-2025 | Returns the HTML directory page, not XML. Not usable for listing. | `curl -s --max-time 20 "http://aisdata.ais.dk/?list-type=2&prefix=aisdk-2025" \| head -c 500` |
| https://pypi.org/simple/ | HTTP 200 in 0.48 s | same form |
| https://download.pytorch.org/whl/cpu/ | HTTP 200 in 0.18 s | same form |
| https://github.com | HTTP 400 for a plain GET, curl exit 0 (host reachable; the status code itself was not investigated) | same form |

Consequence: AIS downloads must use `http://` (the S3 virtual-host listing at
`http://aisdata.ais.dk.s3.amazonaws.com/`, parsed for `<Key>` and `<Size>`). The
`https://` endpoint fails from this container, so no download script may use it. The
download step must still be resumable and must fail with a clear message if the host is
down, and the project must be able to proceed on the committed `data/sample/` set when it
is unavailable. Re-probe both schemes at the start of the data phase.

## Persistence and resumability

This is an ephemeral managed cloud container. It is reclaimed after inactivity and its
disk does not persist across sessions. Therefore:

- All work is committed and pushed to the remote before a session is left. Nothing is
  kept only on local disk.
- Long steps are resumable: model training writes checkpoints, and data-processing
  steps write outputs keyed by a hash of their config, so a re-run skips finished work.
- Caches (raw downloads, interim chunks, processed tensors) live under git-ignored
  `data/` or `.cache/` and are rebuilt from scripts when missing. They are never committed.

## Sizing decisions derived from these numbers

| Budget | Value | Tied to measured number |
|---|---|---|
| Raw AIS data on disk | at most 20 GB | 58 GB available on the root disk (`df -h .`); 20 GB keeps a margin of about 38 GB for interim files, processed tensors, environments and checkpoints |
| Chunk size when reading raw daily CSVs | about 1M rows per chunk, with an early bounding-box filter applied to each chunk before any other step | 15 GiB total RAM (`free -h`) |
| Peak RAM for data processing | under about 4 GB | about 27 % of the 15 GiB total; leaves the rest for the OS, Python, and torch |
| Torch threads | `torch.set_num_threads(4)` (set from `nproc`, do not hard-code) | `nproc` = 4 |
| Deep model size | at most about 1M parameters per model | 4 cores and no GPU; a cap keeps each run inside the 60-minute budget below. The per-epoch time for a 1M-parameter model is not measured yet and must be benchmarked in the Modeling phase |
| Training run wall-clock | at most about 60 minutes per run on CPU | 4 cores (`nproc`); a run that would exceed about 2 hours moves to the GPU path |
| GPU path trigger | any run estimated above about 2 hours CPU wall-clock | no GPU present (`nvidia-smi` not found); the GPU path is documented in `docs/gpu.md` (to be written in the Compute phase) |
| Mixed precision | not used | no GPU present, so there is no fp16/bf16 acceleration to gain |

Rules that follow from the table:

- A training run that is estimated to exceed about 60 minutes is reduced (fewer epochs,
  smaller window, subsampled vessels) before it is started. It is not left to run
  unbounded.
- A run estimated above about 2 hours is not run on this container. It moves to the GPU
  path, and the decision is logged as an ADR.
- Any data step that needs more than about 4 GB of RAM is rewritten in chunks. It is not
  given more memory, because the container has no swap.

## Commands used

```bash
uname -a
cat /etc/os-release
python3 --version
/root/.local/bin/uv --version
nproc
lscpu | grep "Model name"
free -h
df -h .
nvidia-smi                      # -> "command not found"
pandoc --version | head -1
node -v
convert -version | head -1
pdfinfo -v 2>&1 | head -1
/opt/pw-browsers/chromium-1243/chrome-linux64/chrome --version
npx --yes @marp-team/marp-cli@latest --version
curl -s -o /dev/null -w 'http_code=%{http_code} time=%{time_total}s\n' --max-time 15 https://aisdata.ais.dk/
curl -s -o /dev/null -w 'http_code=%{http_code} time=%{time_total}s\n' --max-time 15 http://aisdata.ais.dk/
curl -s --max-time 15 "http://aisdata.ais.dk/?prefix=2025-0" | head -c 300
curl -s --max-time 20 "http://aisdata.ais.dk.s3.amazonaws.com/?prefix=2025" | head -c 500
curl -s --max-time 20 "http://aisdata.ais.dk/?list-type=2&prefix=aisdk-2025" | head -c 500
curl -s -o /dev/null -w 'http_code=%{http_code} time=%{time_total}s\n' --max-time 10 https://pypi.org/simple/
curl -s -o /dev/null -w 'http_code=%{http_code} time=%{time_total}s\n' --max-time 10 https://download.pytorch.org/whl/cpu/
curl -s -o /dev/null -w 'http_code=%{http_code} time=%{time_total}s\n' --max-time 10 https://github.com
```
