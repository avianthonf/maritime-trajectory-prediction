# Modal cost ledger

Budget: $30 free credit in total. **Hard cap $25** for the whole project, with $5 kept in
reserve. Never add a card or change billing.

Log the estimate before each run (GPU price per hour × function timeout), then the actual cost
after it. Read the actual cost from the Modal dashboard (Usage) or the CLI. Stop and report if
the running total plus the next estimate would pass $25.

| Date | Run | GPU | Timeout | Estimate ($) | Actual ($) | Running total ($) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-14 | Auth smoke test: `torch.cuda.is_available()` | T4 ($0.59/h) | 2 min | 0.02 | <0.01 (billing summary shows $0.00) | <0.01 | Returned `cuda: True, Tesla T4`. Client needs `modal[api-proxy-support]` behind the agent proxy. |
| 2026-12-14 | Runner smoke: GRU, pilot build, 2 epochs | T4 ($0.59/h) | 15 min | 0.15 | 0.02 (metered, all runs so far) | 0.02 | 24.6 s/epoch on 106k windows (373,925 params); 50 s wall for 2 epochs. Image build, volume checkpoints and download all worked. Tests image build, volume checkpoints, download; measures s/epoch |
| 2026-12-14 | GRU LR and batch sweep, pilot, 5 jobs × 15 epochs | T4 ($0.59/h) | 5 × 20 min | 0.98 | 0.33 | 0.35 | configs/sweeps/gru_lr_pilot.yaml. Best val ADE 665 to 680 m for all five, inside the noise of a 2,949-window pilot val set; s/epoch 20 (b256) vs 17 (b1024). Kept batch 256, lr 1e-3. |
| 2026-12-14 | Profile of GRU train step (bs 256 and 1024) | T4 ($0.59/h) | 5 min | 0.05 | ~0 | 0.35 | Failed at container start (the scratch script read a local path); containers crash-looped until the app was stopped by hand. No GPU work ran. Lesson: wrap every `modal run` in `timeout` and check the app list after it. |
| 2026-12-14 | Converged training seed 0: GRU, LSTM, Transformer, TCN, GRU+MDN on vessel build (800k train windows) | T4 ($0.59/h) | 5 × 150 min | 7.38 | 4.09 | 4.44
| 2026-12-14 | Ablations v2: 7 arms × 3 seeds, 300k windows, 20 epochs | T4 ($0.59/h) | 21 × 50 min | 10.33 | 4.40 | 8.84
| 2026-12-14 | Converged training seeds 1 and 2: same five models and recipe | T4 ($0.59/h) | 10 × 150 min | 8.20 (worst case at timeout 14.75) | 7.79 | 16.63 | configs/sweeps/main_seeds12.yaml. Seed 0 used 6.18 GPU-h; metered cost ran about $0.66 per GPU-h with start-up. Worst-case total 8.84 + 14.75 = 23.59, under the $25 cap. |
| 2026-12-15 | VES-3 TrAISformer probe: 1 epoch, 100k windows, seconds per epoch | T4 ($0.59/h) | 15 min | 0.15 | ~0.02 (72 s wall) | 16.65 | 51 s/epoch on 100k windows, 3,522,090 params; greedy val ADE 702 m after 1 epoch. GPU path works. |
| 2026-12-15 | VES-3 TrAISformer seed 0, 800k windows, up to 30 epochs, patience 4 | T4 ($0.59/h) | 240 min | 2.36 (metered worst ~2.64) | 2.52 (billing summary 19.31 minus 16.79) | 19.31 | Ran 30 of 30 epochs (stop_reason completed, resumed once at epoch 17), 441 s/epoch; best val NLL 1.645 at epoch 29, val ADE 572 m. The running total is now the metered figure from `modal billing summary`. |
| 2026-12-15 | VES-3 TrAISformer prediction throughput benchmark: 16,384 windows per split (calib, test), 16 samples, interim seed-0 checkpoint | T4 ($0.59/h) | 15 min | 0.15 | ~0.14 (13 min wall incl. image build) | 16.79 | Measured 19.4 ms/window (calib) and 19.6 ms/window (test) at 16 samples. Full calib+test (266,477 windows) is about 87 min, so the full run needs a 110-minute timeout, not 60. |
| 2026-12-15 | VES-3 TrAISformer prediction: calib + test (266,477 windows), 16 samples, best seed-0 checkpoint | T4 ($0.59/h) | 110 min | 1.08 (metered worst ~1.21) | 1.09 (billing 20.40 minus 19.31; includes the outside-resume app in the row below, which cannot be split out) | 20.40 | Resumable in parts of 16,384 windows. Worst case 19.31 + 1.21 = 20.52, under $25. |
| 2026-12-15 | VES-3 TrAISformer outside resume: app ap-9Rw0J5rEHKG2zRNj32WJ29 (21:50–21:58 UTC) | not logged | not logged | not logged (launched by another session) | included in the row above | 20.40 | Launched on the same Modal account by another Claude session working on this project, not by the session that keeps this ledger. No estimate was logged by its launcher before it ran. Its cost is inside the metered billing delta of the calib + test row (20.40 minus 19.31 = 1.09) and cannot be split from that row. |
| 2026-12-15 | VES-3 TrAISformer prediction resume: last test part (part 009) and merge | T4 ($0.59/h) | 30 min | 0.30 (30 min × $0.59/h = 0.295; metered worst ~0.33) | 0.03 (billing 20.43 minus 20.40) | 20.43 | The first 110-min run and an outside resume (app ap-9Rw0J5rEHKG2zRNj32WJ29, 21:50–21:58 UTC) left 9 of 10 test parts. Metered total before this run is $20.40. Worst case 20.40 + 0.33 = 20.73, under $25. |
| 2026-12-16 | Billing check after merge (no new run): `uv run modal billing summary`, metered cost 20.45 | - | - | - | 0.02 (billing 20.45 minus 20.43) | 20.45 | Read-only check; the 0.02 gap is the volume and storage accrual since the last read. |
