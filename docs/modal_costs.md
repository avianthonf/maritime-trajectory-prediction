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
| 2026-12-14 | Converged training seed 0: GRU, LSTM, Transformer, TCN, GRU+MDN on vessel build (800k train windows) | T4 ($0.59/h) | 5 × 150 min | 7.38 | | | configs/sweeps/main_seed0.yaml. Expected about $3.5 (GRU/LSTM/MDN ~1.5 h, Transformer/TCN faster). Running total + estimate = 7.7, under $25. |
| 2026-12-14 | Ablations v2: 7 arms × 3 seeds, 300k windows, 20 epochs | T4 ($0.59/h) | 21 × 50 min | 10.33 | | | configs/sweeps/ablations_v2.yaml. Expected about $4 (~19 min each). Running total 0.35 + open estimates 7.38 + 10.33 = 18.06, under $25. |
