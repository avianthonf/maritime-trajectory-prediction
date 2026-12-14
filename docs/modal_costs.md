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
| 2026-12-14 | GRU LR and batch sweep, pilot, 5 jobs × 15 epochs | T4 ($0.59/h) | 5 × 20 min | 0.98 | | | configs/sweeps/gru_lr_pilot.yaml |
