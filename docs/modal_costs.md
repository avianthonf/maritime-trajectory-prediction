# Modal cost ledger

Budget: $30 free credit in total. **Hard cap $25** for the whole project, with $5 kept in
reserve. Never add a card or change billing.

Log the estimate before each run (GPU price per hour × function timeout), then the actual cost
after it. Read the actual cost from the Modal dashboard (Usage) or the CLI. Stop and report if
the running total plus the next estimate would pass $25.

| Date | Run | GPU | Timeout | Estimate ($) | Actual ($) | Running total ($) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-14 | Auth smoke test: `torch.cuda.is_available()` | T4 ($0.59/h) | 2 min | 0.02 | <0.01 (billing summary shows $0.00) | <0.01 | Returned `cuda: True, Tesla T4`. Client needs `modal[api-proxy-support]` behind the agent proxy. |
