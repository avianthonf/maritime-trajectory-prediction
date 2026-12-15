# Superseded results

These results came from the earlier window-level build `b8df54efb1b3`. In that build, windows from one vessel could fall in both train and test. They are kept here for the record only. The report does not use them.

- `ablations/`: the first ablation study, run at reduced scale (`configs/eval_ablations.yaml`, commit `cb62465`). The vessel-only ablations that replace it are in `reports/results/ablations_v2/`.
- `transfer/`: the transfer-learning experiment (ADR 0016, `configs/eval_transfer.yaml`). It was re-run on the vessel-only build; see `reports/results/transfer_v/` (ADR 0040).

The current build is `773ce47f2150`, which splits by vessel (ADR 0026). Each folder's `meta.json` names the build it was made from.
