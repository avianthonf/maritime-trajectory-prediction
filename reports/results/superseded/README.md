# Superseded results

These results came from the earlier build `b8df54efb1b3` (`configs/data.yaml`, split mode `vessel_date`, ADR 0008). They are kept for the record. The report does not use them, and their numbers are not comparable with the current build's, because the test windows, vessels and days differ.

They are superseded, not leaky. That build also gave each vessel (MMSI) exactly one split, by hash, so no vessel was in both train and test, and its test days (23 to 28 March) came after its training days. It was replaced for two reasons:

- Its date rule kept a window only when the whole window lay inside its vessel's date block. That labelled 571,549 of 1,113,614 windows (51 %) "none" and left 175 test and 78 calibration vessels (ADR 0026).
- The current build `773ce47f2150` splits by vessel only, keeps every window, and has 417 test vessels (ADR 0026).

The no-overlap claim comes from the code path, not from a recount. The vessel rule is `vessel_group` in `src/aistraj/data/splits.py`, and the pipeline runs `check_no_leakage` before it writes split files (`src/aistraj/data/pipeline.py`, as at commit `cb62465`). The data of build `b8df54efb1b3` are not in this checkout. The IMO twin check (ADR 0045) was not run on this build.

The superseded ablation and transfer results were computed on data hash `9833a8b56777` (their `meta.json`), the SHA-256 of `calib.npz` and `test.npz` in build `b8df54efb1b3/main`.

- `ablations/`: the first ablation study, run at reduced scale (`configs/eval_ablations.yaml`, commit `cb62465`). The vessel-only ablations that replace it are in `reports/results/ablations_v2/`.
- `transfer/`: the transfer-learning experiment (ADR 0016, `configs/eval_transfer.yaml`, 8 test vessels). It was re-run on the vessel-only build; see `reports/results/transfer_v/` (ADR 0040).

The current build is `773ce47f2150`. Each folder's `meta.json` names the build it was made from.
