# 0026. Vessel-only split mode

- Status: Accepted
- Date: 2026-12-14

## Context

ADR 0008 assigns each vessel to train, validation or test by an MMSI hash, and also keeps
a window only when its whole span lies in the date block of the vessel's group (train
1-18 March, validation 19-22, test 23-28). A window that fails the date test gets the label
"none" and is dropped. The main build (`b8df54efb1b3`, `meta.json`) shows the cost:

- 1,113,614 windows were built, of which 571,549 (51 %) are "none".
- 542,065 windows are labelled: train 475,991, validation-early-stop 13,417, calibration
  15,558, test 37,099.
- The test set has 175 vessels and the calibration set has 78 vessels over four days.

The date test does not protect against the leakage that ADR 0008 is about. Leakage comes
from a vessel appearing on both sides of the split, and the vessel hash already prevents
that. The date test only adds a temporal separation, which is a different question: whether
the model generalises to later traffic. That question is still worth asking, but it needs a
separate evaluation on a later month (planned GPU item), not a discard of half the data
inside one month.

Research note 02 cites a 2026 leakage study that found vessel sharing between train and test
lowers the one-hour error of absolute-position models by 23-30 %
(<https://arxiv.org/abs/2609.25827>). That study is the reason vessel disjointness is kept.

## Options considered

1. **Vessel and date split (ADR 0008, `vessel_date`).** Vessel-disjoint and time-separated,
   but 51 % of windows are discarded and the test and calibration sets are small.
2. **Vessel-only split (`vessel`, chosen).** Every window is labelled by its vessel's hash,
   with no date test. Vessel-disjoint as before. Windows keep their own day, so the splits
   share days.
3. **Chronological split (train before, test after).** Test vessels still appear in train, which
   the leakage study above shows is optimistic. TrAISformer used a chronological split with
   shared vessels (<https://arxiv.org/html/2109.03958v4>).
4. **Random window split.** Leaks vessels and overlapping windows. Rejected as in ADR 0008.

## Decision

- Add `split.mode` to `configs/data.yaml` with two values: `vessel_date` (the existing
  behaviour, and the default so existing configs keep their meaning) and `vessel` (new).
- In `vessel` mode, a single SHA-256 hash of the MMSI (in its own namespace, so it is not
  correlated with the `vessel_date` groups) gives one of four window splits by cumulative
  thresholds:

  | Split | Share of vessels | Role |
  |---|---|---|
  | `train` | 70 % | model fitting |
  | `val_es` | 5 % | early stopping (ADR 0020) |
  | `calib` | 10 % | conformal calibration (ADR 0012) |
  | `test` | 15 % | reported results |

- The main build uses the new mode in `configs/data_vessel.yaml`. No window is labelled
  "none" in this mode.

## Why

- **Shares.** Train 70 % and test 15 % are the shares of ADR 0008, so the model and test
  vessel fractions do not change. ADR 0008 gives validation 15 %, halved into early-stopping
  and calibration, so each half is 7.5 % today. The new split moves calibration up to 10 %
  and early stopping down to 5 %. Calibration needs many windows, not many days: the
  coverage guarantee in ADR 0012 depends on the size of the calibration set, and the old
  78 calibration vessels were too few. Early stopping needs a validation set, not a large
  one, so the 2.5 points it gives up go to calibration. The hash puts every vessel in
  exactly one of the four splits, so the halves stay vessel-disjoint.
- **Vessel-only.** It recovers the windows that the date test discards. The leakage that
  matters is vessel sharing, and this mode keeps it at zero.
- **Keeping `vessel_date`.** Existing reports, ablations and cached data refer to it. It is
  kept as an option so the old numbers can be reproduced.

## Consequences

- About twice as many labelled windows as before, and more test and calibration vessels.
  The exact counts are in the build's `meta.json` and the commit that records the build.
- Same-day weather and traffic are shared by all splits. A storm on a given day affects
  train and test windows alike. This is a mild leakage risk: the test error is an estimate
  for unseen vessels in the same month, and it may be optimistic compared with a test on a
  later month. The report must say so, and temporal generalisation must be tested on a later
  month (planned GPU item).
- Windows are not spread evenly over vessels, so the window share of a split differs from
  its vessel share. The counts of both are recorded per split in `meta.json`.
- The config hash of `configs/data.yaml` is unchanged (`b8df54efb1b3`). `split.mode` and
  `split.vessel_shares` are left out of the hash while they hold their defaults, so the
  previous build folder `data/processed/b8df54efb1b3/` stays valid. A non-default mode
  (`configs/data_vessel.yaml`) hashes differently. A test pins both hashes.
- Sanity checks from `CLAUDE.md` (h) still apply: error must grow with the horizon, and
  coverage on the test set must be checked after calibration. A result that looks too good
  is first checked for leakage.
