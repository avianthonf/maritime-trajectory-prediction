# 0011. Loss and probabilistic head

- Status: Accepted
- Date: 2026-12-13

## Context

The models must give a position and an uncertainty region for each of +10, +20 and +30 min
(`CLAUDE.md`). Research note 04 (section 0) reports that a bivariate Gaussian trained by
negative log-likelihood is the standard low-cost choice for trajectory regions, as in Social
LSTM (<https://openaccess.thecvf.com/content_cvpr_2016/html/Alahi_Social_LSTM_Human_CVPR_2016_paper.html>).
NLL-trained variance heads can be miscalibrated and can stall on hard points, and beta-NLL
(<https://arxiv.org/abs/2203.09168>) is the usual fix. At 10-30 min vessel motion is mostly
unimodal, so a mixture head is not needed (research note 04, section 2).

## Options considered

1. **MSE only.** Gives a position with no uncertainty. Used as the ablation baseline.
2. **Bivariate Gaussian with NLL** (chosen). One Gaussian per horizon. Source:
   <https://openaccess.thecvf.com/content_cvpr_2016/html/Alahi_Social_LSTM_Human_CVPR_2016_paper.html>
3. **Beta-NLL** (<https://arxiv.org/abs/2203.09168>). Down-weights high-variance points.
   Run as an ablation, with beta 0.5.
4. **Mixture density network** (Bishop 1994, <https://publications.aston.ac.uk/id/eprint/373>).
   Multimodal, but more parameters per horizon, and mixture weights are hard to calibrate
   with few vessels (research note 04, section 2). Rejected for the main model.
5. **Per-axis quantile loss** (pinball). Gives boxes, not ellipses, and is one-dimensional
   per axis (research note 04, section 3). Rejected.

## Decision

- Per horizon, the network outputs (mu_x, mu_y, log sigma_x, log sigma_y, rho), with
  rho = 0.99 * tanh(.) so the covariance stays positive definite.
- Loss: Gaussian NLL, preceded by a **2-epoch MSE warm-up** on the mean.
- Variance floor: sigma >= 1 m.
- Loss ablation: **MSE only vs NLL vs beta-NLL (beta 0.5)**.

## Why

- A Gaussian gives an elliptical region directly, and conformal calibration (ADR 0012) can
  rescale it. The NLL head is the common choice for AIS and for trajectory regions.
- The warm-up stops the variance head from fitting noise before the mean is useful.
- The rho bound and the sigma floor keep the NLL finite. This is a numerical guard, not a
  modelling claim.
- Beta-NLL is tested rather than assumed, because the literature reports both gains and
  losses on NLL heads.

## Consequences

- The Gaussian's calibration is not assumed. Conformal recalibration (ADR 0012) fixes the
  scale, and the report shows the coverage before and after.
- Beta-NLL was published for one-dimensional regression. Its two-dimensional form uses the
  determinant of the covariance as the variance term, which is our choice
  (research note 04, section 1.3).
- The MSE warm-up length is our choice. It is not a named published recipe
  (research note 04, section 8).
