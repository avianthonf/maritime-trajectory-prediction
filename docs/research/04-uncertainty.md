# 04 - Uncertainty quantification for 2-D vessel trajectory forecasting

Scope: +10/+20/+30 min 2-D position forecasts (lat/lon or projected x/y), PyTorch GRU/LSTM seq2seq and Transformer models, CPU only. Target outputs: 50% and 90% prediction regions per horizon, calibrated.

Legend: **[verified]** = confirmed from a search result or abstract in this session. **[standard]** = textbook math, no link needed, re-derivable. **[unverified]** = claim not checked against a source.

---

## 0. Summary of what the literature supports

- A bivariate Gaussian head trained by NLL is the standard, cheap choice for trajectory regions, and it is what Social LSTM-style models use [verified: Alahi et al. 2016, https://openaccess.thecvf.com/content_cvpr_2016/html/Alahi_Social_LSTM_Human_CVPR_2016_paper.html; the bivariate-Gaussian-with-NLL description comes from a secondary review, https://arxiv.org/pdf/2505.18401].
- NLL-trained variance heads are known to be mis-calibrated and to stall on hard points; beta-NLL (Seitzer et al., ICLR 2022) is the fix to try first [verified: https://arxiv.org/abs/2203.09168].
- Post-hoc conformal recalibration of the region radius gives a finite-sample marginal coverage guarantee under exchangeability, and it is cheap [verified framework: https://arxiv.org/abs/2107.07511]. Exchangeability is violated by time-ordered AIS data, so split by vessel and use an adaptive variant if needed [verified: Gibbs & Candes, https://arxiv.org/abs/2106.00170].
- Lindemann et al. (2023) use conformal prediction around LSTM trajectory predictions for safe planning, which is direct precedent for trajectory regions [verified: https://arxiv.org/abs/2210.10254].
- Energy score / CRPS are the proper multivariate scores for evaluating regions and sample forecasts [verified: scoringrules library, https://scoringrules.readthedocs.io/en/latest/ and https://arxiv.org/pdf/1709.04743].

---

## 1. Bivariate Gaussian NLL heads

### 1.1 Parameterisation

For each horizon h in {10, 20, 30} min the network outputs five numbers:

- mean: $\mu = (\mu_x, \mu_y)$, unconstrained
- scales: $\sigma_x = \exp(s_x)$, $\sigma_y = \exp(s_y)$ with $s_\cdot$ the raw outputs (log-parameterised, so positive) [standard]
- correlation: $\rho = \tanh(r)$, in $(-1, 1)$ [standard]

Covariance:
$$
\Sigma = \begin{pmatrix} \sigma_x^2 & \rho\,\sigma_x\sigma_y \\ \rho\,\sigma_x\sigma_y & \sigma_y^2 \end{pmatrix}
$$

Equivalent Cholesky form (more stable, and it generalises to more outputs) [standard]:
$$
\Sigma = L L^\top,\quad L = \begin{pmatrix} \ell_{11} & 0 \\ \ell_{21} & \ell_{22}\end{pmatrix},\quad \ell_{11} = \exp(a),\ \ell_{22} = \exp(b),\ \ell_{21} = c
$$
Use the Cholesky form if you want to avoid computing $\det\Sigma$ from $\rho$ directly. The network then outputs $(\mu_x,\mu_y,a,b,c)$.

Rule of thumb: predict in a scaled frame (e.g. metres from the last observed position, divided by a constant such as 1000 m), so that the output magnitudes are O(1) [standard practice; not from a specific source].

### 1.2 Exact NLL

For one observation $y = (y_x, y_y)$:
$$
\mathcal{L}_{\text{NLL}} = -\log \mathcal N(y;\mu,\Sigma)
= \log(2\pi) + \log\sigma_x + \log\sigma_y + \tfrac12\log(1-\rho^2)
+ \frac{1}{2(1-\rho^2)}\left[z_x^2 - 2\rho z_x z_y + z_y^2\right]
$$
with $z_x = (y_x-\mu_x)/\sigma_x$ and $z_y = (y_y-\mu_y)/\sigma_y$. [standard]

Equivalently, with $d = y-\mu$: $\mathcal L = \log(2\pi) + \tfrac12\log\det\Sigma + \tfrac12 d^\top\Sigma^{-1}d$. [standard]

Sum (or mean) over horizons, batch, and sequence positions. Sum over horizons but normalise consistently across horizons if you want equal weight per horizon.

### 1.3 Numerical stability

- **Variance floor**: $\sigma \ge \sigma_{\min}$, e.g. $\sigma = \mathrm{softplus}(s)+\sigma_{\min}$ or $\exp(\mathrm{clamp}(s,\,\log\sigma_{\min},\,\log\sigma_{\max}))$. Use a floor in metres that is much smaller than typical AIS error but not zero [standard].
- **Clamp correlation**: $|\rho|\le 0.999$ (or $\tanh$ already bounds it). If you use $\rho$ directly, $1-\rho^2$ must stay positive [standard].
- **Cholesky over $\rho$**: avoids $\det\Sigma \le 0$ entirely; prefer it if the $\rho$ form is unstable [standard].
- **Compute in float32 with log-sum-exp style terms**; never compute $\exp$ of large quadratic forms. Clip the quadratic term (e.g. at 1e4) or gradient-clip (norm 1 to 5) [standard practice].
- **Beta-NLL** (Seitzer, Tavakoli, Antic, Martius, ICLR 2022; arXiv 2203.09168) [verified: https://arxiv.org/abs/2203.09168, https://iclr.cc/virtual/2022/poster/6755]. The loss for each sample is weighted by the detached variance raised to beta:
  $$
  \mathcal L_\beta = \mathrm{sg}\!\left[\sigma^2\right]^{\beta}\,\mathcal L_{\text{NLL}}, \qquad \beta\in[0,1]
  $$
  $\beta=0$ recovers NLL; $\beta=1$ down-weights high-variance points so the mean behaves like MSE at the limit. The paper reports that $\beta=0.5$ is a good starting point and that it is more robust to hyperparameters [verified from search snippet of the paper's abstract/conclusion]. For a 2-D Gaussian, use $\sigma^2 = \det\Sigma$ (or the mean of $\sigma_x^2,\sigma_y^2$) as the variance term [unverified: the paper is 1-D; the 2-D extension is our choice].
- **MSE warm-up**: train the mean with MSE (or the NLL with a fixed variance) for a few epochs, then switch on the variance. This is a common practice that the beta-NLL paper's motivation supports; treat the exact schedule as our choice [unverified as a named recipe].

### 1.4 Elliptical p-region

Under a well-specified bivariate Gaussian, the squared Mahalanobis distance $D^2 = d^\top\Sigma^{-1}d$ is $\chi^2_2$ [standard]. For a 2-D Gaussian the $\chi^2_2$ CDF is $1-e^{-x/2}$, so the Mahalanobis radius for a $p$-region is
$$
r_p = \sqrt{\chi^2_{2}(p)} = \sqrt{-2\ln(1-p)}.
$$
- $p=0.5$: $r = \sqrt{2\ln 2} \approx 1.1774$
- $p=0.9$: $r = \sqrt{2\ln 10} \approx 2.1460$

The region is $\{y : (y-\mu)^\top\Sigma^{-1}(y-\mu) \le r_p^2\}$, an ellipse with semi-axes $r_p\sqrt{\lambda_i}$ (eigenvalues of $\Sigma$) [standard].

Area: $A_p = \pi\, r_p^2 \sqrt{\det\Sigma}$ [standard]. For $p=0.5$: $A = \pi\,2\ln 2\,\sqrt{\det\Sigma}$; for $p=0.9$: $A = \pi\,2\ln 10\,\sqrt{\det\Sigma}$.

Use the Mahalanobis radius, not a $\pm k\sigma$ box, and remember that the region is the ellipse, not the marginal intervals.

### 1.5 Who uses it for trajectories

- Social LSTM (Alahi et al., CVPR 2016) predicts a bivariate Gaussian per step, trained by NLL [verified paper; output head per secondary review: https://arxiv.org/pdf/2505.18401].
- Capobianco et al. (AIS vessel prediction): the FUSION 2021 paper "Uncertainty-Aware Recurrent Encoder-Decoder Networks for Vessel Trajectory Prediction" (DOI 10.23919/FUSION49465.2021.9626839) [verified via search]; arXiv 2101.02486 (LSTM encoder-decoder, related) and arXiv 2205.05404 (epistemic and aleatoric uncertainty via Bayesian methods) [verified exist]. **Unverified**: whether their output is exactly a bivariate Gaussian; the search did not confirm it. Read the full text before citing the head.
- Trajectron++ (Salzmann et al., ECCV 2020) notes that recurrent models usually output a bivariate GMM for positions, and argues dynamics constraints are hard to impose on it [verified: https://arxiv.org/abs/2001.03093].

---

## 2. Mixture density networks

- Bishop (1994) "Mixture Density Networks", Aston NCRG technical report [verified: https://publications.aston.ac.uk/id/eprint/373; the report number is inconsistent across sources (NCRG/94/004 vs NCRG/4288), so cite it by title].
- Output: $K$ components with weights $\pi_k$ (softmax), means $\mu_k$, and covariances $\Sigma_k$. NLL is $-\log\sum_k \pi_k\mathcal N(y;\mu_k,\Sigma_k)$ [standard]. Use log-sum-exp.
- Multimodal trajectory prediction with a mixture or multi-hypothesis loss: Cui et al. 2019 (MTP loss, winner-takes-all over M hypotheses plus a classification term) [verified: https://arxiv.org/abs/1809.10732]. Trajectron++ also uses GMMs [verified above].

**Pros for our short horizons (10 to 30 min)**: captures multimodality such as turn vs straight, port approach vs anchorage. **Cons**: more parameters per horizon; with only ~a few thousand vessel-trajectories, components are easy to collapse or over-fit; mixture weights are hard to calibrate; the MTP-style winner-takes-all loss gives no direct probability for the true-value region. For 10 to 30 min AIS, motion is mostly unimodal (constant-course plus turns), so the bivariate Gaussian is usually enough. **Recommendation**: keep MDN as an ablation only.

**Coverage regions for a mixture**: no closed form in general. Options:
1. Monte Carlo highest-density region (HDR): draw $N$ samples (e.g. 20k) from the mixture, evaluate the log-density of each sample, take the $(1-p)$ quantile of the density values as threshold $\tau_p$, then the region is $\{y : \log f(y)\ge\tau_p\}$. Area is estimated from a grid or from a kernel-density estimate of the sampled points. [standard method; not from one specific source]
2. Sample-based coverage check: for a test point, its density rank among MC samples gives a p-value; use it to check calibration (see section 6).

---

## 3. Quantile regression and pinball loss

Pinball loss for quantile $\tau$: $\rho_\tau(u) = u\,(\tau - \mathbf 1[u<0])$ [standard].

Why awkward in 2-D: quantile regions are not defined by a single quantile of a 2-D vector. The usual options are:
- **Per-axis quantiles**: a box region from $\tau_{\text{lo}}$ and $\tau_{\text{hi}}$ per coordinate. Coverage of a box is not the product of marginal coverages unless errors are independent [standard].
- **Along-track / cross-track (rotated) quantiles**: predict the error in a frame aligned with the predicted heading (or with the current velocity), then take per-axis quantiles. This gives a rectangle aligned with the vessel's motion, which is physically sensible for AIS. Requires a heading estimate and a rotation per sample [standard; design suggestion].
- **Multivariate quantile regression** (depth-based, vector quantiles): research-grade, not worth it for this project [unverified: no source checked].

Conformalised quantile regression (Romano, Patterson, Candes, NeurIPS 2019) combines quantile regression with a conformal correction and gives valid intervals with shorter widths than plain split conformal in the 1-D case [verified: https://arxiv.org/abs/1905.03222]. It is 1-D, so per-axis use would be required.

Recommendation: do not use pinball loss as the primary 2-D method. It can be used per axis as a baseline.

---

## 4. MC dropout and deep ensembles

### 4.1 MC dropout
- Gal and Ghahramani (2016), "Dropout as a Bayesian Approximation" [verified: https://arxiv.org/abs/1506.02142]. Keep dropout on at inference, run $T$ stochastic forward passes, and compute the empirical mean and covariance of the predicted $\mu$ (and optionally average the Gaussian heads).
- **Cost**: $T$ forward passes. On CPU, a GRU/Transformer over short sequences makes $T=20$ to 50 cheap, but it multiplies latency. Use $T=20$ as a start [standard].
- **Calibration behaviour**: MC dropout epistemic spread is often too small and is not a calibrated predictive distribution on its own; combine with the aleatoric Gaussian head and then recalibrate with conformal [unverified: general observation; check against your own calibration curves].

### 4.2 Deep ensembles
- Lakshminarayanan, Pritzel, Blundell (2017), "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles" [verified: https://arxiv.org/abs/1612.01474]. Train $M$ networks with different seeds and proper scoring rules (NLL), and combine them.
- **Cost**: $M$ times training and inference. For $M=5$ on CPU, budget $5\times$ training time. Keep models small (GRU hidden 64 to 128, Transformer d_model 64) so this stays feasible [standard].

### 4.3 Combining with a Gaussian head
Two standard combinations:
1. **Mixture of Gaussians**: the ensemble prediction is the uniform mixture $\frac1M\sum_m \mathcal N(\mu_m,\Sigma_m)$. This is multimodal in general, and its HDR needs MC (section 2).
2. **Moment matching**: collapse to one Gaussian with
   $$
   \bar\mu = \frac1M\sum_m\mu_m,\quad \bar\Sigma = \frac1M\sum_m\left(\Sigma_m + (\mu_m-\bar\mu)(\mu_m-\bar\mu)^\top\right)
   $$
   [standard]. This keeps the elliptical region formulas from section 1.4 and is the simplest to use with conformal recalibration. **Recommended.**

Note on calibration: ensembles of NLL-trained models are often over-confident per member but, after moment matching, the spread-of-means term gives extra spread. Verify with coverage (section 6), not by assumption [unverified].

---

## 5. Conformal prediction

### 5.1 Split conformal, exact quantile

Given calibration scores $s_1,\dots,s_n$ (i.i.d., or exchangeable with the test point), and miscoverage $\alpha$, the finite-sample threshold is the $\lceil (n+1)(1-\alpha)\rceil$-th smallest score:
$$
\hat q = s_{(\lceil (n+1)(1-\alpha)\rceil)}, \qquad \mathbb P\big(Y_{n+1}\in C(X_{n+1})\big)\ \ge\ 1-\alpha,
$$
and if $\lceil(n+1)(1-\alpha)\rceil > n$ the threshold is $+\infty$ (region is unbounded) [verified: Angelopoulos & Bates, https://arxiv.org/abs/2107.07511; Lei et al. 2018 for regression, https://arxiv.org/abs/1604.04173]. Equivalently, quantile level $\lceil (n+1)(1-\alpha)\rceil/n$ of the empirical distribution of scores.

Example: $n=500$, $\alpha=0.1$: $\lceil 501\cdot0.9\rceil = 451$, so take the 451st smallest score.

### 5.2 Nonconformity scores for 2-D regions

Three options, all of which yield a region of the form $\{y : s(x,y)\le \hat q\}$:

(a) **Mahalanobis under the predicted Gaussian (recommended)**:
$$
s_i = \sqrt{(y_i-\mu_i)^\top\Sigma_i^{-1}(y_i-\mu_i)}.
$$
The region $\{y: s(x,y)\le\hat q\}$ is a scaled ellipse of the same shape as the predicted Gaussian. If the Gaussian is well-specified, $\hat q \approx r_{1-\alpha}$ and the result is the uncalibrated region. Conformal fixes the scale. Area $A = \pi\,\hat q^2\sqrt{\det\Sigma}$ [standard]. Multivariate Mahalanobis-type nonconformity scores have been used for split conformal regression [verified in part: Braun et al., https://arxiv.org/pdf/2507.20941, who say a similar score was proposed by Kuchibhotla (2020) for split conformal; Kuchibhotla link unverified]. Braun et al. also argue that a Mahalanobis score under a learned local covariance handles heteroscedasticity [verified from snippet].

(b) **Euclidean radius (circle)**: $s_i = \|y_i-\hat\mu_i\|_2$. Model-free; works for the constant-velocity baseline without any covariance. Region is a circle of radius $\hat q$; area $\pi\hat q^2$. Less sharp than (a) when errors are anisotropic (along-track vs cross-track). [standard]

(c) **Per-axis (box)**: $s_i = \max(|e_{x,i}|/\hat\sigma_{x,i},\ |e_{y,i}|/\hat\sigma_{y,i})$ with the marginal scales. Simple, but box regions are wider than ellipses for the same coverage [standard].

For the 90% case the ellipse gives the smallest area among (a) to (c) when the Gaussian shape is roughly right, which is the sharpness criterion in section 6.

### 5.3 Per-horizon calibration

Calibrate separately for each horizon $h\in\{10,20,30\}$ min, because the error scale grows with $h$ and each horizon has its own $\hat q_h$. Use separate calibration sets per horizon, or one calibration set with horizon-indexed scores [standard].

Note: the same score distribution across horizons can be pooled only if you normalise by the predicted $\Sigma_h$ (as in (a)). Pooling is then optional; report per-horizon results either way.

### 5.4 Coverage guarantee and why grouped AIS data weakens it

- Guarantee: under exchangeability of calibration and test scores, marginal coverage $\ge 1-\alpha$ [verified: https://arxiv.org/abs/2107.07511].
- Problems here:
  1. **Time dependence**: consecutive AIS messages are strongly correlated. Exchangeability is violated across time, although the marginal guarantee can still hold approximately if the calibration set is a random sample of windows across the same regime.
  2. **Within-vessel dependence**: windows from one vessel are correlated. Split by vessel (vessel-disjoint train / calibration / test) so the calibration set is independent of the test vessels. This is the grouping the project already plans.
  3. **Distribution shift**: seasons, traffic density, and route changes shift the error scale over time.
- Mitigations:
  - Use a vessel-disjoint calibration set and a temporally separated test set. [standard]
  - **Adaptive conformal inference (ACI)**: Gibbs and Candes (NeurIPS 2021, arXiv 2106.00170) update the miscoverage level online, $\alpha_{t+1}=\alpha_t+\gamma(\alpha-\mathrm{err}_t)$, and give long-run coverage without exchangeability [verified: https://arxiv.org/abs/2106.00170]. Useful only if you have an online stream; for a batch evaluation, use it as a sensitivity check.
  - Conformal for time-series multi-horizon forecasting: Stankeviciute, Alaa, van der Schaar (NeurIPS 2021, "Conformal Time-series Forecasting") extends inductive conformal to multi-horizon RNN forecasts with guarantees, with code at https://github.com/kamilest/conformal-rnn [verified: NeurIPS proceedings URL https://proceedings.neurips.cc/paper/2021/hash/312f1ba2a72318edaaa995a67835fad5-Abstract.html; arXiv listing not found].
  - Lindemann et al. (2023) apply conformal prediction to LSTM trajectory predictions for planning, using offline trajectory data [verified: https://arxiv.org/abs/2210.10254]. Their union-bound over time steps is noted as conservative, which motivated adaptive variants [verified from snippet].

### 5.5 Nonconformity scores for Gaussian heads: calibrated scaling of an NLL head

Because the score in (a) is the Mahalanobis distance, a simple and effective "conformalised NLL" is a single scalar scaling of $\Sigma$: $\tilde\Sigma = \hat q^{\,2}\,\Sigma$ with $\hat q$ the conformal quantile of the ratio. This is the same as (a) and keeps the NLL-learned shape. [standard derivation]

---

## 6. Evaluation

### 6.1 Empirical coverage per horizon
For each horizon and nominal level $p\in\{0.5, 0.9\}$:
$$
\widehat{\mathrm{Cov}}_{h,p} = \frac1N\sum_i \mathbf 1\left[ y_{i,h}\in R_{h,p}(x_i)\right].
$$
Report with a binomial standard error $\sqrt{p(1-p)/N}$ [standard]. Keep per-vessel or per-route breakdowns as well, since vessel-level coverage matters for the claim.

### 6.2 Reliability / calibration curve for regression
Sweep nominal levels $p\in\{0.05,0.10,\dots,0.95\}$, compute radius $r_p$ (section 1.4), plot empirical coverage vs $p$ [standard]. A calibrated model lies on the diagonal. Kuleshov, Fenner, Ermon (ICML 2018) propose exactly this recalibration and calibration-error view for regression with a Platt-style recalibration [verified: https://arxiv.org/abs/1807.00263].

### 6.3 Sharpness
- Mean ellipse area $\bar A_p = \frac1N\sum_i \pi\, r_p^2\sqrt{\det\Sigma_i}$ (for the Gaussian region) [standard].
- Report in km^2 and also the median area, because it is skewed.

### 6.4 NLL and proper scores
- NLL on the test set (Gaussian: section 1.2). Proper and comparable across models [standard].
- **CRPS** and **energy score**: energy score for a multivariate forecast $F$ and observation $y$ is $\mathrm{ES}(F,y)=\mathbb E\|X-y\| - \tfrac12\mathbb E\|X-X'\|$, with $X,X'\sim F$ independent [standard]. For a Gaussian you can sample $N\approx 1000$ draws, or use the closed forms if the library provides them.
- Libraries: **scoringrules** (Python; NumPy, JAX, and PyTorch backends; CRPS and Energy Score) [verified: https://scoringrules.readthedocs.io/en/latest/, paper https://arxiv.org/pdf/1709.04743]. The exact Python energy-score function name and signature were **not** confirmed in this session; check the reference page before coding. The original ensemble CRPS/energy code lineage is properscoring [verified: scoringrules docs mention it].

### 6.5 PIT histogram
For a Gaussian, the marginal PIT per coordinate is $u_{i,k}=\Phi\big((y_{i,k}-\mu_{i,k})/\sigma_{i,k}\big)$ (ignoring correlation); a calibrated model gives uniform $u$ [standard]. Use the marginal PIT per axis and the Mahalanobis-based PIT, $u_i = F_{\chi^2_2}(D_i^2) = 1-\exp(-D_i^2/2)$, which should be uniform for a calibrated bivariate Gaussian [standard, derived from section 1.4].

### 6.6 Reporting table (suggested)

| Model | Horizon | Cov@50 | Cov@90 | Mean area 50% (km^2) | Mean area 90% (km^2) | NLL | Energy score |
|---|---|---|---|---|---|---|---|
| CV + conformal (circle) | 10/20/30 | | | | | n/a | |
| Kalman (cov) | | | | | | | |
| GRU Gaussian + conformal | | | | | | | |
| LSTM Gaussian + conformal | | | | | | | |
| Transformer Gaussian + conformal | | | | | | | |
| Ensemble (M=5) + conformal | | | | | | | |

---

## 7. Recommendation for our project

**Design (per horizon h in {10,20,30} min)**

1. Models (GRU, LSTM, Transformer seq2seq, PyTorch, CPU) output a bivariate Gaussian per horizon: $(\mu, \log\sigma_x, \log\sigma_y, \rho=\tanh(\cdot))$ or the Cholesky form.
2. Train with **beta-NLL** (beta = 0.5 as the starting point) after a short MSE warm-up on the mean [verified beta value; warm-up is our choice].
3. Hold out a **vessel-disjoint** calibration set (and a separate test set, time-separated if possible).
4. **Split conformal recalibration** of the Mahalanobis radius per horizon: compute scores $s_i$ on calibration samples, take $\hat q_{h,p}$ at level $\lceil(n+1)p\rceil/n$ for $p\in\{0.5,0.9\}$, and output the scaled ellipse $\{y:(y-\mu)^\top\Sigma^{-1}(y-\mu)\le \hat q^2\}$ with area $\pi\hat q^2\sqrt{\det\Sigma}$.
5. Optional: **5-member ensemble** with moment matching (section 4.3). Start with the single model; add the ensemble only if time allows and it improves NLL or energy score on the calibration set.
6. **MC dropout** as an optional cheap alternative to the ensemble (T=20 passes); not required.
7. **Baselines**:
   - Constant velocity (CV): point forecast only; use **Euclidean conformal circles** (option 5.2b) on CV residuals, calibrated per horizon. The circle is a valid region with the same guarantee.
   - Kalman filter: the propagated predictive covariance $P_{h}$ from the filter is already a Gaussian; use it directly for the ellipse, and apply conformal recalibration to the same Mahalanobis scores to fix over/under-confidence. Use the same calibration split.
8. **Evaluation**: empirical coverage at 50% and 90% per horizon (with binomial SE), coverage curve over p in 0.05 to 0.95, mean and median region area, NLL, energy score (or CRPS on samples), and a PIT histogram for each model.
9. Report that the guarantee is **marginal** and assumes exchangeability between the vessel-disjoint calibration set and test vessels; mention ACI (Gibbs and Candes) as the adaptive variant if you evaluate on a time-ordered stream.

### 7.1 Conformal step pseudocode (numpy, one horizon)

```python
import numpy as np

def conformal_radius(mu_cal, Sig_cal, y_cal, alpha):
    # mu_cal (n,2), Sig_cal (n,2,2), y_cal (n,2): calibration predictions and truths
    d = y_cal - mu_cal
    s = np.sqrt(np.einsum('ni,nij,nj->n', d, np.linalg.inv(Sig_cal), d))  # Mahalanobis scores
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))           # finite-sample rank
    return np.inf if k > n else np.sort(s)[k - 1]     # q_hat

def region_area(Sig, r):                               # Sig: (2,2) for one forecast
    return np.pi * r**2 * np.sqrt(np.linalg.det(Sig))

def covered(mu, Sig, y, r):                            # mu,y (n,2); Sig (n,2,2)
    d = y - mu
    return np.einsum('ni,nij,nj->n', d, np.linalg.inv(Sig), d) <= r**2

# usage, per horizon h and level p in {0.5, 0.9}; alpha = 1 - p
# r = conformal_radius(mu_cal[h], Sig_cal[h], y_cal[h], alpha=0.5)
# cov = covered(mu_test[h], Sig_test[h], y_test[h], r).mean()
```

Note: `np.inf` when there are too few calibration points for the rank (k > n); enlarge the calibration set rather than report an infinite region.

---

## 8. What I could not verify

- Angelopoulos & Bates (2021) multivariate ellipsoidal conformal regions: the search did not find this from Angelopoulos. The Mahalanobis-score result is from Braun et al. (arXiv 2507.20941) and related papers instead.
- Kuchibhotla (2020) split-conformal multivariate score: cited second-hand via Braun et al. and the "Conformal Uncertainty Sets" paper (arXiv 2105.14957); original not opened.
- Vovk, Gammerman, Shafer (2005) book: not linked here; cite from memory only, **unverified** link.
- Social LSTM exact correlation parameterisation: confirmed only from a secondary review (arXiv 2505.18401); read the CVPR PDF before quoting formulas.
- Capobianco et al. output head (bivariate Gaussian or otherwise): not confirmed. Open the FUSION 2021 PDF or arXiv 2205.05404.
- Trajectron++ GMM details: abstract only.
- Cui et al. MTP loss exact equations: taken from search snippet.
- Stankeviciute et al. arXiv version: NeurIPS proceedings verified; no arXiv ID found.
- scoringrules Python energy-score function signature: not confirmed; check https://scoringrules.readthedocs.io/en/latest/.
- Beta-NLL 2-D extension (variance term $\det\Sigma$ vs a per-axis form): our choice, not in the paper (which is 1-D).
- MSE warm-up schedule: a common practice, not sourced as a named recipe.
- Bishop 1994 report number: sources disagree (NCRG/94/004 vs NCRG/4288); cite by title.
- Claims about MC dropout and ensemble calibration on trajectory data: general observations, not checked against trajectory benchmarks.
- Multivariate quantile regression (vector quantiles): not researched.
- Gal & Ghahramani MC dropout conformal combination: no source; design choice.
- Lei et al. 2018 is verified via search snippet only; the full text was not opened.
