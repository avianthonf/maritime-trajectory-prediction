# Prior work: AIS vessel trajectory prediction (10–30 min horizons, deep sequence models vs baselines)

Compiled 2026-12-13. Every number below was read from the paper text or the repository file named next to it. Anything I could not confirm is marked **unverified**. Units are kept as the source reports them (nmi, km, m); conversions are noted where I made one.

Local copies used for verification:
- TrAISformer repo (shallow clone, git HEAD dated 2023-06-18): `/home/user/cia-oceanix/traisformer`
- GeoTrackNet repo (shallow clone, last commit 2020-10-05): `/home/user/cia-oceanix/geotracknet`

---

## 1. TrAISformer (Nguyen & Fablet)

- **Citation:** Duong Nguyen, Ronan Fablet. "TrAISformer – A Transformer Network with Sparse Augmented Data Representation and Cross Entropy Loss for AIS-based Vessel Trajectory Prediction." arXiv:2109.03958 (v1 Sep 2021, v4 Jan 2024). Related DOI 10.1109/ACCESS.2024.3349957 (IEEE Access, per the arXiv abstract page). Abstract page: https://arxiv.org/abs/2109.03958 . HTML: https://arxiv.org/html/2109.03958v4 . Repo: https://github.com/CIA-Oceanix/TrAISformer
- **Code licence:** CeCILL-C. Verified from the `LICENSE` file in the local clone (file header "CeCILL-C FREE SOFTWARE LICENSE AGREEMENT"). Source files also carry "Licensed under the CECILL-C License" headers (`config_trAISformer.py`). **Unverified:** the GitHub API licence/`pushed_at` fields. The GitHub API was blocked for this session (the repo is readable via git only), so I did not check GitHub's licence badge.
- **Dataset and region:** Danish Maritime Authority (DMA) AIS, cargo and tanker vessels, 1 Jan – 31 Mar 2019. Region of interest (55.5°N, 10.3°E) to (58.0°N, 13.0°E). Pre-processing follows the GeoTrackNet `csv2pkl.py`; the paper's pre-processing includes splitting voyages at gaps longer than 2 h, dropping voyages shorter than 20 points or 4 h, and removing abnormal messages (paper §IV-A). A processed set ships in the repo at `data/ct_dma/` (`ct_dma_{train,valid,test}.pkl`, columns `[lat, lon, sog, cog, unix_ts, mmsi]`, per the README).
- **Task setup:**
  - Sampling: "we fix the time step at 10 minutes" (paper, §III). The eval code also assumes 6 steps per hour.
  - History: T = 3 h (paper: "historical sequence length T was set to 3 hours").
  - Horizon: paper evaluates 1, 2, 3 h and says the horizon L goes "up to 15 hours". The released eval script (`trAISformer.py`) computes `max_seqlen = init_seqlen + 6*4`, so it scores 18 input steps and 24 predicted steps (4 h) and plots against hours.
  - Training: `max_seqlen=120` steps (20 h), `init_seqlen=18`, `min_seqlen=36` (`config_trAISformer.py`).
- **Four-hot representation (paper §III-A, eq. 3; code `models.py`):** each of lat, lon, SOG, COG is discretised into N bins and one-hot encoded; the four one-hot vectors are concatenated into h_t ("four-hot"). Config bin counts: lat 250, lon 270 over a 2.5° range (so **0.01° ≈ 0.6 nmi ≈ 1.1 km per lat bin**), SOG 30, COG 72. The paper estimates the approximation error at about 0.15 nmi for a 0.01° resolution (§III-B). Embedding size per field: 256/256/128/128 (sum 768), 8 layers, 8 heads, minGPT-derived transformer.
- **"Sparse augmented" part (code `models.py`, `blur` block):** each field's predicted probabilities are smoothed by a fixed 1-D conv (kernel 3, replicate padding, not learned), applied `blur_n = 2` times, and an NLL on the blurred distribution is added to the plain cross-entropy (`blur_loss_w = 1.0`). So the target is spread over neighbouring bins.
- **Loss:** per-field cross-entropy over bins (`F.cross_entropy` for SOG, COG, lat, lon) plus the blurred NLL term.
- **Sampling and metric (code `trAISformer.py`, `trainers.py`, `utils.py`):** 16 stochastic samples per sequence (`n_samples=16`, `top_k=10`, `r_vicinity=40`, `sample_mode=pos_vicinity`). The error per sample is the haversine distance (R = 6371 km; the code reports km, the paper reports nmi). The code takes the **minimum over the 16 samples** per trajectory (best-of-N) and averages over sequences per step. The paper states it "reported the best result" with N = 16 (§IV-B). So TrAISformer's headline numbers are best-of-16, not single-sample.
- **Reported results (paper Table I, mean prediction error in nmi, best-of-16):**

  | Model | 1 h | 2 h | 3 h |
  |---|---|---|---|
  | LSTM_seq2seq | 5.83 | 8.39 | 11.64 |
  | Conv_seq2seq | 4.23 | 6.77 | 9.66 |
  | LSTM_seq2seq_att | 3.35 | 6.41 | 9.65 |
  | Clustering_LSTM_seq2seq_att [18] (tankers only, subset) | 0.78 | 1.93 | 3.66 |
  | GeoTrackNet [45] | 0.72 | 1.59 | 2.67 |
  | **TrAISformer** | **0.48** | **0.94** | **1.64** |
  | TrAISformer_No-Stoch | 1.28 | 2.88 | 5.02 |

  Table II (ablation, nmi, 1/2/3 h): standard transformer on [lat, lon, SOG, COG] with MSE loss, no embedding and no four-hot: 4.75 / 8.36 / 11.40. The paper's own 2-hour claim: "41% better than the second best model GeoTracknet".
  The abstract claims "average prediction performance below 10 nautical miles up to ~10 hours".
- **Borrow:** four-hot/bin discretisation with blurred CE; DMA ROI and preprocessing; processed `ct_dma` pickle files as a ready dataset; the best-of-N evaluation convention (see §7, because it matters a lot).
- **Caveat on the 1/2/3 h table:** no constant-velocity or dead-reckoning baseline appears in Table I.
- **Cross-paper note:** the 2026 non-parametric paper (arXiv 2608.14349, §5 below) quotes TrAISformer at "top-1 FDE 9.84 km" and "best-of-16 FDE 2.66 km" at 3 h. That is a different metric (final displacement, km) from Table I's mean error (nmi). I did not reconcile the two.

---

## 2. GeoTrackNet and MultitaskAIS (Nguyen et al.)

- **GeoTrackNet:** Duong Nguyen, Rodolphe Vadaine, Guillaume Hajduch, René Garello, Ronan Fablet. "GeoTrackNet – A Maritime Anomaly Detector using Probabilistic Neural Network Representation of AIS Tracks and A Contrario Detection." arXiv:1912.00682. Venue: **IEEE Transactions on Intelligent Transportation Systems** (journal reference on the arXiv abstract page, https://arxiv.org/abs/1912.00682 ). Code: https://github.com/CIA-Oceanix/GeoTrackNet (TensorFlow).
  - **Licence:** `SPDX-License-Identifier: (MIT OR CECILL-C)`, with both licence texts in the repo (verified in the local clone, `LICENSE`). Last commit in the clone: 2020-10-05.
  - **Data:** MarineCadastre (US Gulf area, `marinecadastre.gov`) and a Brittany set from CLS; the README says the released processed Brittany set is downsampled to 5 min (Jan–Mar 2017).
  - **Role:** the README calls it the anomaly-detection module of MultitaskAIS. It also uses a four-hot representation (`data/calculate_AIS_mean.py` refers to the "four-hot" vectors).
  - **Prediction numbers:** the only ones I have are GeoTrackNet's 0.72 / 1.59 / 2.67 nmi at 1/2/3 h, **as reported in TrAISformer Table I**. **Unverified:** I did not extract those numbers from the GeoTrackNet paper itself.
- **MultitaskAIS:** the paper titles I found are "A Multi-Task Deep Learning Architecture for Maritime Surveillance Using AIS Data Streams" (Nguyen et al., 2018; Semantic Scholar https://www.semanticscholar.org/paper/4e6f843b9866632d3c962f69a4b698aaeb3187b9 ) and "A multi-task deep learning model for vessel monitoring using AIS streams" (Nguyen, Vadaine, Hajduch, Garello, Fablet, 2018; Google Scholar listing). **Unverified:** venue, horizons, numbers. The code repo `CIA-Oceanix/MultitaskAIS` could **not** be reached (the session's repo tool reported it not found or not accessible), so its **licence is unverified**.

---

## 3. LSTM / GRU encoder–decoder (seq2seq) approaches

1. **Forti, Millefiori, Braca, Willett (2020).** "Prediction of Vessel Trajectories from AIS Data via Sequence-to-Sequence Recurrent Neural Networks." ICASSP 2020. IEEE: https://ieeexplore.ieee.org/document/9054421/ . Abstract (from search excerpt, not the full text): LSTM encoder–decoder explored "to effectively capture long-term" dependencies. **Unverified:** dataset, horizons, numbers, licence (none expected, no code found).

2. **Capobianco, Millefiori, Forti, Braca, Willett (2021).** "Deep Learning Methods for Vessel Trajectory Prediction based on Recurrent Neural Networks." arXiv:2101.02486 (v2 Jun 2021). Link: https://arxiv.org/abs/2101.02486 , HTML https://arxiv.org/html/2101.02486v2 .
   - **Venue:** the brief says IEEE TAES. **Unverified.** The arXiv record shows only the preprint.
   - **Uncertainty quantification:** the brief said this paper includes UQ. **Not found in arXiv v2**: the word "uncertainty" appears only in related work and about the NCV model. The UQ paper is #3 below.
   - **Dataset:** DMA AIS (abstract: "AIS dataset made freely available by the Danish Maritime Authority"). Five-fold cross-validation.
   - **Setup:** AIS interpolated to a fixed sampling time **Δ = 15 min** (§VI-A), sliding windows of ℓ input and h output samples (exact ℓ, h values not extracted).
   - **Models:** Linear regression, MLP, LSTM encoder–decoder with aggregation MAX / AVG / ATTN, plus labelled (intention-aware) variants.
   - **Metric:** haversine MAE in nmi at 1/2/3 h (§VI-E).
   - **Reported (Table I, MAE nmi, unlabeled / labeled):** Linear 1.51 / 3.99 / 7.12; MLP 0.89 / 2.13 / 4.01; EncDec-MAX 0.81 / 2.01 / 3.80; EncDec-AVG 0.80 / 2.02 / 3.84 (1 h / 2 h / 3 h). Labelled EncDec-AVG 0.56 / 1.10 / 1.77.
   - **Borrow:** the 15-min resampling and the MAE-in-nmi, haversine evaluation; the Linear and MLP baselines.

3. **Capobianco, Forti, Millefiori, Braca, Willett (2022).** "Recurrent Encoder–Decoder Networks for Vessel Trajectory Prediction with Uncertainty Estimation." arXiv:2205.05404 (May 2022). Link: https://arxiv.org/abs/2205.05404 ; IEEE record https://ieeexplore.ieee.org/document/9946391/ (the IEEE search excerpt shows "2022", 72 citations). **Journal name unverified.**
   - **Method:** variational LSTM encoder with an attention decoder that outputs aleatoric and epistemic uncertainty (Bayesian approximation); an "intention regularisation" branch for labelled input.
   - **Setup:** Δ = 15 min resampling, sliding windows with **ℓ = h = 12** (3 h input, 3 h output) (§IV-A).
   - **Metrics:** APE (point-wise) and ADE, Table I. Units are not stated in the excerpt and are **presumably nmi (unverified)**.
   - **Reported (Table I, APE at 1 / 2 / 3 h):** Lv1 [17] 0.57 / 1.14 / 1.90; Lv2 ours (γ=0) 0.56 / 1.11 / 1.86; ADE 0.97 vs 0.95. The paper's Fig. 5 shows predicted total variance is "computed at the 3-hour sample".
   - **Dataset:** labelled "benchmark" in §IV-A; the DMA identity was **not confirmed** in my extraction.
   - **Borrow:** the explicit uncertainty output, and "NCV overestimates uncertainty at longer horizons" (paper §I). The OU model is noted there as better for long-term uncertainty.

4. **Billah et al. (2022).** "A Method for Vessel's Trajectory Prediction Based on Encoder-Decoder..." *J. Mar. Sci. Eng.* 10(10):1529. https://www.mdpi.com/2077-1312/10/10/1529 (search excerpt only; **numbers unverified**). Mentioned in the TrAISformer survey table as using GRU, LSTNet, Transformer, LSTM, CNN on 125K AIS records, "short-term trajectory prediction" (survey 2505.07374 Table I).

5. **Short-term inland encoder–decoder (2024).** arXiv:2406.02770 "Short-term Inland Vessel Trajectory Prediction with Encoder-Decoder Models." https://arxiv.org/html/2406.02770v1 . Dataset: Danube river, inland.
   - **Result (Table I, error after 15 min, metres):** LSTMEncDec-curv 120.61 (mean; σ 171.09; median 74.10); TransClass-curv 129.14 (mean); "AVGDataObs" 148.57 (mean; the definition of this baseline is **unverified**).
   - **Key finding (from the paper's text as excerpted):** the LSTM encoder–decoder outperforms the transformer encoder–decoder for this data but costs more compute.

---

## 4. Classic baselines (CV, dead reckoning, CTRV, Kalman, OU)

- **Constant velocity (CV) and dead reckoning (DR):** EnvShip (arXiv:2606.15240, 2026) defines CV as "extrapolates the mean velocity over the final three observed" points, and reports them on DMA Track A (10 min observed → 10 min predicted). CV **98.4 m ADE / 243.6 m FDE**; DR **91.6 m / 231.9 m**. Source: its Table 3.
- **Linear regression:** Capobianco 2021 Table I (unlabeled) gives 1.51 nmi at 1 h, against 0.80 nmi for the best encoder–decoder (**≈47% lower**). This is a multi-output linear regressor, not CV.
- **CTRV (constant turn-rate and velocity):** Schubert, Richter, Wanielik (2008). "Comparison and Evaluation of Advanced Motion Models for Vehicle Tracking." FUSION 2008. Links: https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.476.5164&rep=rep1&type=pdf ; https://www.semanticscholar.org/paper/4c87cf268bef27a01b34eac7566770102c877cfa . Cited ~716 times (Semantic Scholar excerpt). It is a **vehicle** (road) comparison, not AIS, and I did not extract its numbers. **Unverified:** CTRV error figures for vessels.
- **Ornstein–Uhlenbeck (OU) route model:** Millefiori et al., "Validation of the Ornstein-Uhlenbeck route propagation model in the maritime domain," OCEANS 2015 (Genova). ADS record: https://ui.adsabs.harvard.edu/abs/2015ocea.confQ.248M/abstract . **The brief's "2016" date is not supported by what I found; the record says 2015.** Braca, Millefiori, Willett (2018), "Detecting anomalous deviations from standard maritime routes using the Ornstein–Uhlenbeck process," IEEE (cited by D'Afflisio et al., PDF https://flore.unifi.it/bitstream/2158/1178812/1/T-SP-23489-2018.pdf ). **Unverified:** quantitative OU prediction errors; I found none at 10–30 min.
- **Kalman filter (CV/CA/CTRV in a filter):** no numeric vessel results gathered. **Unverified.**
- **How much deep models beat baselines in the literature:** the relevant evidence I found is (a) EnvShip: TCN ADE 87.0 m vs CV 98.4 m at 10 min (**≈12% lower**; ≈5% lower than DR 91.6 m); (b) Capobianco 2021: encoder–decoder vs linear regression at 1 h (**≈47% lower**, §3 above); (c) the leakage paper (§5) finds that a noise-perturbed CV predictor obtains about 3/5 of the gain of a best-of-16 oracle on TrAISformer (see §7).

---

## 5. Transformer, attention, diffusion, graph and other models (2022–2026)

| Work | Year / venue | Data & region | Input / sampling / horizon | Model | Metric & reported numbers | Code & licence |
|---|---|---|---|---|---|---|
| **MSTFormer** (arXiv 2303.11540) https://arxiv.org/abs/2303.11540 | 2023 | four dataset settings (region and source not checked) | Enc 48–72 steps, dec 24–48; 1 or 3 min intervals; horizons 0.4–2.4 h (Table I) | Transformer with motion/dynamics-aware attention | Table II: MSE, MAE, DIS (km); the MSTFormer row is the best on MSE (0.8946×10⁻³ vs 1.2401 for LSTM-ED-att). **Not in displacement (m) units, so not comparable to the table in §6** | not checked |
| **DiffuTraj** (arXiv 2410.09550) https://arxiv.org/abs/2410.09550 | 2024 | Danish Straits (data source not checked) | 10-min steps (3–24 timestamps for 0.5–4 h) | Guided diffusion (stochastic) | ADE/FDE in km, Table I and II. DiffuTraj 0.210 km ADE at 0.5 h, 0.436 at 1 h, 3.458 at 4 h. Baselines were re-implemented by the authors (see §6) | not checked |
| **EnvShip** (arXiv 2606.15240) https://arxiv.org/abs/2606.15240 | 2026 | DMA, NOAA, Greece, Norway (4 regions) | Track A: 10 min obs → ≤10 min pred. Track B: 30 min obs → ≤60 min pred. 330,000 short-term and 106,857 long-horizon samples | Benchmark with CV, DR, RF, LSTM, GRU, TCN, Transformer-NAR, neighbour and environment-context variants | ADE/FDE in metres (see §6). Finding: Transformer-NAR does not beat LSTM/TCN at 60 min | Benchmark paper; licence not checked |
| **Protocol before progress** (arXiv 2609.25827) https://arxiv.org/abs/2609.25827 | 2026 | One month each of Danish and US Gulf Coast AIS | Evaluates TrAISformer (7.4 M params), GATransformer (1.8 M), AISFormer- and MGFormer-inspired (8.3 M, 0.71 M), LSTM-on-displacements (1.1 M), compact encoder (0.43 M) | Leakage-aware evaluation | Abstract: best-of-16 oracle "lowers TrAISformer's error by a factor of 2.1–3.2, about three fifths of which a noise-perturbed constant-velocity predictor also obtains"; vessel-sharing between train and test lowers absolute-position models' 1-h error by 23–30% | not checked |
| **PINN for trajectories** (arXiv 2506.12029) https://arxiv.org/abs/2506.12029 | 2025 | Arctic tankers (Table 2 setting) | 30 min in (2-min steps), 10/20/30 min out | ConvLSTM, TCN, LSTM, GRU, CNN, with first-order PINN loss | ADE (table units not stated; **unverified**, see §6) | not checked |
| **Multi-vessel interaction** (arXiv 2509.01836) https://arxiv.org/abs/2509.01836 | 2025 | Gulf of St Lawrence, tankers | 1 h window; horizons 1, 2, 3 h | Transformer with neighbour interaction and collision risk | ADE/FDE in metres: LSTM-Attn 1321 / 2968 / 5106 ADE (1/2/3 h) (Table II) | not checked |
| **TempTPI** (arXiv 2609.09840) https://arxiv.org/abs/2609.09840 | 2026 | Danish waters | Horizons 1–5 h | Informer encoder + Fourier temporal encoding | Abstract: "55% improvement in MSE at 5 h" vs TPTrans. Table values not extracted | not checked |
| **Non-parametric transition sampling** (arXiv 2608.14349) https://arxiv.org/abs/2608.14349 | 2026 | TrAISformer benchmark (DMA) | 3 h | Training-free table lookup, no GPU | Abstract: top-1 FDE 9.00 km vs TrAISformer 9.84 km; best-of-16 FDE 2.49 vs 2.66 km (3 h). Abstract only; **not verified** | not checked |
| **Multi-path forecasting, probabilistic feature fusion** (arXiv 2310.18948) https://arxiv.org/abs/2310.18948 | 2024 (*Ocean Eng.*, doi 10.1016/j.oceaneng.2024.119138) | Gulf of St Lawrence | 1–3 h input (10-min messages), predicts next 12 h | Auto-encoder, phased framework | Excerpt mentions "mean and median errors of 13 km and 8 km" for an early version; final numbers **unverified** | not checked |
| **STGDPM** (arXiv 2503.08065) https://arxiv.org/abs/2503.08065 | 2025 | not extracted | not extracted | Spatio-temporal graph diffusion | **Unverified** | not checked |
| **Capobianco 2022 UQ** (see §3) | 2022 | DMA (likely; unverified) | 3 h / 3 h at 15 min | Variational encoder–decoder | APE 0.56–0.57 nmi at 1 h | not checked |
| **AIS-LLM** (arXiv 2508.07668) https://arxiv.org/abs/2508.07668 | 2025 | not extracted | not extracted | LLM-based unified framework | **Unverified** | not checked |

Other 2025–2026 papers from the search (titles and arXiv IDs, not analysed in depth): TransFormer-style "Probabilistic Ship Trajectory Forecasting using Transformer Models on AIS Data" (2610.13557, Transformer vs Performer, confined waters); "A Retrieval-Enhanced Transformer..." (2605.15937); "Physics-Informed..." (2506.12029, above); "Context-Informed Ship Trajectory Prediction via Conditional Attention" (2607.27418); "Robust vessel trajectory prediction under long missing gaps" (2611.37036); "EnvShip" (above); "SKETCH" (2601.18537). Their numbers were not extracted.

**Surveys and benchmarks (2023–2026), at least two with links:**
1. Transformer review: "AIS Data-Driven Maritime Monitoring Based on Transformer: A Comprehensive Review," arXiv:2505.07374 (2025; IJCNN 2025, doi 10.1109/IJCNN64981.2025.11228006). https://arxiv.org/abs/2505.07374 . Its tables list generative and classification methods (e.g., TrAISformer for long-term prediction).
2. "A review of vessel trajectory prediction research: Methodological evolution ..." (Y. Jiang, 2026), ScienceDirect https://www.sciencedirect.com/science/article/pii/S209267822600018X . Not read in full.
3. Li et al. (2023), "AIS data-driven ship trajectory prediction modelling and analysis," *Transportation Research Part E* vol. 175, 2023 (article number unverified; repec id `transe/v175y2023ics1366554523001400`). Link: https://ideas.repec.org/a/eee/transe/v175y2023ics1366554523001400.html . The abstract says it "systematically analyse[s] the performance of ship trajectory prediction methods". **Unverified:** the numbers. It is the most direct benchmark comparison I found but I did not extract its results.
4. EnvShip (2026, §5): a standardised multi-region benchmark with CV/DR and learned baselines.
5. Protocol before progress (2026, §5): an evaluation-methodology critique.

---

## 6. Short-horizon results (≤ 30 min; ADE/FDE in metres or nmi)

Only a few papers report anything at 10–30 min. Each row shows the horizon and units exactly as the source gives them.

| Source | Dataset / region | Sampling | Horizon | Model | Metric & units | Value |
|---|---|---|---|---|---|---|
| EnvShip, Table 3 (2606.15240) | DMA, Track A | 10 min obs | up to 10 min | Constant Velocity | ADE / FDE (m) | 98.4 / 243.6 |
| same | DMA, Track A | | | Dead Reckoning | ADE / FDE (m) | 91.6 / 231.9 |
| same | DMA, Track A | | | Random Forest | ADE / FDE (m) | 96.1 / 245.0 |
| same | DMA, Track A | | | LSTM | ADE / FDE (m) | 93.2 ± 0.5 / 236.0 ± 2.1 |
| same | DMA, Track A | | | TCN | ADE / FDE (m) | **87.0 ± 0.7** / **222.0 ± 1.4** |
| same | DMA, Track A | | | Transformer-NAR | ADE / FDE (m) | 95.7 ± 1.6 / 234.7 ± 3.5 |
| same | DMA, Track A | | | LSTM + Binary Raster (env. context) | ADE / FDE (m) | 86.2 ± 0.4 / 211.2 ± 1.0 |
| PINN (2506.12029), Table 2 | Arctic, tankers | 2 min; 30 min input | 10 / 20 / 30 min | ConvLSTM, no PINN | ADE (table units not stated; **m presumed, unverified**) | 1047 / 1258 / 1613 |
| same | Arctic, tankers | | 10 / 20 / 30 min | ConvLSTM + first-order PINN | ADE (same) | 895 / 1091 / 1384 |
| same | Arctic, tankers | | 10 / 20 / 30 min | TCN, no PINN | ADE (same) | 1259 / 1565 / 2036 |
| same | Arctic, tankers | | 10 / 20 / 30 min | TCN + first-order PINN | ADE (same) | 788 / 1254 / 1811 |
| DiffuTraj (2410.09550), Table I | Danish Straits | 10 min | 0.5 h | DiffuTraj (ours) | ADE (km) | **0.210** (FDE 0.242) |
| same | Danish Straits | | 0.5 h | CVAE | ADE (km) | 0.524 |
| same | Danish Straits | | 0.5 h | GANs | ADE (km) | 0.550 |
| same | Danish Straits | | 0.5 h | LSTM-Seq2Seq (re-impl.) | ADE (km) | 0.861 |
| same | Danish Straits | | 0.5 h | TrAISformer (re-impl., deterministic) | ADE (km) | 1.191 |
| same | Danish Straits | | 1 h | DiffuTraj | ADE (km) | 0.436 |
| same | Danish Straits | | 1 h | LSTM-Seq2Seq (re-impl.) | ADE (km) | 1.563 |
| Inland enc–dec (2406.02770), Table I | Danube (inland) | not stated | 15 min | LSTMEncDec-curv | error (m), mean / median | 120.61 / 74.10 |
| same | Danube | | 15 min | TransClass-curv | error (m), mean | 129.14 |
| same | Danube | | 15 min | "AVGDataObs" (baseline, definition unverified) | error (m), mean | 148.57 |
| Capobianco 2021 (2101.02486), Table I | DMA | 15 min | 1 h (shortest reported) | EncDec-AVG | MAE (nmi) | 0.80 |
| Capobianco 2022 (2205.05404), Table I | benchmark (unverified) | 15 min | 1 h (shortest reported) | Lv2 (ours) | APE (nmi, presumed) | 0.56 |
| TrAISformer (2109.03958), Table I | DMA | 10 min | 1 h (shortest reported) | TrAISformer (best-of-16) | mean error (nmi) | 0.48 (≈0.89 km) |
| EnvShip Track B (2606.15240), Table 4 | DMA | 30 min obs | 60 min | LSTM / GRU / TCN / Transformer-NAR | ADE (m) | 658.5 / 642.6 / 635.1 / 680.4 |
| Multi-vessel (2509.01836), Table II | Gulf of St Lawrence, tankers | not stated | 1 h | LSTM-Attn | ADE (m) | 1321 |

**Gaps:** I found no source that reports a constant-velocity baseline at 20 or 30 min on AIS, and no source that reports TrAISformer at under 1 h. Only EnvShip (10 min) and the PINN paper (10/20/30 min, Arctic) report 10–30 min values in metres, and the PINN units are unconfirmed.

---

## 7. Implications for our experimental design

1. **History length.** The literature uses 30 min to 3 h. EnvShip's short and long tracks use 10 min and 30 min of observation; the PINN paper uses 30 min; TrAISformer uses 3 h; Capobianco uses 3 h. For 10–30 min targets, a **30 min** input is the best-supported default (EnvShip Track B and PINN both use it). Ablate **60 min** to match the TrAISformer-style history without paying for 3 h on CPU.
2. **Sampling interval.** Two values appear: 10 min (TrAISformer, DiffuTraj, the `ct_dma` data) and 2 min (PINN). Ten-minute steps give only 1–3 predicted steps at 10–30 min, which is too few to show a trend. Recommend **2 min** (or 1 min if the AIS density allows), with 10 min as a comparability check against TrAISformer. TrAISformer states the interpolation error at 10 min is "negligible" (§III), but I found no check of that at finer steps.
3. **Horizons.** Required: 10, 20, 30 min. Add **60 min** so results can be compared with EnvShip Track B and the 1 h rows in §6.
4. **Metrics.**
   - Report haversine **ADE and FDE in metres** (the unit EnvShip and DiffuTraj use in their short-horizon tables) so the numbers line up with §6.
   - Report nmi only for comparability with TrAISformer / Capobianco.
   - Add **along-track and cross-track error** relative to the ground-truth heading. I did not find these in the literature for AIS (**unverified as a convention**); they are a sensible addition because the within-30-min error is mostly along the heading.
   - If any best-of-N or minADE number is shown, label it, and always report the single-sample figure too (see the leakage paper below).
5. **Baselines.** Use CV and dead reckoning with EnvShip's definitions (CV = mean velocity over the last three observations), plus a linear regression and an LSTM encoder–decoder. Add the **noise-perturbed CV** control from the leakage paper before claiming any gain from a stochastic or multimodal model.
6. **Is a TrAISformer-style discretised head worth it at short horizons on CPU?** My evidence says **probably not as the primary model.**
   - Grid resolution: with 250 lat and 270 lon bins over the DMA box, one bin is ≈0.6 nmi (≈1.1 km) in latitude. TrAISformer's own estimate of quantisation error is ≈0.15 nmi (≈280 m). At 10 min, the best reported error is ≈87 m (EnvShip TCN), so the quantisation error would be larger than the signal. The head would need a much finer grid or a residual refinement to be useful at 10–30 min.
   - Gains where they are reported: TrAISformer's ablation gains (4.75 → 0.48 nmi at 1 h, Table II vs I) come at 1–3 h, where multimodality matters. The leakage paper says a best-of-16 oracle reduces error by 2.1–3.2×, but about three-fifths of that is also obtained by a noise-perturbed CV predictor. At 10–30 min, CV already gets within ≈12% of the best learned model (EnvShip).
   - CPU cost: TrAISformer is 7.4 M parameters (leakage paper). The leakage paper's compact encoder is 0.43 M, the LSTM on displacements 1.1 M.
   - **Recommendation:** make the primary model a **regression head on displacement from a CV (or DR) prediction**, trained with a Laplace or Gaussian NLL (gives calibrated uncertainty at low cost). Treat the four-hot CE head as an optional ablation at 60 min only, where its multimodality argument is stronger. If we keep the four-hot head, use a finer grid (≥ 50 m per bin) and report the quantisation error.
7. **Evaluation protocol.** Use the same DMA split logic as TrAISformer (vessel-disjoint, chronological split) and report the leakage-aware result (vessel-sharing and test-vessel history both matter per the leakage paper). Do not report best-of-N as the headline number.

---

## Items I could not verify

- **TrAISformer licence on GitHub:** only the local `LICENSE` file was checked (CeCILL-C). GitHub API metadata (`license`, `pushed_at`, stars) was blocked for the session, so those fields are unverified.
- **GeoTrackNet licence on GitHub:** only the local `LICENSE` file was checked (MIT OR CeCILL-C).
- **MultitaskAIS code and licence:** repo not reachable; paper venue unverified.
- **Forti et al. 2020 numbers, dataset and horizons:** IEEE page not fetched; abstract only.
- **Capobianco 2021:** IEEE TAES venue and the brief's UQ claim not supported by arXiv v2.
- **Capobianco 2022:** journal name, dataset identity (DMA or other), APE units.
- **Millefiori OU paper date and numbers:** the record found is 2015; no numbers extracted.
- **CTRV and Kalman numbers for vessels:** not gathered. The CTRV paper is a vehicle-tracking study.
- **Li et al. (2023) numbers:** abstract only.
- **Non-parametric (2608.14349) and TempTPI (2609.09840) numbers:** abstract-level only, and TempTPI's table values were not extracted.
- **PINN paper (2506.12029) table units:** the table does not state units; I presumed metres but did not confirm.
- **DiffuTraj baselines:** the authors re-implemented them; I use their numbers as reported, not as independent results.
- **Surveys:** the 2026 Jiang review and the 2023 Li et al. paper were read from abstracts only.
- **Billah 2022 and Multi-path 2024 numbers:** not verified against full text.
