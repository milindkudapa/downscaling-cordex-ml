# Making the downscaling model better: evidence, ideas, roadmap

## Context
The model (U-Net mean + cross-fitted flow-matching residual) matches CONUS404 closely and beats most CORDEX-ML-Bench
entries on precipitation, but four weaknesses keep recurring: the ensemble is too narrow, extremes are a little weak,
days are sampled independently, and the "truth" disagrees with stations. The user asked for a thorough, cross-field
exploration of ideas. Before listing ideas I ran new read-only diagnostics on our own output, so the ideas are ranked
by what the data says is actually wrong, and three literature checks for novelty.

Evidence base: New York, ERA5-driven ensemble, ws10, first 5 test years (1,827 days, 10 members). One region, one
variable: repeat on the Great Plains and on NZ precipitation before generalising (step 0 of the roadmap).

## What the diagnostics show (new)

| # | Finding | Numbers |
|---|---|---|
| F1 | The spread deficit is concentrated in the domain-wide (common-mode) component | spread/skill: domain mean 0.53; 512-205 km 0.81; 205-60 km 0.83; 60-16 km 0.78; <16 km 0.78. The domain mean carries 23% of the MSE; domain mean + largest band carry 56% |
| F2 | Below the domain scale the ensemble mean is over-confident, not just the spread too small | regression slope of truth on ensemble mean: 1.01 (domain mean), 0.89-0.93 (all other bands) |
| F3 | Spread is informative and scales correctly; it is short by a near-constant factor | daily spread vs daily RMSE corr 0.64; error std / spread is 1.3-1.45 in every spread quintile and every speed bin |
| F4 | Errors persist in time, sampled deviations do not | lag-1 autocorrelation: error 0.15 (pixels), 0.19 (domain mean); member deviations 0.00. Weekly-mean spread/skill falls to 0.58. Member lag-1 0.25 vs truth 0.31 |
| F5 | The annual-maximum deficit is made in the mean stage | per-pixel mean annual max: truth 8.68, member 8.06, ensemble mean 7.82 m/s (the flow adds back only 0.24) |
| F6 | The mean is predictor-limited, not network-limited | errors on analog days (nearest predictor state, >20 days apart) correlate only +0.035. Earlier: surface predictors gave RMSE 0.38 vs 0.63 with upper-air predictors (Great Plains) |
| F7 | 4.5% of member pixel-days violate a hard physical bound | daily-mean speed < speed of the daily-mean vector (impossible by Jensen's inequality); truth: 0% |
| F8 | Station mismatch is not a simple roughness offset | CONUS404/ASOS ratio of means 0.92 (NY), 0.76 (Plains) but ratio of daily std 0.68 and 0.70; "urban" cells are worst (bias -1.1, -1.9 m/s); daily correlation is good (0.79, 0.86) |

A two-parameter recalibration per scale band (shrink the mean by b, inflate deviations by lambda) makes the ensemble
reliable and keeps member variance within 1-3% of truth: b = 1.01, 0.93, 0.89, 0.90, 0.91 and lambda = 1.88, 1.23,
1.20, 1.26, 1.26 for the five bands above.

Why F1 happens (hypothesis to test): white Gaussian base noise has almost no domain-mean component (std 1/128 per
unit pixel variance), so the flow must amplify one mode by ~two orders of magnitude. This is the same failure as
image diffusion models that cannot change overall brightness ("offset noise", zero-terminal-SNR fixes). A second
contributor: the flow net receives the flattened coarse field as a global context vector (`downscaling/unet.py:43,66`),
a per-day fingerprint that makes a per-day scalar the easiest thing to memorise.

## Ideas

Novelty labels come from the literature checks; arXiv ids from 2026 marked (unverified) were reported by a search
agent and must be read before being cited.

### A. Calibration (attacks F1-F3)
- **A1 Coloured base noise (and offset noise).** Sample z ~ N(0, C) with C diagonal in Fourier space and spectrum
  equal to the out-of-fold residual spectrum, including k = 0. Transport cost W2(N(0,C), p_r) is far smaller than from
  white noise, so paths are shorter and straighter (also helps H1). Prior art: functional flow matching; a power-law
  prior for downscaling in arXiv 2610.33482 (unverified). Not novel, but F1 says it is the first fix. Cost: retrain
  flow, ~2 GPU-h.
- **A2 Member-by-member spectral recalibration (no training).** x'_m = clim + b_j (xbar - clim) + lambda_j (x_m - xbar)
  per band j, with b_j = Cov(y, xbar)/Var(xbar) and lambda_j^2 = M/(M+1) * MSE_j(b_j) / s_j^2, fitted on held-out
  years. Borrowed from NWP ensemble post-processing (Van Schaeybroeck & Vannitsem 2015). Keeps spatial structure of
  each member. Cost: hours, CPU.
- **A3 Low-rank Gaussian state-space layer for the large scales.** r_t = Phi c_t + e_t with Phi the top K ~ 10-20 EOFs
  of out-of-fold residuals; c_t | x_t ~ N(A c_{t-1} + g(x_t), Q(x_t)) fitted in closed form (VAR(1) with inputs); the
  flow only models the texture e_t given c_t. A K-dimensional Gaussian is easy to calibrate exactly (PIT per
  coefficient), carries the temporal memory (F4), and turns station assimilation into a Kalman update (E3). Related
  to reduced-rank Kalman filters in oceanography. Novelty: moderate; cost: days.
- **A4 Remove the flow's memorisation channels.** With continuous conditioning each condition has one sample, so the
  empirical conditional law is a point mass and the unrestricted minimiser of the flow-matching loss transports to
  that point. Fixes: drop the global context vector from the flow, train on random 64x64 crops (locality: the
  residual depends on the large scale only locally), add conditioning augmentation (noise of random level on the
  predictors, level fed to the net; Ho et al. 2022). The noise level doubles as a "how much do I trust this GCM" knob.
- **A5 Analog-kernel coupling (novel).** Replace the point mass by a Nadaraya-Watson estimate: for anchor day i draw
  j with weight proportional to K(d(x_i, x_j)/h), |i - j| > tau, and train with condition i and (whitened) residual
  j. h -> 0 recovers standard training, h -> infinity the unconditional residual climatology; choose h by held-out
  CRPS. F6 warns that global analogs are poor (nearest-analog distance 28.8 vs 78.7 for random pairs), so use local
  analogs per patch, the trick behind LOCA and behind covariance localisation in ensemble Kalman filters. Closest
  work: A2A-FM (arXiv 2504.03188), CVFM (2411.08314), conditional-OT flow matching; no analog-based coupling found.
- **A6 Ensemble of cross-fitted flows.** Train K flows on K year-folds, draw each member from a different flow.
  Simulation-based inference found neural conditional density estimators systematically over-confident and
  ensembling the most reliable cure (Hermans et al. 2022). Each flow costs ~1.5 GPU-h.
- **A7 Scoring-rule fine-tuning.** Fine-tune with the almost-fair CRPS / energy score through a few-step sampler, on
  held-out folds only (the empirical minimiser collapses otherwise). Unpublished for flow-matching downscalers.
- **A8 Heteroscedastic whitening.** The mean net also predicts log sigma(x) per pixel (Gaussian NLL, cross-fitted);
  r = (y - mu)/sigma. Error std ranges 0.37-1.33 m/s across speed bins while `res_std` is one scalar per variable
  (`scripts/train.py:126`). Makes residuals exchangeable, which A5 needs. Minor novelty.

### B. Information (attacks F5, F6)
- **B1 Near-surface GCM predictors.** TaiESM1 daily publishes sfcWind, psl, tas, huss and ua/va at 1000 hPa;
  WeatherBench2 has the ERA5 equivalents. Expected to be the largest single accuracy gain (0.63 -> towards 0.38) and
  it closed most of the annual-max gap in the Great Plains (9.97 vs 10.18). Not novel; decisive.
- **B2 Delay embedding.** Add x_{t-1} and x_{t+1}. By Takens' theorem lagged observables reconstruct unobserved state
  (boundary-layer history, soil moisture); F4 shows 15-19% error persistence to harvest.
- **B3 Physics-derived features.** Upslope wind U.grad(h), slope, terrain curvature / topographic position, the
  non-dimensional mountain height Nh/U, land-use roughness and lake mask (CONUS404 has LU_INDEX, LANDMASK). Linear
  theory of flow over hills (Jackson-Hunt) says speed-up scales with slope times wind: a product a small-data CNN must
  otherwise discover. For precipitation the analogue is the upslope moisture flux of the Smith-Barstad model.
  Prior: Wind-Topo, TerraWind.
- **B4 CONUS-wide tiles.** One model trained on 20-50 boxes with static covariates instead of one box. 20-50x the
  data removes the overfitting at 12-26k steps and allows new regions without retraining. Biggest practical lever for
  wind (not allowed inside the benchmark). Cost: 1-2 days data, 1-2 GPU-days.

### C. Time (attacks F4)
- **C1 Correlated latent noise (training-free, apparently open).** z_t(k) = rho(k) z_{t-1}(k) + sqrt(1 - rho(k)^2)
  eps_t(k) in Fourier space, rho(k) set from out-of-fold error persistence (0.19 at k = 0, ~0.15 elsewhere). The ODE
  map is deterministic and, with A1, near identity, so noise correlation transfers to the residual. ECMWF's SPPT
  scheme uses the same AR(1) spectral patterns. EnScale reports that fully shared noise fails; a matched partial
  correlation is untested. Check: weekly-mean spread/skill (now 0.58), member lag-1 (0.25 vs 0.31), spell lengths.
- **C2** A3 gives the same thing for the large scales with a fitted transition matrix.

### D. Extremes (attacks F5)
- **D1** Threshold-weighted CRPS fine-tuning (the user's IndiaWeatherBench code has twCRPS). **D2** Student-t base
  (t-Flow, Pandey et al. 2025). **D3** Extreme-value post-processing: per-pixel generalised-Pareto fit above q95 on
  training years, spatially smoothed, parametric tail mapping of members; no prior use in generative downscalers
  found. **D4** Rarity-weighted loss for the mean net. B1 is likely worth more than all four.

### E. Reference truth and observations (attacks F8)
- **E1 Triple collocation.** With x_i = a_i + b_i T + e_i for three collocated datasets, error variances follow from
  covariances alone: var(e_1) = C11 - C12 C13 / C23. Use CONUS404, HRRR (2014+) or ERA5, and ASOS. Answers "which
  reference is closer to the truth" without assuming one. Invented for scatterometer winds; no ranking of land wind
  datasets found. Caveat: CONUS404 is ERA5-forced, so prefer HRRR as the third leg.
- **E2 Change-of-support operator.** station = a(land use) * cell + eta, fitted on all CONUS ASOS sites, gives a
  point-scale product comparable with Sup3rCC. Prior: Abolafia-Rosenzweig et al. 2025 scale CONUS404 wind linearly;
  Thompson et al. 2025 report the low bias.
- **E3 Station-conditioned sampling.** Guidance for flow models (Pokle et al. 2023); Manshausen et al. 2024 got 10%
  lower RMSE at left-out stations with 40 stations. With A3 this is a closed-form Kalman update.
- **E4 Prediction-powered inference (unclaimed in this setting).** Regional estimate = mean of model over the grid
  minus mean of (model - observation) at stations, with valid confidence intervals. Airports are not a random sample:
  post-stratify by land-use class.
- **E5 Hub height and real energy.** CONUS404 stores the lowest-model-level wind and its height, so a shear exponent
  per pixel-hour gives 80 m wind; a V82 power curve gives capacity factor. Validate against EIA-923 monthly generation
  for Maple Ridge (plant 56290, 321 MW, 195 x V82-1.65, hub 80 m). Month-by-month for the ERA5-driven run, seasonal
  cycle for GCM-driven runs and Sup3rCC's 100 m wind. Turns "which reference?" into "which predicts energy?".
- **E6** NYS Mesonet: 126 non-airport sites and 17 lidar profilers; fee waived for exploratory academic use.

### F. GCM shift and future climate
- **F1 Gaussian optimal transport in EOF space.** T(x) = m_o + A (x - m_g), A = S_g^{-1/2} (S_g^{1/2} S_o S_g^{1/2})^{1/2}
  S_g^{-1/2}, per month, on the leading EOFs of the joint 15-variable field, applied to anomalies about the GCM's own
  trend. Preserves the cross-variable and spatial covariance that per-pixel quantile mapping breaks (e.g. the balance
  between height gradients and wind). Unclaimed as the debiasing step of an ML downscaler.
- **F2 Anchor regression / engression (no prior art in downscaling).** Loss = ||(I - P_A) e||^2 + gamma ||P_A e||^2
  with anchors A = year, global mean temperature, ENSO: guarantees bounded risk under shifts along A. Test on
  CORDEX-ML-Bench, which ships truth for 2041-60 and 2080-99. Connects to the user's invariant-prediction work.
- **F3 Conformal intervals from the fold nets** (CV+), with adaptive conformal inference for drift; the new angle is
  coverage under GCM shift.

### G. Structure
- **G1 Jensen-consistent wind.** Generate (u, v, excess) with ws = sqrt(u^2 + v^2) + softplus(excess). Removes F7.
- **G2 Stochastic warp plus residual (novel).** y = (mu + r) o (id + d), d a smooth low-dimensional displacement with
  Gaussian coefficients fitted by registering mu to y on training days. Targets position errors (512-205 km band:
  coherence 0.80) and the precipitation double penalty. From image registration / field alignment.
- **G3 Mass-conserving multiplicative cascade for precipitation (novel).** Haar cascade p_{j+1} = p_j W_j, W >= 0,
  E[W] = 1; the flow models log-weights scale by scale (wavelet / renormalisation-group conditional models). Conserves
  coarse totals by construction, the constraint in Sec. 3.4 of the notes.

### H. Speed
- **H1** With A1 the transport is near identity; then reflow or consistency distillation to 2-4 steps (a one-step
  consistency downscaler exists: Hess et al. 2025). Payoff: 100+ members at today's cost, which is what tails need.

### I. Rigour
- **I1** Paired block bootstrap by year for every score difference (3.72 vs 3.74 mm/day is not yet a result).
- **I2** The analog saturation test (F6) as a standard "is the mean predictor-limited?" diagnostic; no published
  equivalent found.
- **I3** Position cross-fitting against "ReMatch" (arXiv 2606.30821, unverified) and "Cross-fitting for neural
  posterior estimation" (2610.26733, unverified): both reportedly diagnose the same residual-stage problem.

## Ranking

| Tier | Ideas | Why |
|---|---|---|
| Do first (cheap, evidence-backed) | A2, A1 (+A8), B1 (+B2), A4, C1, G1, I1 | Each maps to a measured defect; days of work |
| Research bets (novel) | A5, A3 (+E3), F2, G2, G3, E4 | New contributions; A5 and A3 follow directly from F1-F4 |
| Validation that changes the story | E5, E1, E6 | Decide which reference deserves trust |
| Scale-up | B4, H1, A6 | Bigger compute, large practical gain |

## Roadmap (recommended)

Step 0 - make the diagnostics permanent (CPU, 1 day)
- New `scripts/diagnose_ensemble.py`: the F1-F7 checks (band spread/skill, slope b, lag-1, weekly spread/skill,
  annual max, analog test, Jensen violations) for any prediction/truth pair; reuse `align` from `scripts/evaluate.py`
  and `spec`/`ranks` from `scripts/figures.py`. Run on NY, Great Plains and NZ (pr, tasmax).
- `scripts/evaluate.py`: add paired block bootstrap by year (I1).

Step 1 - no retraining (CPU + one 2.5 GPU-h prediction job)
- New `scripts/recalibrate.py` (A2): fit (b_j, lambda_j) on validation-year predictions (`predict.py --val`), apply to
  a prediction file.
- `scripts/predict.py` (C1): persistent per-member noise state across days with `--rho`; noise built in
  `downscaling/flow.py:sample`.

Step 2 - retrain the flow only (~2 GPU-h per variant, one change at a time, NY)
- `downscaling/flow.py`: `base_noise(shape, spectrum, generator)`; `fm_loss` and `sample` take it (A1).
- `scripts/train.py`: estimate the residual spectrum next to `res_std` (lines ~118-127) and store it in the
  checkpoint; flags `--base colored`, `--no-ctx`, `--crop 64`, `--cond-noise` (A4); Jensen parametrisation in
  `downscaling/data.py` `norm_y`/`denorm_y` (G1).
- `downscaling/unet.py:make_net`: optional zero-width context for the flow.

Step 3 - more information (data hours, full chain ~14 GPU-h)
- `scripts/fetch_era5_taiesm1.py`, `scripts/build_era5_wind.py`: add sfcWind/10 m u,v, psl, tas, huss, 1000 hPa
  winds, and lagged copies (B1, B2); static land-use and terrain features in `scripts/build_wind_data.py` (B3).

Step 4 - validation against reality (CPU)
- Hub-height wind and EIA-923 comparison for Maple Ridge (E5); triple collocation (E1).

Step 5 - research bets, chosen after steps 1-4: A5 analog coupling, A3 state-space layer, F2 anchor regression on the
benchmark's future periods.

## Verification
- `tests/test_smoke.py` extended for every new flag; run as an 8-core SLURM job (session node is overloaded).
- Each variant is scored against the current NY baseline with `scripts/diagnose_ensemble.py` and the bootstrap.
  Targets: spread/skill 0.95-1.05 in every band including the domain mean (now 0.53-0.83); weekly-mean spread/skill
  > 0.9 (now 0.58); per-pixel annual max within 2% (now -7%); Jensen violations 0 (now 4.5%); CRPS lower with a
  bootstrap interval excluding zero; spectra (RALSD) not worse.
- Step 3 succeeds if ERA5-driven ws10 RMSE drops clearly below 0.62 m/s; step 4 reports correlation and bias of
  modelled vs reported monthly capacity factor.
