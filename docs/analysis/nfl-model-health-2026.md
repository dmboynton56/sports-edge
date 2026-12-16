# NFL v2 model health — 2026

**Generated:** 2026-12-16T07:09:35.586564+00:00
**Model:** `nfl-v2-live-20261020`
**Graded 2026 games:** 208 (weeks 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)

This is a model-quality readout, not a betting strategy. Missing books stay model-only; no invented edge or EV.

## Headline vs the book

| Measure | Model | Closing / no-vig book |
| --- | ---: | ---: |
| Margin MAE | **9.81** | **9.14** |
| Margin RMSE | 12.46 | 11.75 |
| Home-margin bias | 0.75 | 0.50 |
| Brier | 0.2196 | 0.2101 |
| Log loss | 0.627 | 0.608 |
| ECE (10-bin) | 0.066 | 0.028 |
| Winner W-L | 134-74 (64.4%) | 67.3% favorite hit |
| ATS vs book, model side, -110 | 100-101-7 (-5.0% ROI) | — |
| ATS bootstrap 95% ROI | -0.177 to 0.077 | — |
| ML on model favorite | -4.95u / -2.4% | bootstrap -0.13 to 0.08 |

Totals: NFL v2 does not emit a game total. Book closing-total MAE is 10.65 on 208 games.

The book still wins MAE, RMSE, Brier, log loss, and ECE. ATS ROI CIs include zero. Do not read this as a tradable edge.

## Oct 15–18 slate

n=13, model MAE 8.03 / RMSE 8.94 vs book 7.04 / 7.99. Close games (≤3 pts) 1-4. Winner 6-7. Unique model probabilities: 13. Recomputed from the frozen artifact plus nflverse finals; ESPN had zero score disagreements on matched games.

## Prediction source

- Stored pre-kickoff rows used: **115**
- Artifact reconstructions used: **93**
- Public `/models/results` winner W-L mentioned: None; model-line ATS mentioned: None
- ESPN matched finals: 164 of 208 with **0 score disagreements**

This environment had no Supabase password, so the live number is the frozen `nfl_v2_live.joblib` reconstruction on leakage-safe pregame features — the same path Daily Refresh uses. Public winner W-L is 51-41 on 92 games, which matches this reconstruction. Public model-line ATS is 39-53 vs reconstructed model-line ~40-52; that one-game gap is rounding of stored `my_spread`, not a second model. Book ATS below uses nflverse closing home spreads (`home_spread = -spread_line`), not the Tuesday Odds API snapshot.

WAS@SF (Mon 2026-10-19) was not final at scoring time and is excluded.

## Reliability

| Bucket | n | Mean p | Actual | Bias |
| --- | ---: | ---: | ---: | ---: |
| (0.2, 0.3] | 17 | 0.267 | 0.412 | -0.145 |
| (0.3, 0.4] | 32 | 0.352 | 0.250 | 0.102 |
| (0.4, 0.5] | 36 | 0.458 | 0.417 | 0.041 |
| (0.5, 0.6] | 35 | 0.542 | 0.571 | -0.029 |
| (0.6, 0.7] | 44 | 0.652 | 0.545 | 0.107 |
| (0.7, 0.8] | 32 | 0.751 | 0.750 | 0.001 |
| (0.8, 0.9] | 11 | 0.843 | 0.909 | -0.066 |
| (0.9, 1.0] | 1 | 0.907 | 1.000 | -0.093 |

![reliability-diagram](nfl-model-health/reliability-diagram.png)
![weekly-margin-mae](nfl-model-health/weekly-margin-mae.png)
![weekly-brier](nfl-model-health/weekly-brier.png)

## Breakouts

### Week

| Segment | n | Brier | ECE | MAE | Home-prob bias | Book ATS | ML units |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| week_1 | 16 | 0.250 | 0.126 | 12.47 | -0.063 | 6-9-1 | -4.2 |
| week_2 | 16 | 0.264 | 0.231 | 12.76 | 0.142 | 9-7 | -3.5 |
| week_3 | 16 | 0.223 | 0.217 | 8.29 | -0.152 | 9-5-2 | 0.6 |
| week_4 | 16 | 0.182 | 0.122 | 6.12 | 0.076 | 8-6-2 | 1.1 |
| week_5 | 15 | 0.207 | 0.192 | 10.22 | 0.164 | 7-7-1 | 4.2 |
| week_6 | 14 | 0.290 | 0.257 | 8.02 | 0.152 | 4-10 | -3.4 |
| week_7 | 14 | 0.281 | 0.281 | 12.16 | 0.161 | 3-11 | -3.4 |
| week_8 | 14 | 0.199 | 0.163 | 11.11 | -0.118 | 10-4 | 1.2 |
| week_9 | 15 | 0.145 | 0.295 | 8.25 | 0.168 | 8-7 | 3.0 |
| week_10 | 14 | 0.205 | 0.170 | 10.44 | 0.170 | 7-7 | -1.5 |
| week_11 | 13 | 0.166 | 0.362 | 7.67 | -0.286 | 7-6 | 1.0 |
| week_12 | 16 | 0.207 | 0.130 | 8.27 | 0.112 | 8-7-1 | 1.5 |
| week_13 | 14 | 0.261 | 0.248 | 11.12 | -0.248 | 5-9 | -4.2 |
| week_14 | 15 | 0.195 | 0.166 | 10.47 | 0.026 | 9-6 | 2.5 |

### Favorite vs dog

| Segment | n | Brier | ECE | MAE | Home-prob bias | Book ATS | ML units |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| model_favorite | 123 | 0.215 | 0.053 | 10.43 | 0.023 | 59-60-4 | -7.5 |
| model_dog | 85 | 0.226 | 0.084 | 8.91 | 0.027 | 41-41-3 | 2.5 |
| book_home_favorite | 120 | 0.211 | 0.047 | 10.51 | -0.026 | 58-58-4 | -3.6 |
| book_home_dog | 88 | 0.231 | 0.133 | 8.86 | 0.094 | 42-43-3 | -1.3 |

### Home vs away (ATS side and win-prob side)

| Segment | n | Brier | ECE | MAE | Home-prob bias | Book ATS | ML units |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| ats_bet_home | 112 | 0.214 | 0.113 | 9.41 | 0.093 | 51-56-5 | -2.9 |
| ats_bet_away | 96 | 0.226 | 0.092 | 10.27 | -0.055 | 49-45-2 | -2.0 |
| home_win_prob_side | 123 | 0.215 | 0.053 | 10.43 | 0.023 | 59-60-4 | -7.5 |
| away_win_prob_side | 85 | 0.226 | 0.084 | 8.91 | 0.027 | 41-41-3 | 2.5 |

### Confidence (|p−0.5|)

| Segment | n | Brier | ECE | MAE | Home-prob bias | Book ATS | ML units |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| confidence_coin | 43 | 0.250 | 0.036 | 8.08 | 0.011 | 26-16-1 | 2.6 |
| confidence_lean | 28 | 0.240 | 0.034 | 12.45 | -0.001 | 12-15-1 | 1.1 |
| confidence_moderate | 41 | 0.256 | 0.091 | 11.06 | 0.047 | 17-23-1 | -6.8 |
| confidence_strong | 63 | 0.233 | 0.178 | 10.28 | 0.095 | 28-32-3 | -6.3 |
| confidence_heavy | 33 | 0.092 | 0.108 | 7.37 | -0.097 | 17-15-1 | 4.5 |

## Diagnosis

The model is **overconfident on favorites** and **home-biased on the margin**, not just unlucky on one slate.

- Home-probability bias: **0.025** (alert >0.03)
- Home-margin bias: **0.75** points (alert >0.75)
- ECE: **0.066** vs 0.05 live-rollout alert; book ECE 0.028
- Unique win probabilities on 92 games: **208** — the production isotonic map is coarse, especially on weekly slates
- Close games (≤3 pts): 51 games, winner hit 51.0%
- Leakage audit: ready=True, leakage_rows=0, duplicate_rows=0, feature rows=1965
- Feature-history lag: mean home 25.9 days. Week 1 using last season's final game is expected (offseason), not a stale PBP ingest. Max lag 253 days is Super Bowl → opening week.
- Prediction timestamps: not available without stored `asof_ts`. Daily Refresh froze this cycle on Tuesday 2026-10-13 and does not reopen the team model mid-week.
- Feature drift vs 2025 REG: largest absolute shift is travel distance; standardized z-scores are ~0.1. No smoking-gun covariate shift.
- Injuries / posted QB still excluded. Expected QB is the mode of the last three PBP dropback QBs. That is a known serving limitation, not a leakage bug.

### Early-season prior decay

| Week | Typical games | 3-game current / last / league | 10-game current |
| ---: | ---: | --- | ---: |
| 1 | 0 | 0.0% / 68.0% / 32.0% | 0.0% |
| 2 | 1 | 20.0% / 54.4% / 25.6% | 20.0% |
| 3 | 2 | 33.3% / 45.3% / 21.3% | 33.3% |
| 4 | 3 | 42.9% / 38.9% / 18.3% | 42.9% |
| 5 | 4 | 42.9% / 38.9% / 18.3% | 50.0% |
| 6 | 5 | 42.9% / 38.9% / 18.3% | 55.6% |
| 7 | 6 | 42.9% / 38.9% / 18.3% | 60.0% |
| 8 | 7 | 42.9% / 38.9% / 18.3% | 63.6% |
| 9 | 8 | 42.9% / 38.9% / 18.3% | 66.7% |
| 10 | 9 | 42.9% / 38.9% / 18.3% | 69.2% |
| 11 | 10 | 42.9% / 38.9% / 18.3% | 71.4% |
| 12 | 11 | 42.9% / 38.9% / 18.3% | 71.4% |
| 13 | 12 | 42.9% / 38.9% / 18.3% | 71.4% |
| 14 | 13 | 42.9% / 38.9% / 18.3% | 71.4% |

The 3-game window never grows past three observations, so after week 4 it stays ~43% current / ~39% last season / ~18% league average. 5- and 10-game windows add current-season mass as designed. Changing the prior weight would require a retrain; this health check does not ad-hoc retune it.

## Recalibration (walk-forward, fit never sees the scored week)

Expanding-week fits on weeks 1…k−1, scored on week k, pooled OOS once 40 training rows exist.

| Method | OOS n | Δ Brier | Δ log loss | Status |
| --- | ---: | ---: | ---: | --- |
| temperature | 160 | 0.0041 | 0.0103 | ok |
| platt | 160 | 0.0079 | 0.0190 | ok |
| isotonic | 160 | 0.0023 | 0.0652 | ok |
| market_shrink | 160 | -0.0048 | -0.0110 | ok |

| Method | OOS n | Δ MAE | Δ RMSE |
| --- | ---: | ---: | ---: |
| scale | 160 | 0.166 | 0.231 |
| affine | 160 | 0.125 | 0.262 |

**Shipped to live serving: no.** market_shrink improved walk-forward Brier by 0.0048 and log loss by 0.0110.

Temperature, Platt, extra isotonic, and market-shrink all failed the Brier+log-loss gate. Margin scale/affine can trim OOS MAE; that is not enough to ship without a probability win.

Code for those transforms lives behind `NFL_V2_POSTHOC_CALIBRATION` (default **off**). Rollback if a later run ships: `NFL_V2_DISABLE_POSTHOC_CALIBRATION=1`. Live Daily Refresh publishes `nfl-v2-live-20261020` (`Phi(-spread/σ)`); HGB/ridge stay the 20260906 pickle.

Wrote nfl_v2_posthoc_calibration.json with market_shrink and identity. Live Daily Refresh is **unchanged** until `NFL_V2_POSTHOC_CALIBRATION=on` is set. With the flag on, home win probability and/or predicted margin would be transformed after the frozen artifact, before BigQuery/Supabase publish. Fair odds derived from those probabilities would move; feature hashes would change.

## Recommendation

1. Keep the frozen live artifact. Do not mid-season-recalibrate on 2026 games.
2. Next modeling lever is posted-QB / injury identity with timestamped history, not another probability spline on n=92.
3. Re-run this script weekly; promote a post-hoc calibrator only if walk-forward Brier **and** log loss improve without a MAE regression.

## 2025

2025 reconstructed through the frozen live artifact is **in-sample** (trained_through=2025), n=272. Brier 0.2161, MAE 10.00, book ATS 147-124-1. Stored v1 ATS is 27-29 on 56 games.

Stored 2025 Supabase ATS (`nfl_supabase_ats_games_2025.csv`) is **v1**, 27-29, not v2.

## Weekly recompute

```bash
PYTHONPATH=data-core python data-core/scripts/nfl_model_health.py
```

Performance History Refresh runs this after `grade_nfl_v2_live.py`. With Supabase credentials it prefers stored pre-kickoff rows; without them it reconstructs the artifact.

Artifacts: `data-core/notebooks/cache/nfl_model_health_2026.json`, `nfl_model_health_2026_games.csv`.

