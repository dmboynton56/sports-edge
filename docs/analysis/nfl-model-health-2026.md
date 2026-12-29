# NFL v2 model health — 2026

**Generated:** 2026-12-29T21:30:19.475207+00:00
**Model:** `nfl-v2-live-20261020`
**Graded 2026 games:** 240 (weeks 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)

This is a model-quality readout, not a betting strategy. Missing books stay model-only; no invented edge or EV.

## Headline vs the book

| Measure | Model | Closing / no-vig book |
| --- | ---: | ---: |
| Margin MAE | **9.65** | **8.96** |
| Margin RMSE | 12.37 | 11.63 |
| Home-margin bias | 0.49 | 0.33 |
| Brier | 0.2197 | 0.2105 |
| Log loss | 0.627 | 0.609 |
| ECE (10-bin) | 0.054 | 0.037 |
| Winner W-L | 152-88 (63.3%) | 67.5% favorite hit |
| ATS vs book, model side, -110 | 116-115-9 (-4.1% ROI) | — |
| ATS bootstrap 95% ROI | -0.155 to 0.076 | — |
| ML on model favorite | -10.94u / -4.6% | bootstrap -0.15 to 0.05 |

Totals: NFL v2 does not emit a game total. Book closing-total MAE is 10.41 on 240 games.

The book still wins MAE, RMSE, Brier, log loss, and ECE. ATS ROI CIs include zero. Do not read this as a tradable edge.

## Oct 15–18 slate

n=13, model MAE 8.03 / RMSE 8.94 vs book 7.04 / 7.99. Close games (≤3 pts) 1-4. Winner 6-7. Unique model probabilities: 13. Recomputed from the frozen artifact plus nflverse finals; ESPN had zero score disagreements on matched games.

## Prediction source

- Stored pre-kickoff rows used: **147**
- Artifact reconstructions used: **93**
- Public `/models/results` winner W-L mentioned: None; model-line ATS mentioned: None
- ESPN matched finals: 187 of 240 with **0 score disagreements**

This environment had no Supabase password, so the live number is the frozen `nfl_v2_live.joblib` reconstruction on leakage-safe pregame features — the same path Daily Refresh uses. Public winner W-L is 51-41 on 92 games, which matches this reconstruction. Public model-line ATS is 39-53 vs reconstructed model-line ~40-52; that one-game gap is rounding of stored `my_spread`, not a second model. Book ATS below uses nflverse closing home spreads (`home_spread = -spread_line`), not the Tuesday Odds API snapshot.

WAS@SF (Mon 2026-10-19) was not final at scoring time and is excluded.

## Reliability

| Bucket | n | Mean p | Actual | Bias |
| --- | ---: | ---: | ---: | ---: |
| (0.2, 0.3] | 20 | 0.266 | 0.350 | -0.084 |
| (0.3, 0.4] | 38 | 0.354 | 0.237 | 0.117 |
| (0.4, 0.5] | 45 | 0.456 | 0.467 | -0.011 |
| (0.5, 0.6] | 41 | 0.543 | 0.537 | 0.006 |
| (0.6, 0.7] | 47 | 0.651 | 0.574 | 0.077 |
| (0.7, 0.8] | 37 | 0.748 | 0.703 | 0.046 |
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
| week_14 | 15 | 0.195 | 0.166 | 10.47 | 0.026 | 9-6 | 2.4 |
| week_15 | 16 | 0.241 | 0.322 | 8.27 | 0.145 | 10-6 | -4.3 |
| week_16 | 16 | 0.199 | 0.203 | 8.90 | -0.026 | 6-8-2 | -1.6 |

### Favorite vs dog

| Segment | n | Brier | ECE | MAE | Home-prob bias | Book ATS | ML units |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| model_favorite | 137 | 0.219 | 0.047 | 10.17 | 0.035 | 66-66-5 | -11.8 |
| model_dog | 103 | 0.220 | 0.064 | 8.95 | 0.022 | 50-49-4 | 0.8 |
| book_home_favorite | 139 | 0.218 | 0.056 | 10.25 | -0.029 | 67-66-6 | -10.3 |
| book_home_dog | 101 | 0.223 | 0.129 | 8.81 | 0.109 | 49-49-3 | -0.7 |

### Home vs away (ATS side and win-prob side)

| Segment | n | Brier | ECE | MAE | Home-prob bias | Book ATS | ML units |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| ats_bet_home | 126 | 0.212 | 0.124 | 9.23 | 0.106 | 58-62-6 | -3.3 |
| ats_bet_away | 114 | 0.228 | 0.091 | 10.11 | -0.055 | 58-53-3 | -7.6 |
| home_win_prob_side | 137 | 0.219 | 0.047 | 10.17 | 0.035 | 66-66-5 | -11.8 |
| away_win_prob_side | 103 | 0.220 | 0.064 | 8.95 | 0.022 | 50-49-4 | 0.8 |

### Confidence (|p−0.5|)

| Segment | n | Brier | ECE | MAE | Home-prob bias | Book ATS | ML units |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| confidence_coin | 50 | 0.252 | 0.042 | 8.96 | -0.002 | 30-19-1 | -4.5 |
| confidence_lean | 36 | 0.238 | 0.037 | 10.90 | -0.004 | 15-19-2 | 1.7 |
| confidence_moderate | 47 | 0.247 | 0.051 | 10.82 | 0.037 | 21-25-1 | -5.4 |
| confidence_strong | 70 | 0.231 | 0.177 | 9.95 | 0.110 | 31-36-3 | -6.9 |
| confidence_heavy | 37 | 0.102 | 0.095 | 7.29 | -0.059 | 19-16-2 | 4.1 |

## Diagnosis

The model is **overconfident on favorites** and **home-biased on the margin**, not just unlucky on one slate.

- Home-probability bias: **0.029** (alert >0.03)
- Home-margin bias: **0.49** points (alert >0.75)
- ECE: **0.054** vs 0.05 live-rollout alert; book ECE 0.037
- Unique win probabilities on 92 games: **240** — the production isotonic map is coarse, especially on weekly slates
- Close games (≤3 pts): 59 games, winner hit 50.8%
- Leakage audit: ready=True, leakage_rows=0, duplicate_rows=0, feature rows=1965
- Feature-history lag: mean home 23.4 days. Week 1 using last season's final game is expected (offseason), not a stale PBP ingest. Max lag 253 days is Super Bowl → opening week.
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
| 15 | 14 | 42.9% / 38.9% / 18.3% | 71.4% |
| 16 | 15 | 42.9% / 38.9% / 18.3% | 71.4% |

The 3-game window never grows past three observations, so after week 4 it stays ~43% current / ~39% last season / ~18% league average. 5- and 10-game windows add current-season mass as designed. Changing the prior weight would require a retrain; this health check does not ad-hoc retune it.

## Recalibration (walk-forward, fit never sees the scored week)

Expanding-week fits on weeks 1…k−1, scored on week k, pooled OOS once 40 training rows exist.

| Method | OOS n | Δ Brier | Δ log loss | Status |
| --- | ---: | ---: | ---: | --- |
| temperature | 192 | 0.0035 | 0.0087 | ok |
| platt | 192 | 0.0064 | 0.0150 | ok |
| isotonic | 192 | 0.0030 | 0.0601 | ok |
| market_shrink | 192 | -0.0050 | -0.0113 | ok |

| Method | OOS n | Δ MAE | Δ RMSE |
| --- | ---: | ---: | ---: |
| scale | 192 | 0.124 | 0.187 |
| affine | 192 | 0.095 | 0.226 |

**Shipped to live serving: no.** market_shrink improved walk-forward Brier by 0.0050 and log loss by 0.0113.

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

