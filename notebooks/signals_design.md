# Phase D design: signals

Agreed 2026-12-28 (Day 1, hour 1), before looking at any result. The table Phase D works on is
data/interim/features/<SYMBOL>/<day>.parquet (notebooks/features_design.md, Q10).

## Q1. The question
- For each feature at grid time g: does it rank the next move y_h (h = 1, 5, 30 s, in ticks)?
  How fast does that fade? Does a combined model beat the best single feature on days it has
  not seen?
- Not notebook 02. There, OFI explained about two-thirds of the move over the same window, as it
  happens. Phase D asks about the next window: expect much smaller numbers.

## Q2. The measure: IC
- IC = Spearman rank correlation between the feature at g and y_h, on the rows where usable is
  True and y_h is not NaN (features are never NaN on usable rows: notebook 02).
- Ranks, not raw values: a few huge OFI or tvol values would dominate a plain correlation, and
  y_1s is exactly 0 in 27-90% of 1 s windows (ties get the average rank).

## Q3. One IC per day
- Rows are 100 ms apart and windows overlap: y_30s at two neighbouring rows shares 29.9 of its
  30 seconds. 860,000 rows a day are far from 860,000 independent observations, so a t-stat over
  rows would be wildly overconfident.
- So one IC per contract and day, and across the 12 days: mean IC, standard deviation,
  t = mean / (std / sqrt(12)), and the number of days whose IC has the mean's sign.

## Q4. When a feature "predicts" (set in advance)
- |t| >= 3 and the same sign on at least 10 of the 12 research days.
- Small and steady beats big and erratic: a market maker acts on the signal thousands of times
  a day.

## Q5. What is tested and reported
- All 19 features of the table; per contract (SOLUSDT main, XRPUSDT robustness); horizons
  1, 5, 30 s; decay curve at sampling.decay_horizons_s = 1, 2, 5, 10, 30, 60 s.
- Also reported: 2025 (5 days) vs 2026 (7 days); weekends are marked in the config.
- Expected: micro_ticks has the same IC as imb_1 (it is 0.5 x imb_1 at a 1-tick spread).
  l1_size_5min is a scale helper; its IC is shown but not claimed as a signal.

## Q6. Walk-forward models (details agreed on Day 2)
- Train on days 1..k, test on day k + 1, for k = 3..11: 9 test days, always forward in time.
- Scaling, and LightGBM's early stopping, use training days only; never the test day.
- Training rows thinned to every 10th (1 s apart), since neighbouring rows are near copies.
- Baseline to beat: the best single feature, chosen on the training days.
- Per test day: IC of the prediction, R2 in ticks, hit rate on non-zero moves.
- The chosen model's out-of-sample predictions become strategy S3's signal (Phase F).

## Q7. Decay curve and ticks table (agreed 2026-12-30, before the run)
- Targets at 1, 2, 5, 10, 30, 60 s are made from the photos with Phase C's make_targets; the
  saved table only holds 1, 5 and 30 s. Same rows as D1: usable and y_h not NaN.
- Decay curve: the mean IC across the 12 days at each horizon, for the features that pass the
  Q4 rule at 1 s. micro_ticks is left out (it is imb_1).
- Half-life: the first horizon where the mean IC is below half its 1 s value; "> 60 s" if it
  never is. Read it with care: a falling IC can mean the information is used up, or only that
  later moves the feature cannot know pile on top of it (dilution).
- Ticks table, to tell those two apart: imb_1 cut into 10 equal bins over [-1, 1] (a value on
  an edge goes to the bin above; +1 joins the top bin). Per day, the mean y_h in each bin, NaN
  for an empty bin; then the mean over days, one vote per day. If a bin's mean move stops
  growing after some horizon, the information is used up by then. This is an empirical version
  of Stoikov's micro-price adjustment, in ticks.
- Results saved per day under data/interim/research/ (decay_ic_by_day.csv,
  imb_1_moves_by_day.csv).

## Q8. Walk-forward details (agreed 2026-12-30, before any model was fitted)
- Target: y_5s, the horizon S3 will use (D2: 86-89% of imb_1's move arrives by 5 s, with less
  noise than 30 s). Fixed now, so the horizon is not picked after seeing results.
- Features: 18 of the 19. l1_size_5min stays out: it is a scale helper (Q5) whose level moves
  with the price, so a model could use it to tell days apart. The others are not selected by
  the IC table, which saw every research day.
- One model per contract. The choice is made on SOL, the main contract; XRP is the check.
- Fold k (k = 3..11): training days 1..k, the last of them (day k) is the validation day, test
  day k + 1. The validation day picks ridge's penalty and LightGBM's number of trees; then
  the model is refit on all k training days with that setting. Everything a model learns
  (clip bounds, means, stds, penalty, trees) comes from the rows it is fitted on.
- Training and validation rows: every 10th photo (whole seconds), usable, with y_5s. Test
  rows: every usable photo of the test day with y_5s.
- Training and validation targets are clipped at their 0.1% and 99.9% values on the fitting
  rows (both models); test targets are never clipped.
- Ridge: features clipped at their 0.1% and 99.9% values on the fitting rows, then
  standardized with the fitting mean and std; no extra terms. Penalty per row from 0.001,
  0.01, 0.1, 1, 10 (alpha = that x the number of rows, so the grid means the same for 2 or
  11 training days), chosen by the lowest mean squared error on the validation day: the
  same loss LightGBM's early stopping uses.
- LightGBM: fixed settings, no search: 31 leaves, learning rate 0.05, at least 1,000 rows per
  leaf, up to 2,000 trees, early stopping after 50 rounds without improvement on the
  validation day, seed 0, everything else at its default. Raw features.
- Baseline: the feature with the largest |mean IC| at 5 s over the training days, put in
  ticks by a one-feature least-squares fit after the same clip and scale.
- Per test day: IC (Spearman) of the prediction with y_5s; R2 against predicting no move,
  1 - sum (y - pred)^2 / sum y^2; hit rate on rows where y_5s is not 0 (the prediction has
  the move's sign). Then the mean and t across the 9 test days, as in Q3.
- Decision, on SOL: keep ridge unless LightGBM's IC beats ridge's on at least 7 of the 9 test
  days. The chosen model must also beat the baseline's IC on at least 7 of 9; otherwise S3
  uses the single feature.
- Freeze: the chosen model is retrained on all 12 research days the same way (day 12 as the
  validation day), saved, and not changed again; it is what S3 uses on the locked test days.
  The walk-forward predictions for days 4-12 are S3's signal for Phase F on research days.

## Pieces
1. D1 IC table: src/lobmm/research/ic.py, notebooks/03_signals.ipynb part 1
2. D2 Decay curve and ticks table: src/lobmm/research/decay.py, notebooks/03b_decay.ipynb
3. D3 Ridge vs LightGBM, walk-forward: src/lobmm/research/walkforward.py,
   notebooks/03c_walkforward.ipynb; the frozen S3 signal is recorded in reports/s3_signal.json
