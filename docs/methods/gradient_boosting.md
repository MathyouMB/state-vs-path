# Gradient-boosting baseline

Code: `src/evaluation/classifiers.py` (`GRADIENT_BOOSTING`, `classifier_forecasts`).

A non-retrieval baseline, added at the professor's request (D23). It asks whether retrieving
precedents is any better than training a standard classifier on the same state features and
forecasting the outcome directly. If a classifier on those features does as well as the
retrieval methods, the precedent set adds no predictive value beyond the features
themselves.

## Features

The classifier sees the same per-frame state that the interaction-aware distance compares:
`InteractionAwareDistance.frame_features_and_flags`, which gives

- the 13 normalised multi-agent features (ball, centroids, compactness, extent, defensive
  line; `docs/methods/multi_agent.md`);
- the 4 scaled interaction features (pressure, two support distances, closing speed;
  `docs/methods/interaction.md`), NaN in frames with no assigned carrier;
- whether a ball carrier is assigned in the frame (0 or 1).

A tree model needs one fixed-length vector per situation, so the 5 s window is summarised
(`summary_features`). Each of these 18 columns is given as its mean over each of five equal
blocks (1 s each at 25 Hz), in time order, followed by its value at the last frame. That
makes 108 values. A block mean leaves out undefined frames, and a block with none is NaN.
scikit-learn's gradient boosting handles NaN natively, by learning which branch missing
values take. Nothing is imputed.

Why this summary: five block means keep the trajectory at 1 s resolution, as DTW does
along its alignment, and the last frame is the state just before the outcome is decided.
It is a simple, fixed choice, not tuned.

A feature with no defined value anywhere in a fold's training set is left out of that fold's
fit, because scikit-learn's binning fails on it. In practice this only happens on very small
corpora, for example closing speed in the first block when carriers are rare.

## Model and settings

`HistGradientBoostingClassifier` (scikit-learn), with scikit-learn's default
hyperparameters (`GradientBoostingConfig`): learning rate 0.1, 100 iterations, 31 leaves,
at least 20 samples per leaf, no L2 penalty. Early stopping is off. scikit-learn's default,
`"auto"`, also turns it off below 10,000 training samples, which covers this corpus (about
5,800 situations). Setting it explicitly keeps the model from changing as the corpus grows.
With early stopping off, the fit uses no randomness.

The settings are **untuned**, like every other method's (D6). Any tuning must use matches
held out from the test set, for example an inner leave-one-match-out inside each training
fold.

## Protocol

As for every other method (D6):

- **Leave one match out.** For each match, one classifier per target is fitted on the
  labelled situations of every *other* match, and forecasts that match's situations. The
  held-out match's labels never reach its forecasts (tested).
- **Same situations.** The forecasts cover exactly the base rate's queries.
- **Absent classes.** If a class never occurs in a fold's training labels, the classifier
  cannot forecast it. That class gets its probability from the fold's add-one-smoothed
  base rate, and the classifier's forecast is scaled to fill the rest, so log-loss stays
  finite. No other smoothing is applied, unlike the precedent forecasts, which are shrunk
  toward the base rate by `prior_strength`.
- **k.** The forecast does not depend on k. `scores.csv` repeats the same scores at every
  k, so it plots as a flat line in the evaluation browser.
- **Comparisons.** Against the base rate and ball-only, like every method, and every
  retrieval method against the classifier (`report.comparisons`).

## Caveats

- On a tiny corpus the classifier overfits badly. With Metrica alone (2 matches, 275
  situations) each fold trains on about 140 situations. Its log-loss is about 2.5 times
  the base rate's for next action and possession end. Only the full corpus gives it a fair chance.
- 100 untuned boosting rounds can give overconfident probabilities, which log-loss punishes
  more than Brier score. Read the two metrics together.
