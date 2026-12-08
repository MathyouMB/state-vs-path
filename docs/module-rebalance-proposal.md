# Module rebalance: audit and proposal

Status: **done (D23 to D25, D42 and D44), except one method registry (F3), which is still an open
question in `decisions.md`.** Audited at `f63102b` (2026-11-28). The paths below are from then;
`src/README.md` shows the packages today.

## 1. How the packages flow today

```
data/raw ──► dataset_loaders ──(stratalign prepare)──► outputs/corpus (prepared.py)
               idsse, metrica, pff, soccertrack → Match
                                   │
                                   ▼
             segmentation.possessions   Match → PossessionSegment → SituationWindow
             pitch_orientation          SituationWindow → oriented (+x attack)
             segmentation.outcomes      SituationWindow → SituationOutcome
                                   │
                                   ▼
             evaluation.corpus          EvaluationCorpus (assembles the four steps above)
                │                                    │
                ▼                                    ▼
   distance_similarity_functions ──► nearest_neighbor_retrieval_algorithms
                │                                    │
                ▼                                    ▼
   evaluation.methods / protocol ─► prediction / scoring / report ─► run / folders ─► cli evaluate
   evaluation.precedent_search (live)  ─────────────────────────────► cli search, figure, live_browser
   nearest_neighbor_retrieval_algorithms.benchmark (+ augmentation) ─► cli benchmark
```

Sizes: 9.4k lines in 56 modules. Largest: `evaluation/precedent_search.py` (498),
`feature_index.py` (419), `interaction.py` (389), `weighted_mean_bounds.py` (377),
`banded_dtw.py` (373).

The layers themselves are sound: import-linter passes, and nothing needs an upward import.
The problems are *inside* packages: some hold more than one concern, and some small
pieces live in whichever module happened to need them first.

## 2. Findings

| # | Where | What is wrong |
|---|---|---|
| F1 | `evaluation/` | Four concerns in one flat folder: building the corpus (`corpus`, `targets`), the accuracy protocol (`methods`, `protocol`, `prediction`, `scoring`, `report`), run folders (`run`, `folders`), and the live search (`precedent_search`, which is the biggest file and is mostly used by `cli search`, `cli figure` and `tools/live_browser`, not by the evaluation). |
| F2 | `nearest_neighbor_retrieval_algorithms/` | Holds the speed-benchmark harness (`benchmark.py`) and its synthetic data (`augmentation.py`, D15) next to the algorithms. The harness picks distances by name and writes run folders, which is experiment code, not retrieval code. Its run records come from `evaluation.folders` anyway. |
| F3 | three places | Three registries map the same names to the same distances: `evaluation.methods.METHODS`, `precedent_search.SEARCH_METHODS` and `benchmark.benchmark_distance`/`METHOD_NAMES`. They differ only in feature caching. |
| F4 | three places | `Key = tuple[str, str]` is defined in `evaluation.protocol`, `brute_force` and `play2vec_tokens`; `key_of` and `situation_key` are the same function. A situation's identity is a domain concept. |
| F5 | four places | The pitch, 105 × 68 m, is defined in `metrica`, `multi_agent`, `play2vec_tokens` and `visualization.pitch`; `FINAL_THIRD_X_M` lives in `soccer_situation_domain.events`. |
| F6 | `distance_similarity_functions/` | Thread helpers are scattered: `max_threads`/`check_threads` live in `lower_bounds` but are used by `cli`, `evaluation` and the retrievers; `_MAX_THREADS` is copied in `banded_dtw` and `lower_bounds`; `_CHUNKS_PER_THREAD` in `lower_bounds` and `weighted_mean_bounds`. |
| F7 | `brute_force.py` | Acts as the package's utility module: `Key`, `situation_key`, `check_k` and `check_positive_integer` are imported from it by `cascade`, `feature_index`, `augmentation` and `benchmark`. |
| F8 | `distance_similarity_functions/` | 12 flat files in three families: the DTW engine (`banded_dtw`, `lower_bounds`, `weighted_mean_bounds`, the Numba kernels), play2vec (4 files sharing a `play2vec_` prefix, which is a subpackage in all but name), and the hand-built distances (`ball_dtw`, `multi_agent`, `interaction`). `interaction` borrows `DEFAULT_WINDOW_FRAMES` and `MissingBallObservationError` from `ball_dtw`, and `group_columns` from `multi_agent`. |
| F9 | `dataset_loaders/` | Two layers in one folder: the per-source parsers, and the prepared corpus that everything above reads. `prepared.py` imports `freeze` from the private `_cache` module. Looking a prepared match up by id (`find_match`) lives in `cli/search.py`. |
| F10 | `segmentation/possessions.py` | Mixes two steps: events → possessions (`segment_possessions`) and possessions → situation windows (`SituationWindow`, `extract_situations`, `ball_rejection`, `situation_id`, `slice_tracking`). `SituationWindow` is used by five packages, so it is the pipeline's real currency. |
| F11 | `evaluation/corpus.py` and `precedent_search.LiveMatch` | Both assemble segment → extract → orient themselves. `build_corpus` also creates an `InteractionAwareDistance` only to drop situations with incomplete tracking, a hidden link from corpus building to one method. (Noted, not proposed for change: it decides which situations are in the corpus.) |
| F12 | `cli/search.py` | Exports `add_moment_arguments`, `clock` and `find_match` to `cli/figure.py`. Small, but `figure` depending on `search` is surprising. |

`pitch_orientation` (one module) and `visualization` look fine as they are.

## 3. Proposed layout

All of this is inside the existing top-level packages, so the import-linter layers
contract is untouched (tier A). Tier B (section 4) needs a `[tool.importlinter]` change
and therefore your go-ahead.

```
soccer_situation_domain/
    pitch.py             NEW  PITCH_LENGTH_M, PITCH_WIDTH_M, FINAL_THIRD_X_M        (F5)
    situation.py              + SituationKey, situation_key()                    (F4)
    events.py, match.py, tracking.py

dataset_loaders/
    sources/             NEW  one parser per dataset                              (F9)
        idsse.py, metrica.py, pff.py, soccertrack.py
        match_cache.py        was _cache.py; public, since prepared.py uses it
        registry.py           DATASETS
    prepared.py               + find_match (from cli/search.py)

segmentation/
    possessions.py            events → PossessionSegment                          (F10)
    situations.py        NEW  SituationWindow, extract_situations, ball_rejection,
                              situation_id, slice_tracking
    outcomes.py

distance_similarity_functions/
    base.py                   protocols + DEFAULT_WINDOW_FRAMES, the observation errors
    dtw/                 NEW  the Numba engine, moved verbatim (fence)             (F8)
        banded.py, lower_bounds.py, weighted_mean_bounds.py
        threads.py       NEW  max_threads, check_threads, MAX_THREADS,             (F6)
                              CHUNKS_PER_THREAD
    play2vec/            NEW  model.py, tokens.py, sequence.py, skipgram.py       (F8)
    ball_dtw.py, multi_agent.py, interaction.py

nearest_neighbor_retrieval_algorithms/
    base.py                   + check_k, check_positive_integer (out of brute_force) (F7)
    brute_force.py, cascade.py, feature_index.py
    (benchmark.py, augmentation.py move to evaluation/benchmark/)                 (F2)

evaluation/                                                                       (F1)
    corpus.py, targets.py
    methods.py                the single registry, with an uncached variant      (F3)
    protocol.py
    forecasting/         NEW  prediction.py, scoring.py (report.py stays beside run.py)
    records.py                was folders.py, without run_summary (moves to run.py),
                              so benchmarks no longer import evaluation results
    run.py
    benchmark/           NEW  augmentation.py, speed.py (was nn.../benchmark.py)
    precedent_search/    NEW  live_match.py   LiveMatch, LiveQuery, NoQuery
                              search.py       PrecedentSearch, Precedent, Forecast, MethodSearch
                              serialise.py    outcome_dict, query_dict, result_dict

cli/
    moments.py           NEW  add_moment_arguments, clock, clock_row (from search.py) (F12)
```

Moving the benchmark into `evaluation/` is an import going *down*, from evaluation into
the retrievers, so the layers allow it, and it lets one `methods.py` serve the
evaluation, the live search and the benchmark (F3).

## 4. Tier B: optional, needs a `[tool.importlinter]` change

- **`precedent_search` as its own top-level package**, between `evaluation` and `cli`.
  It is the product (live search, figure, live browser), not an experiment. In tier A it
  is a subpackage of `evaluation` instead.
- **A `situation_corpus` layer** between segmentation/orientation and `evaluation`,
  holding the segment → extract → orient → label assembly that `build_corpus` and
  `LiveMatch` both do now (F11).

My recommendation is tier A first. Tier B is worth doing only if `evaluation/` still
reads as too broad afterwards.

## 5. Order of work

**First, the subpackages (D23).** One PR each, stacked in this order, each made only of
moves and import updates:

1. `distance_similarity_functions/dtw/`, with `threads.py` (F6, F8): #106
2. `distance_similarity_functions/play2vec/` (F8): #107
3. `dataset_loaders/sources/` (F9): #108
4. `evaluation/forecasting/` (F1): #109
5. `evaluation/benchmark/`, moved from the retrievers package (F1, F2): #110
6. `evaluation/precedent_search/` (F1): #111

How the PRs departed from section 3:

- `report.py` stays beside `run.py` instead of moving into `forecasting/`. It imports
  `methods` and `protocol`, and `protocol` imports `prediction`, so moving it would make
  the subpackage and its parent import each other. `forecasting/` holds only the
  self-contained maths.
- `find_match` stays in `cli/search.py` for now. Moving it is not part of making a
  subpackage, so it goes with `cli/moments.py` below.

**Then, still to be agreed** (open questions in `decisions.md`):

- Domain: `pitch.py`, and `SituationKey`/`situation_key` (F4, F5).
- Retrievers: the helpers move out of `brute_force` into `base` (F7).
- Split `segmentation/possessions.py` (F10).
- `folders.py` → `records.py`, with `run_summary` moved to `run.py`.
- One method registry instead of three (F3). This is the only step that rewrites code, not
  just moves it.
- `cli/moments.py`, with `find_match` (F12). `find_match` stays in `cli`: it exits with a
  message naming `--dataset`, which is command-line behaviour.
- Tier B (section 4).

For every step: `git mv` so history follows the file; move the tests to mirror `src/`;
update the package READMEs, `docs/methods/` links and the imports in `tools/`; Numba
kernels move unedited (fence). The kernels use `cache=True`, so the first run after a
move compiles them again. That costs time once and changes no results.

## 6. Still open

1. Tier B (section 4) needs a `[tool.importlinter]` change.
2. The non-subpackage moves listed under "then" in section 5.

Settled for the subpackage PRs: the benchmark moves to `evaluation/benchmark/`, and files
are renamed when they move (`play2vec_tokens.py` → `play2vec/tokens.py`). Package names
stay as they are (D18).
