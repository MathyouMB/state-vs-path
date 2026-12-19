# Decisions

> ⚠️ These are instructions given to the AI coding agents that worked on this repository: the decisions they were told to follow, recorded as they were made.

Project decisions that are not obvious from the code: what was agreed, with whom, and why.
Agents and contributors must follow these. Do not reverse one without asking the user. Add new
decisions at the end of the log, and move an open question into the log once it is settled.

Documents some decisions cite, such as `docs/methods/` and `docs/module-rebalance-proposal.md`,
were removed after the [`dec-18` release](https://github.com/MathyouMB/state-vs-path/releases/tag/dec-18),
which still has them.

## Decision log

### D1. SkillCorner is excluded from the corpus

- **Date:** 2026-11-25
- **Agreed by:** Matthew and the course professor
- **Decision:** SkillCorner open data is not used in the retrieval corpus, the experiments or the
  reported results. Do not write a SkillCorner loader or add SkillCorner situations to the corpus.
- **The data stays.** `data/raw/skillcorner/` is kept as it is; it is excluded only from the
  corpus, not deleted. It stays listed in the README's download table, and the data inspector may
  still read it.
- **Why:** it is the only 10 Hz source, a different broadcast tracking product (with off-camera
  players extrapolated). The other datasets are 25–30 Hz.
- **Consequences:**
  - SkillCorner is the only dataset excluded so far. The corpus is Metrica + IDSSE + PFF World
    Cup 2022 + SoccerTrack (see D3).
  - The paper must state that SkillCorner was excluded, and why.

### D2. Use kloppy where it supports a format; parse the rest ourselves

- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:** add kloppy (PySport, BSD-3) as a dependency, and use it to read a dataset's files
  wherever it supports that format. Where it does not, `dataset_loaders/` keeps its own parser.
  Either way the loaders return our own domain types, and no other package imports
  kloppy. Metrica is migrated first; IDSSE and PFF follow once Metrica is shown to be unchanged.
- **Why:** the research program names kloppy as the canonical loader (Section 2.2, and the S0.1
  data platform), and it saves writing several parsers by hand.
- **What kloppy covers** (kloppy 3.19.1, checked against our local files on 2026-11-27):

  | Dataset | Tracking | Events |
  |---|---|---|
  | Metrica Games 1–2 (legacy CSV) | kloppy, tested in full | **not supported**: own parser |
  | Metrica Game 3 (EPTS + JSON) | kloppy, smoke-tested only | kloppy, smoke-tested only |
  | IDSSE (Sportec XML) | kloppy, tested in full (equals raw XML) | kloppy, tested (orientation and alignment) |
  | PFF World Cup 2022 | players: kloppy (smoothed); ball: own parser (raw, see D7); tested | **not supported**: own parser, tested |
  | SoccerTrack (GSR + BAS) | **not supported**: own parser, tested | **not supported**: own parser, tested |

  "Smoke-tested" means one match opened and a few hundred frames, or all events, were read. It
  does not mean the output has been checked for correctness. Each loader needs its own checks
  when it is built.
- **Known issue:** kloppy's Metrica CSV reader stores `1 - y`, which mirrors the pitch relative
  to Metrica's documentation. Our adapter undoes this. Check y-axis orientation for every other
  provider too.
- **Known issue (IDSSE):** the raw events are loosely annotated. At its frame, a pass or shot
  starts a median of 5-6 m from the tracked ball (90th percentile about 20 m), against 0.35 m
  for Metrica, and no constant time shift fixes it. Orientation is correct. Event times are good
  enough for possession segmentation; event positions should not be treated as exact. The paper
  should mention this.
- **Type checking:** kloppy has inline annotations but ships no `py.typed` marker, so mypy rejects
  the import. A `[[tool.mypy.overrides]]` entry for `kloppy.*` sets
  `follow_untyped_imports = true`, so mypy reads kloppy's annotations and still checks our calls
  into it. Matthew added this override himself; agents may not edit `[tool.mypy]`.

### D3. SoccerTrack is in the corpus

- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:** SoccerTrack (`data/raw/soccertrack/`) is part of the retrieval corpus. Its
  10 full matches at 25 Hz provide all 22 players in pitch metres (the `gsr/` annotations),
  frame-aligned events (`bas/`, about 2,000 per match) and a ball track (`ball/`).
- **Not used:** `mot/` holds 4-minute image-space bounding boxes with no ball, and `raw/` holds
  calibration provenance; neither is retrieval input.
- **Loader:** `dataset_loaders/soccertrack.py`, our own parser (kloppy cannot read it). The
  multi-gigabyte GSR files are read with a byte-level scan, not a full JSON parse. SoccerTrack's
  y axis points toward the main camera, the mirror image of the other datasets, so the loader
  negates y for players and ball (checked against image positions in the raw files).
- **Ball track:** used as-is, with results reported with and without SoccerTrack (D8).
- **Known issue: coarse positions.** SoccerTrack positions are snapped to a 100 x 100 grid
  over the pitch (1.05 m along x, 0.68 m along y): 100% of player coordinates and about 85% of
  ball coordinates lie on it, and a player stays in the same cell in about 88% of frames. Speeds
  computed over short lags jump (one cell in 0.2 s reads as about 5 m/s), which mostly affects the
  interaction features (closing speed, pressure, support). See the open question below.

### D4. PFF's estimated positions are used like any other position

- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:** PFF World Cup 2022 tracking is used as delivered. Positions marked `ESTIMATED`
  (and those with `LOW` confidence) are treated exactly like `VISIBLE` ones: no filtering, no
  down-weighting, no separate analysis.
- **Why:** PFF tracking comes from the broadcast, so off-camera players are estimated. Filtering
  is not workable: in a sample of 3 matches (every 30th frame, about 20,000 frames), 53–61% of
  player positions and 32–38% of ball positions were `ESTIMATED`, and **no frame had every player
  `VISIBLE`**.
- **Consequences:**
  - The PFF loader does not need to keep the visibility or confidence flags.
  - The paper must say that about half of PFF's player positions are estimates, not
    observations, and give the figures above.

### D5. The corpus is normalised to 25 Hz

- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:** every dataset in the corpus is delivered to the rest of the pipeline at 25 Hz
  (0.04 s per frame), the most common native rate.
- **Per dataset:** Metrica, IDSSE and SoccerTrack are already 25 Hz and pass through
  unchanged. PFF World Cup 2022 (29.97 Hz) is downsampled to 25 Hz in its loader.
- **Method (PFF):** linear interpolation onto a 25 Hz grid on PFF's video clock (output frame `k`
  is at `k / 25` s), after dropping PFF's intentionally duplicated frames. A position is missing
  if either neighbouring source frame lacks it, or if they are more than 1.5 source frames apart.
  Details are in `src/adapters/driven/dataset_loaders/pff.py`.
- **Why:** one frame rate means a 5 s situation is always 125 frames, and DTW windows, velocity
  lags and segmentation thresholds mean the same thing in every dataset.
- **Consequences:** loaders resample; nothing downstream needs to know a dataset's native rate.

### D6. Outcome labels and the evaluation protocol

- **Date:** 2026-11-27
- **Agreed by:** Matthew chose the outcome labels. The protocol follows the program (P4-a, step
  4), the proposal (Section 4.3) and Section 9; parameter values marked *default* are not tuned
  and can be revisited.
- **Outcome labels** (code: `segmentation/outcomes.py`, `soccer_situation_domain/events.py`):
  - **Next action:** the possessing team's first event after the 5 s window. The classes are
    pass, shot, loss (ball lost, ball out, unmarked turnover) and stoppage (foul won).
  - **Possession end:** how the possession ends. The classes are shot, turnover, out_of_play
    and foul_won.
  - **Final third:** whether the ball is in the attacking third (x > 17.5 m, canonical
    orientation) at any observed frame after the window, before the possession ends.
  - **Excluded:** situations whose possession ended *inside* the 5 s window. Their outcome is
    visible in the query, so they get no labels and are left out entirely. A label that is
    otherwise undefined (for example, a possession cut by the period end) is skipped for that
    target only.
- **Protocol** (code: `evaluation/`):
  - **Leave one match out.** Each situation is a query; its precedents and its base rate come only
    from other matches.
  - **Same situations for every method.** Situations whose tracking is too incomplete for the
    multi-agent distances are excluded for all methods, base rate included.
  - **Forecasts.** The base rate is add-one-smoothed class frequencies of the other matches. A
    precedent forecast is the k neighbours' outcome frequencies, shrunk toward that base rate by
    1 pseudo-observation (*default*).
  - **k.** k = 20 is the primary value, fixed in advance (*default*). k in {5, 10, 20, 40} is
    reported as a sensitivity check, never used to pick a winner. Any future tuning (k, prior
    strength, distance weights) must use matches held out from the test set.
  - **Scores.** Multi-class Brier score (sum over classes, range 0 to 2) and log-loss; lower is
    better.
  - **Comparisons.** Each method against the base rate, each method against ball-only, and each
    interaction ablation against the full interaction distance. Each comparison reports a
    paired bootstrap 95% interval on the mean score difference, resampling whole matches
    (D63; until D63 it resampled situations).
  - **Ablation.** The interaction-aware distance is re-run with one interaction group's weight
    set to 0 (pressure, support, closing speed).

### D7. PFF: raw ball, smoothed players

- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:** the PFF loader uses PFF's *raw* ball track (`balls`) and its *smoothed* player
  positions (`homePlayersSmoothed` / `awayPlayersSmoothed`).
- **Why:**
  - Per PFF's tracking specification, the smoothed ball is built from the event data: it is
    placed at the ball carrier and linearly interpolated between events. Inside a 5 s situation
    it therefore drifts toward where the *next* event happens, which leaks the future into the
    query. Measured raw vs smoothed ball distance: median 1.8–3.6 m, 90th percentile 7–24 m.
  - The smoothed players are only a Kalman filter over the tracked trajectories, with no event
    input, and sit a median 0.3–0.6 m from the raw positions.
- **Consequences:**
  - kloppy reads only the smoothed positions, so it is used for the players and the raw ball is
    read by our own code (one extra pass over the tracking file).
  - The raw ball is missing in about 30–40% of frames. Situations with any missing ball frame are
    rejected by the existing extraction rule, which removes some PFF situations.

### D8. SoccerTrack's ball is used as-is; results are reported with and without SoccerTrack

- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:** the SoccerTrack loader uses its ball track as delivered, interpolated between
  event anchors. Every result that includes SoccerTrack is also reported with SoccerTrack
  excluded.
- **Why:**
  - SoccerTrack has no observed ball to use instead, unlike PFF (D7).
  - The ball-only baseline, StratAlign (`sources/stratalign_paper.pdf`), itself represents the
    ball by event locations: StatsBomb event data only, no tracking data and no SoccerTrack. So an
    event-anchored ball is in line with the method we compare against.
  - The cost: inside a 5 s situation, the ball after the last event in the window is interpolated
    toward the *next* event, which can leak future information into the query. StratAlign's
    representation has no such step. Reporting with and without SoccerTrack measures whether this
    matters.
- **Consequences:**
  - The evaluation must be able to run on the corpus with and without SoccerTrack.
  - The paper must explain the event-anchored ball and its possible leak, and show both results.
  - The checkpoint paper leaves SoccerTrack out instead (D57).

### D9. The corpus is closed; every loader returns the shared domain types

- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:** no further datasets will be added. The corpus is Metrica, IDSSE, PFF World Cup
  2022 and SoccerTrack. All four loaders return `soccer_situation_domain.match.Match`, whose
  events are `MatchEvent`s typed by the shared `EventType` enum. The Metrica-named types
  (`MetricaMatch`, `MetricaEvent`) are gone.
- **The vocabulary:** `EventType` has the nine classes of Metrica's event feed (SET PIECE,
  RECOVERY, PASS, BALL LOST, BALL OUT, SHOT, FAULT RECEIVED, CHALLENGE, CARD). Every loader
  already translated into exactly these, and Metrica Sample Games 1–2 use exactly these nine.
  Because the corpus is closed, the vocabulary is fixed: an event type a loader cannot map is a
  load error, not a string the pipeline silently ignores.
- **Also moved into the domain:** the corpus frame rate (`FRAME_RATE_HZ`, `FRAME_SECONDS`, per
  D5) and the `HOME`/`AWAY` team labels, which were defined separately in several packages.
- **Checked:** pipeline output for one match per dataset (tracking arrays, events, possessions,
  situations, rejection counts, outcome labels) hashed identically before and after the change.
- **Why:** the shared types are what a prepared-corpus file format and a single evaluation entry
  point will be built on, so they should not be named after one provider.

### D10. The domain types keep only what the pipeline reads

- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:** a field stays in `soccer_situation_domain` only if code after the loaders
  (segmentation, orientation, distances, retrieval, evaluation, visualization, scripts) reads it.
  Each dataset has been validated, so fields that only the loaders' own checks or the tests read
  are removed.
- **Removed:** `MatchEvent.subtype`, `start_time`, `end_time`, `from_player`, `to_player`,
  `start_x/y`, `end_x/y`; `Match.home_player_ids`/`away_player_ids`; `Situation.possession_id`.
  A `MatchEvent` is now team, type, period, start frame and end frame.
- **Checks removed with them:** each loader's check that every event's players are on the team
  sheet, and the real-data tests that IDSSE and PFF event positions line up with the tracked ball
  and that Metrica shots point toward the goal the team attacks. The measurements those tests
  made are kept in D2. The tests that tracking positions equal the raw files are kept; they now
  match each raw position against the players at its frame instead of looking it up by player id.
- **Checked:** pipeline output for one match per dataset (tracking, events, possessions,
  situations, rejection counts, outcome labels) hashed identically before and after.
- **Consequence:** a prepared-corpus file only needs these fields. Adding one back (for example
  event positions) means re-adding it to every loader.

### D11. The project is StratAlign 2.0; the original StratAlign is "StratAlign 1.0"

- **Superseded in part by D62:** the project is now State vs. Path. StratAlign 1.0 still names
  the original method.
- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:** the project is called StratAlign 2.0, the name the research program gives
  Project 4 (`sources/cards_soccer_analytics_research_program.pdf`, section 6). The name covers
  all of Project 4 (P4-a now, P4-b later), so nothing user-facing is named after P4-a. The
  original, ball-only StratAlign is called **StratAlign 1.0**, as the program does, wherever it
  could be confused with this project; in the code the method stays `ball`.
- **Why:** the project is being broadened to P4-b, and the lab and our proposal already use this
  name.
- **Consequences:**
  - The command-line entry points use an `svp` prefix (for example `svp prepare`
    and `svp evaluate`), not `p4a`.
  - The paper calls the ball-only baseline "ball-only (StratAlign 1.0)".
  - The GitHub repository was renamed to `stratalign2` on 2026-11-27, and the `pyproject.toml`
    project follows it (D12). The logo and the local folder are not renamed.

### D12. The command line: a `cli` package and a prepared corpus of whole matches

- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:**
  - **Entry points.** The project has one command, `svp`, with a subcommand per entry
    point: `svp prepare` now, `svp evaluate` next. They live in the `cli`
    package, which only parses arguments, calls library code and prints the result. Pipeline
    logic stays in the other packages.
  - **Prepared corpus.** `svp prepare` writes whole normalised matches, not situations:
    one folder per match with `match.json` (metadata and events, readable JSON) and
    `tracking.npz` (the arrays, exactly as the loader returned them). The format is described
    in `src/adapters/driven/prepared_corpus/matches.py` (D42). Whole matches keep the tracking after each
    situation, so new outcomes or window lengths never need the raw data again.
  - **Targets.** `svp evaluate` starts with the three D6 targets only. Player-based
    targets need their own decision first.
  - **Old script.** `scripts/evaluate_retrieval.py` is deleted once `svp evaluate`
    reproduces its `scores.csv` and `comparisons.csv` exactly on Metrica. Deleted on 2026-11-28,
    once the parity below was confirmed.
  - **Project name.** The `pyproject.toml` project is renamed from `p4a` to `stratalign2`, the
    repository's name (D11).
- **Checked:**
  - All 50 prepared matches read back equal to their raw loaders' output (events, and every
    array including NaNs). A prepared match loads in 0.01-0.03 s, against 7-40 s from raw.
    The corpus takes 5.4 GB.
  - Parity: on Metrica with every method (play2vec included), `svp evaluate` writes
    `scores.csv`, `comparisons.csv` and `calibration.png` byte-identical to
    `scripts/evaluate_retrieval.py`'s, in 27 s against 42 s.
- **Import contract:** Matthew added `cli` to `[tool.importlinter]`, as a root package and as
  the top layer above `evaluation`, so no other package may import it.

### D13. Tools live in `tools/`, one package each

- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:** interactive tools that are not part of the pipeline (starting with a web page
  for browsing the prepared corpus and playing matches back) live in `tools/<name>/`, each its
  own Python package, installed with the project (listed under
  `[tool.hatch.build.targets.wheel] packages`) and run with `uv run python -m <name>`.
- **First tool:** `tools/corpus_browser`, which reads the prepared corpus (D12) through
  `dataset_loaders.prepared` and shows possessions from `segmentation`. It uses only the
  standard library and the project's own dependencies: no web framework, no JavaScript build.
- **Why:** a tool is a consumer of the library, like `cli`, but it is not an entry point of the
  pipeline, and a web tool brings its own static files.
- **Not yet decided:** `tools/` is outside `[tool.mypy] files` and the import contracts, which
  agents may not edit. Whether to add it (and as which layer) is for Matthew.
- **Changed by D44:** the web pages are driving adapters, in `src/adapters/driving/`. They are run
  the same way, and mypy and import-linter cover them.

### D14. P4-b is in scope, but P4-a comes first and master always stays submittable

- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:** P4-b (indexing, lower bounds and scale; research program, Project 4, Stage 2) is
  in scope, and parts of it are built in this repository. P4-a and its submission (the proposal's
  claims and the paper due 2026-12-18) take priority. P4-b work must never break P4-a:
  `master` is always in a state that could be submitted.
- **In practice:**
  - **Additive by default.** P4-b code goes in new modules, new options or new subcommands.
    Defaults stay as P4-a uses them: `svp prepare` and `svp evaluate` behave the
    same unless an option asks for P4-b behaviour (for example, retrieval stays brute force
    by default).
  - **Shared code keeps P4-a's results.** A P4-b change to code P4-a uses (for example a faster
    DTW in `distance_similarity_functions`) must leave P4-a's output unchanged. Check this as
    D12 did: `svp evaluate` on Metrica writes byte-identical `scores.csv` and
    `comparisons.csv` before and after, and the PR says so.
  - **P4-a first when they compete.** If a P4-b change would delay or risk a P4-a deliverable,
    it waits.

### D15. Augmented and synthetic situations are for speed benchmarks only

- **Date:** 2026-11-27
- **Agreed by:** Matthew asked for the P4-b index, augmentation and benchmark; the rule
  itself is the research program's (P4-b: "synthetics for performance benchmarking only,
  never for quality claims").
- **Decision:** situations made by `evaluation.benchmark.augmentation`
  (mirror, time warp, player permutation, jitter), and any later synthetic data such as
  Google Research Football, are used only to measure speed and pruning at 10^5-10^6
  segments. They never enter an evaluation corpus, and no quality result (Brier score,
  log-loss, comparisons) is computed on them.
- **How it is kept apart:** augmented ids contain `+aug` (`is_augmented`), and only the
  benchmark builds augmented corpora; `svp evaluate` reads the prepared corpus only.
- **Known limitation, to report with any benchmark:** a variant is close to its source.
  On the real corpus the median `multi_agent` distance from a situation to one of its
  variants is about a third of the distance to its nearest real neighbour from another
  match (0.013 against 0.036; for `ball`, 3.2 against 3.3). An augmented corpus is
  therefore denser than real data of the same size, which probably makes pruning
  easier. Variants keep their source's match, so excluding a query's match excludes
  them too.

### D16. Every evaluation gets its own timestamped folder, described by `evaluation.json`

- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:** `svp evaluate` writes each evaluation into a new folder,
  `outputs/evaluations/<YYYY-MM-DD_HH-MM-SS>[_<name>]/`, instead of overwriting
  `outputs/evaluation/`. The folder holds the run on every chosen dataset, the D8 rerun in
  `without_soccertrack/`, and an `evaluation.json`: status (`running`, `complete`, `failed`,
  `interrupted`), start and end time, the command, the git commit and whether tracked files had
  uncommitted changes, package versions, the datasets, every setting and a summary of each run.
  The evaluation browser lists every evaluation folder, newest first.
- **Options:** `--runs-dir` (default `outputs/evaluations`), `--name` (a label added to the
  folder name), and `--output-dir` to write into one exact folder instead.
- **Why:** many evaluations can be kept and compared side by side. The record also makes an
  evaluation's provenance checkable: the first full run (2026-11-27) had its distance code
  edited in the same checkout while it ran, which nothing on disk recorded.
- **Results are unchanged:** the folder layout and metadata are new, but every run's
  `scores.csv`, `comparisons.csv`, `calibration.png` and `run.json` are written exactly as
  before (D14).
- **Older results:** `outputs/evaluation/` from before this change is left in place. The browser
  still reads it with `--results outputs/evaluation`.

### D17. Benchmarks are kept like evaluations: one timestamped folder each

- **Date:** 2026-11-28
- **Agreed by:** Matthew
- **Decision:** `svp benchmark` writes each benchmark into a new folder,
  `outputs/benchmarks/<YYYY-MM-DD_HH-MM-SS>[_<name>]/`, the same way as D16 for
  evaluations, instead of overwriting `outputs/benchmark/<method>/`. The folder holds
  `results.csv`, `run.json` and a `benchmark.json`: the same record as `evaluation.json`
  (status, start and end time, the command, git commit and dirty flag, package versions,
  datasets, settings), plus the method, the hardware and a per-size summary.
- **Options:** `--runs-dir` (default `outputs/benchmarks`), `--name`, and `--output-dir` for
  one exact folder, as for `evaluate`.
- **Why:** benchmark numbers are timings, which depend on the code, the machine and what else
  was running, so each one needs its provenance and none should overwrite another.
- **Older results:** the first benchmarks (2026-11-27) are left in `outputs/benchmark/` as
  they were. They have no record: they ran the code later committed as 57beda4 (merged in
  #30), on an Apple M4 Max.

### D18. The code should read without comments

- **Date:** 2026-11-28
- **Agreed by:** Matthew
- **Decision:** the code in `src/` is a research artifact, and it should be clear to a human
  reader from its names and structure alone. The conventions are in `AGENTS.md`, under
  "Readable code". Method rationale (why a scale, a threshold or a heuristic was chosen, earlier
  versions, diagnostic numbers) goes in `docs/methods/`, not in docstrings.
- **How it is done:** in small PRs that change no behaviour and no performance: renames, named
  constants, type-only changes, and moving prose into `docs/methods/`. Nothing that needs a
  change to the `[tool.*]` sections of `pyproject.toml`.
- **Not decided yet:** shorter package names, and ruff rules that enforce naming or docstring
  length. Both change the configuration, so they wait for the user.

### D19. The live demo (P4-c) replays recorded matches instead of streaming tracking

- **Date:** 2026-11-28
- **Agreed by:** Matthew
- **Decision:** the P4-c demo is built now, before P1-a, by replaying the prepared matches
  frame by frame as if they were live. The retrieval is real: the possession in progress is
  the query, searched exactly against the corpus as it grows (a prefix of up to 5 s, compared
  with the first as many frames of every situation from *other* matches), under every
  distance, with the same forecasts as the evaluation (D6). Only the input is faked: recorded
  ground-truth tracking stands in for streaming tracking from broadcast video. There is no
  video, so the program's "OCR-aligned video clips" become a pitch preview of each precedent.
- **Where:** one search interface, `precedent_search` (`LiveMatch`,
  `PrecedentSearch`), used by `svp search` and by `live_browser`.
- **Why:** none of the remaining P4-b items (prefix signatures, clusters, the set-valued
  distance, Google Research Football) is needed for it: at the real corpus size a fresh exact
  search on each update takes milliseconds.
- **Reporting:** anything written about the demo says the input was replayed, not streamed.

### D20. Simplification passes follow `docs/code-simplification.md`

- **Date:** 2026-11-28
- **Agreed by:** Matthew
- **Decision:** cleanup and refactor work follows `docs/code-simplification.md`, which adapts
  the `code-simplification` skill from addyosmani/agent-skills (MIT) to this project. It is
  linked from `AGENTS.md`, so every agent reads it, and not only Claude Code.
- **Why:** future changes should be consistent with the first simplification pass (PRs from the
  `simplify/*` branches). The guide is kept in `docs/` because agents may not edit `.claude/`. A
  Claude Code skill in `.claude/skills/` that points at this file is left to Matthew.

### D21. Retrieval figures come from `svp figure`, not demo scripts

- **Date:** 2026-11-28
- **Agreed by:** Matthew
- **Decision:** `scripts/demo_retrieval.py`, `scripts/compare_retrieval.py` and
  `scripts/demo_retrievals/` are deleted. They loaded raw data and rebuilt their own
  segmentation. The pitch figure of a query and its precedents is now
  `svp figure --match … --at …`: the same query and exact search as
  `svp search` (D19), over the prepared corpus, drawn with
  `visualization.pitch.comparison_figure` and saved under `outputs/figures/`.
- **Why:** one pipeline for every retrieval result, so a figure can never show a different
  query or corpus from the one the evaluation and the live browser use. The figure stays
  available for the paper.

### D22. The raw-data inspector is retired

- **Date:** 2026-11-28
- **Agreed by:** Matthew
- **Decision:** `scripts/inspect_datasets.py` and the `src/data_inspection` package are deleted.
- **Why:** they were for choosing the corpus, which is now settled (D1 and later). Nothing
  imported them, two of their six inspectors covered data the corpus excludes (SkillCorner, D1,
  and a SoccerTrack sample since removed, D56), and the corpus datasets are now read through
  their loaders (`svp prepare`) and can be viewed in `live_browser` (D28). To look inside
  a new dataset, write its loader.

### D23. Packages are split into subpackages, one PR each

- **Date:** 2026-11-28
- **Agreed by:** Matthew
- **Decision:** the subpackages proposed in `docs/module-rebalance-proposal.md` (section 3) are
  made first, inside the existing top-level packages, so the import-linter layers do not
  change: `distance_similarity_functions/dtw/` and `play2vec/`, `dataset_loaders/sources/`,
  and `evaluation/forecasting/`, `benchmark/` and `precedent_search/`. Each is its own PR,
  made of file moves (`git mv`) and import updates only, with the tests moved to mirror `src/`.
- **Checks:** besides `scripts/check.sh`, each PR runs `svp search`, `figure`,
  `benchmark` and `evaluate` on the prepared corpus before and after the change, and shows
  that the outputs are identical once timings are left out (figures compared pixel by pixel).
- **Not decided yet:** the larger changes in section 4 of the proposal, and the
  single-module moves in section 5. See the open questions.

### D24. The remaining rebalance moves are made, except the method registry

- **Date:** 2026-11-28
- **Agreed by:** Matthew
- **Decision:** after D23, four more moves are made, one PR each and checked the same way
  (moves and renames only, identical `svp` output):
  - `soccer_situation_domain` gets `pitch.py` (`PITCH_LENGTH_M`, `PITCH_WIDTH_M`,
    `FINAL_THIRD_X_M`) and one situation key (`SituationKey`, `situation_key`), replacing
    the copies in the loaders, distances, retrievers, visualization and evaluation.
  - The retrievers' shared helpers move out of `brute_force` into `base`.
  - `segmentation/possessions.py` is split: situation windows go to `situations.py`.
  - `cli/moments.py` holds the arguments, clock helpers and `find_match` that `search`
    and `figure` share. `find_match` stays in `cli`, not `dataset_loaders/prepared.py` as
    first proposed: it exits with a message that names a command-line option.
- **Not decided yet:** one method registry instead of three, and the larger steps (tier B).

### D25. `precedent_search` is its own top-level package

- **Date:** 2026-11-28
- **Agreed by:** Matthew
- **Decision:** `evaluation/precedent_search/` becomes the top-level package
  `precedent_search`, a layer of its own between `cli` and `evaluation` in the import-linter
  layers contract. It is also added to `root_packages`, to the domain contract's forbidden
  modules, and to the wheel's packages. `evaluation` now holds only the experiments
  (accuracy and the speed benchmark); the live search that `svp search`, `figure`
  and the live browser use reuses its corpus, targets and forecasts from above.
- **Why:** the search is the product (P4-c, D19), not an experiment, and nothing in
  `evaluation` imports it.
- **Not decided yet:** the `situation_corpus` layer (the other half of the proposal's
  section 4).
- **Changed by D44:** `precedent_search` is beside `evaluation`, not above it. Both start from
  `situation_corpus`, and neither imports the other.

### D26. A gradient-boosting classifier is the non-retrieval baseline

- **Date:** 2026-11-28
- **Agreed by:** Matthew, following the professor's feedback on the proposal (Ahmed El-Roby,
  2026-11-10: "Would you add a non-retrieval baseline (gradient boosting on the same state
  features)?").
- **Decision:** `svp evaluate` also scores `gradient_boosting`, a classifier that
  forecasts each target directly from the situation's state features. It retrieves nothing.
  It is on by default (`--classifiers`; give none to skip it), and `EvaluationConfig.classifiers`
  holds it apart from the retrieval `methods`.
- **How:** scikit-learn's `HistGradientBoostingClassifier` with its default settings,
  untuned, early stopping off. It is fitted per held-out match on the other matches only, one
  model per target, on a 108-value summary of the interaction distance's per-frame features
  (five 1 s block means and the last frame of each feature, plus carrier assigned). The
  details are in `docs/methods/gradient_boosting.md`.
- **Comparisons added:** gradient boosting against the base rate and against ball-only, as
  for every method, and every retrieval method against gradient boosting.
- **Dependency:** scikit-learn (BSD-3). LightGBM and XGBoost were ruled out: their macOS
  wheels need libomp from Homebrew. scikit-learn ships no `py.typed` marker, so mypy needs a
  `[[tool.mypy.overrides]]` entry for `sklearn.*` with `follow_untyped_imports = true`, like
  kloppy's (D2). Matthew authorised the agent to add it in this one PR; agents may not
  otherwise edit `[tool.mypy]`.
- **Checked:** with `--classifiers` given no values, `svp evaluate` on Metrica (ball,
  multi_agent, interaction) writes `scores.csv`, `comparisons.csv` and `calibration.png`
  byte-identical to master's (D14), checked again after the D23-D25 refactor.
- **Not decided:** whether play2vec becomes optional (the professor's other suggestion), and
  whether the classifier's settings are tuned, which would need an inner split on training
  matches.
### D27. `src/README.md` diagrams the packages and entry points, and is kept current

- **Date:** 2026-11-28
- **Agreed by:** Matthew
- **Decision:** `src/README.md` shows, in Mermaid, how the packages depend on each other
  and what each entry point calls: `svp prepare`, loading the prepared corpus
  (`load_corpus`), the CLI subcommands (`evaluate`, `search`/`figure`, `benchmark`) and
  the live browser. `AGENTS.md` requires the diagrams to be updated in the same PR as any
  change to packages, modules, cross-package imports or entry-point calls.
- **Why:** after the module rebalance (D23 to D25), a reader needs one page that shows how
  the pieces fit together.

### D28. The corpus browser is folded into the live browser

- **Date:** 2026-11-28
- **Agreed by:** Matthew
- **Decision:** `tools/corpus_browser` is deleted. `live_browser` is the one tool for
  looking through the prepared corpus, and the P4-c demo. It took over what only the
  corpus browser had: the period's events (a tab beside the possessions, on the left, with
  the same filter), shot and set-piece ticks on the timeline, event labels on the pitch,
  the ball-trail switch, `N`/`P` through events and the 16× speed. The playback code moved
  to `live_browser/playback.py`, with its tests.
- **Why:** the two tools shared their playback code and page, and the live browser
  imported the corpus browser for it, a dependency between tools that nothing checks.
  Only the events panel differed.

### D29. Every distance is mirror-invariant (left-right)

- **Date:** 2026-11-28
- **Agreed by:** Matthew, following the research program: the distance must be
  "role-permutation- and left–right-flip-invariant", with "mirrored/permuted copies [...]
  distance-zero" verified by construction (Project 4, problem statement and P4-a step 2).
- **Decision:** every retrieval distance (`ball`, `multi_agent`, `interaction` and its
  ablations, `play2vec`) treats a situation and its reflection across the pitch's long axis
  (y -> -y) as the same situation: d(a, b) = min(d0(a, b), d0(mirror(a), b)), where d0 is
  the distance without invariance. It is the default, not an option on the command line;
  `mirror_invariant=False` in the library gives d0. play2vec, which is learned and not
  mirror-symmetric, takes the smallest of the four distances between a, b and their mirror
  images. Details: `docs/methods/mirror_invariance.md`.
- **How:** each DTW distance names the feature columns a reflection negates (the ball's and
  the two team centroids' y), scores the query and its negated copy with the same kernels,
  and keeps the smaller value. The lower bounds take the smaller of the two bounds, which is
  still a lower bound, so the cascade and the feature index stay exact (tested against brute
  force). A query costs about twice as much; memory is unchanged. Measured with
  `svp benchmark --method multi_agent` (one thread, Metrica + IDSSE seeds, Apple M4
  Max): median query 14.2 -> 24.4 ms at 10^4 situations and 96.9 -> 193.5 ms at 10^5, every
  exhaustive check identical.
- **Checked:**
  - A mirrored copy is at distance exactly 0 under every distance, and mirroring either side
    or both gives the same distance (`tests/core/domain/distance_similarity_functions/test_mirror.py`,
    play2vec's tests, and the feature index's).
  - With `mirror_invariant=False` on every distance, `svp evaluate` on Metrica
    writes `scores.csv`, `comparisons.csv` and `calibration.png` byte-identical to master
    (175cfba), so the only change is the mirror.
- **Consequences:**
  - P4-a's results change, an explicit exception to D14. The final evaluation is run on the
    mirror-invariant distances. On Metrica alone (275 situations) the changes are small
    and in both directions, which is too few situations to read anything from.
  - The gradient-boosting baseline (D26) is not a distance and is unchanged.
  - The speed benchmark's mirrored variants (D15) are now as close to their sources as
    unmirrored ones, which makes an augmented corpus denser still. Report it with any
    benchmark. Benchmark timings from before D29 are not comparable with later ones.

### D30. The clustered index is an opt-in benchmark option

- **Date:** 2026-11-29
- **Agreed by:** Matthew
- **Decision:** `ClusteredFeatureIndex` (P4-b; `docs/methods/clustered_index.md`) is merged as
  an option of the speed benchmark only: `svp benchmark --index clustered`. The flat
  `FeatureIndex` stays the default there and in `search`, `figure` and the live browser, and
  `evaluate` keeps ranking by brute force.
- **Why:** its results are identical, but it is faster only on large corpora (multi_agent, 12
  threads, M4 Max: 5.3x at 10^6, 1.8x at 10^5, about 10% slower at 10^4), needs about twice
  the memory, and the real corpus (about 5,800 situations) is below where it helps. Its gain at
  10^6 is measured on augmented situations, which make its boxes tighter than real ones would
  (D15, D29); report that with any number from it.
- **Checked (D14):** `svp evaluate --datasets metrica` writes byte-identical
  `scores.csv` and `comparisons.csv` before (master, d9ec9a9) and after.

### D31. Retrieval distances use tracking only, never outcome labels

- **Date:** 2026-11-30
- **Agreed by:** Matthew
- **Decision:** a retrieval distance compared in the evaluation may use only the tracking
  inside the query's window and which team has the ball. It may be fitted or scaled on
  unlabelled tracking (`end_state`'s feature scales, play2vec's model). It may not use
  outcome labels, or anything after the window. A method fitted on outcome labels is a
  classifier baseline (like `gradient_boosting`, D26), reported as one, and not ranked
  among the distances.
- **Why:**
  - **The evaluation tests the distance.** It asks whether situations the distance calls
    alike end alike. That is evidence about the distance only if the distance never saw
    outcomes. A distance partly defined by predicted outcomes would score well partly by
    construction.
  - **The research program requires it.** The distance "must work on anonymous Tier-1
    tracks (team labels only), because that is what is available live" (Project 4,
    problem statement). A distance that needs labelled outcomes cannot.
  - **The comparison stays fair.** Every distance competes on the same information, so a
    difference between them comes from how situations are represented.
- **The current methods:** `ball`, `multi_agent`, `interaction` and its ablations,
  `end_state` and `play2vec` all comply. The team in possession comes from the event-based
  possession segmentation, which is allowed: it is a team label, and it is known live.
- **Consequence:** the outcome-aware distance (PR #129), which adds a term fitted on the
  other matches' outcomes, is not a retrieval distance under this rule. If it is kept, it
  is reported as a supervised baseline, beside the classifiers.

### D32. The live search and the live browser search `end_state` too

- **Date:** 2026-11-30
- **Agreed by:** Matthew
- **Decision:** `end_state` is the fourth distance of `precedent_search`, so `svp
  search`, `svp figure` and the live browser search it by default beside `ball`,
  `multi_agent` and `interaction`. A query of `frames` frames is compared with each corpus
  situation's end state after its first `frames` frames: `StateIndex`
  (`nearest_neighbor_retrieval_algorithms/state_index.py`) stores every situation's state
  after every frame, and its `prefix(frames)` is a one-frame `FeatureIndex`.
- **Why:** the live search answers "what happened after situations like this one so far",
  and for the other distances "so far" is a prefix of the same length; the state after the
  same number of frames is the end-state equivalent, and at 5 s it is exactly the
  evaluation's `end_state`. A test checks it equals brute force over the cut situations.
- **Cost:** the states take 216 MB and 6.4 s to compute on the full corpus (indexing goes
  from about 12 s to 18 s); a search takes about 2 ms. How the paper reports `end_state`
  is still open (below).

### D33. Google Research Football games come from Radke and Tilbury's published set

- **Date:** 2026-11-30
- **Agreed by:** Matthew
- **Decision:** the synthetic play D15 allows is the 3,000 simulated games of Radke and
  Tilbury, "Simulating Tracking Data to Advance Sports Analytics Research" (AAMAS 2025 demo,
  arXiv 2503.19809; code at github.com/Dtradke/grf_tracking_data). We use their full set
  (1,000 CSV files of three games each, about 26 MB per file) and do not generate games
  ourselves. Like the augmented situations, it never enters the evaluation corpus (D15); D34
  adds watching and searching from it in the live browser.
- **Where:** downloaded to `outputs/grf_tracking_data/`, then moved by hand into
  `data/raw/grf_tracking_data/`.
- **Known facts about the files:** one row per entity per timestep (22 players and the ball,
  `PLAYER_ID` -1), 3,001 timesteps per game (0 to 3000), in GRF's own pitch units (x from -1 to 1),
  not metres. Players have `LOCATION_Z` -1. The paper states no frame rate, no licence, and
  not which policy controls the players. Their repository has no licence file either
  (GitHub reports none, checked 2026-11-30); its README asks to be cited as Radke and
  Tilbury, AAMAS 2025 (`RadkeTilbury2025SimTracking`), and hosts the games on Google Drive.

### D34. GRF games can be watched and searched from in the live browser, never as precedents

- **Date:** 2026-11-30
- **Agreed by:** Matthew ("I want to try and predict things in the live browser with the
  synthetic games").
- **Decision:** GRF games are a second kind of live input. The live browser plays them and
  searches the possession in progress against the real corpus, as for a recorded match.
  They are never indexed, so no precedent, base rate or forecast is drawn from them, and
  no quality result is computed on them. D15 otherwise stands.
- **How it is kept apart:** `svp prepare --synthetic` writes them to
  `outputs/synthetic/`, never to the corpus folder, and refuses corpus datasets (and
  `prepare` refuses `grf` without the flag). `SYNTHETIC_DATASETS` is a registry of its
  own, so `evaluate`, `benchmark`, `search` and `PrecedentSearch.load` never see GRF.
  The browser reads `outputs/synthetic/` for playback only.
- **How the GRF data is read** (`dataset_loaders/grf.py`): one step is 0.1 s
  (GRF's default of 10 physics steps per frame; the median player speed comes out at
  3.4 m/s), resampled to 25 Hz. GRF's pitch is not to scale, so x and y are stretched
  separately onto 105 x 68 m. GRF has no events, so they are derived from ball
  ownership, the score and the ball leaving the pitch. Only goals are recognised as
  shots. *Show outcome* labels a GRF possession by the corpus's own rules, applied to
  those derived events.
- **How many situations:** the corpus's own segmentation (`build_corpus`) gives 15.9
  situations per game on 300 evenly spaced games (4,785 situations; 8,260 possessions
  too short for a 5 s situation), so about 48,000 from all 3,000, eight times the real
  corpus (5,831). Reading and cutting a game takes about 0.02 s (M4 Max, one thread),
  about a minute for all 3,000.
- **Reporting:** a forecast shown for a GRF possession is a demonstration, not evidence.
  GRF's built-in AI plays both sides, so its play differs from real football.

### D35. The benchmark times live queries too, with GRF possessions as the queries

- **Date:** 2026-11-30
- **Agreed by:** Matthew ("I think on a worktree we need to do this", on timing short live
  queries at 10^4-10^6, with Google Research Football games supplying the queries).
- **Decision:** `svp benchmark --prefix-seconds 1 2 3 4 5` times each query cut to
  each of those lengths (5 s is the whole situation), as the live search searches a
  possession in progress (D19): a query of `frames` frames in the index's `prefix(frames)`,
  and for `end_state` in a `StateIndex` (D32). `--queries-from outputs/synthetic` draws the
  queries from GRF games instead of the corpus. This amends D34, under which the benchmark
  never saw GRF: a GRF possession is only ever a query, never indexed, and no quality
  result is computed on it (D15). Without the two options the benchmark times what it did
  before; its results gain only a `frames` column.
- **Why:** the research program asks for an index supporting "interactive-latency k-NN and
  prefix queries over 10^4–10^6 segments" (Project 4, problem statement (ii)), and its P4-b
  scale studies name GRF play. The benchmark timed complete 5 s queries only, and the live
  search had been timed only on the real corpus (8-20 ms at 5,831 situations,
  `docs/methods/precedent_search.md`).
- **Measured** (`docs/methods/precedent_search.md`, "Speed at scale"): at 10^6 situations
  `ball`, `multi_agent` and `end_state` answer every length from 1 to 5 s within the
  program's 1 s; `interaction`'s 5 s queries take 1.07 s at the median and 2.0 s at the
  95th percentile. Every exhaustive check was exact. `end_state`'s `StateIndex` takes 37 GB
  at 10^6.
- **Not in it:** prefix signatures (P4-b's "coarse zone-sequence signatures so a growing
  prefix maps to a stable, refinable candidate set"). They come next, timed with this.

### D36. All 64 PFF World Cup matches are in the corpus

- **Date:** 2026-12-01
- **Agreed by:** Matthew ("all those pff games should have been in the corpus to begin with
  and will be included going forward").
- **Decision:** the corpus has all 64 matches of PFF FC's World Cup 2022 release, not the 31
  that the Hugging Face copy allowed. With Metrica's 2, IDSSE's 7 and SoccerTrack's 10
  matches, it is 83. This settles the "PFF coverage" question.
- **Why only 31 before:** the private Hugging Face copy (`MathyouMB/p4a-raw`) held part of
  the release: tracking for 33 matches and the current event file for 60, so 31 had all four
  files the loader needs. Its gaps were scattered across every folder of large files. The
  likeliest cause is an incomplete download of PFF's Google Drive folder, which Drive delivers
  as several zip files (`FIFA World Cup 2022-<time>-1-001.zip`, `-002`, `-003`), each holding
  part of every folder. PFF's release covers all 64 matches.
- **The full release** was downloaded again and checked: every zip checksum matched; each
  folder (tracking, the three versions of the event data, metadata, rosters) has all 64
  matches; the 340 files the old copy had are byte-identical to it; and every added tracking
  file decompresses completely. The 49 added files are tracking for 31 matches, the current
  event files of 3822, 10503, 10507 and 10508, and 14 older (May 1, 2025) event files. They
  are in `data/raw/pff-world-cup-2022` and the Hugging Face copy (5.7 GB).
- **Consequences:**
  - The evaluation corpus grows from 50 matches and 5,831 situations to 83 and 9,088, and
    PFF's share of the situations from 53% to 70%. 10503 and 10508 now load.
  - `svp prepare` must be re-run to add the 33 matches. Evaluation and benchmark
    records from before this decision are on 50 matches; they stay as records, and results
    are re-run on 83.
  - `end_state`'s scales and undefined-carrier values were fitted on the 50 matches. Over the
    83, 15 of its 37 rounded scales change, most by 3% or less (the largest:
    `nearest_attacker_distance` +17%, `closing_speed` -9%, `nearest_defender_distance` +9%),
    and 96% of each situation's 20 nearest neighbours stay the same. They were recomputed
    over the 83 with `fit_scales` (`docs/methods/end_state.md`, "Scales").
  - Which side of `end_state`'s development/test split the 33 matches join: D39.
  - Anyone with the earlier download must re-run the README's `hf download`, which fetches
    only the missing files.

### D37. A search can follow a possession as it grows, updating its answer each frame

- **Date:** 2026-12-01
- **Agreed by:** Matthew ("can we do this now", on the research program's "incremental
  maintenance of the result set as the live prefix grows" and its prefix signatures).
- **Decision:** `GrowingSearch` (`nearest_neighbor_retrieval_algorithms/growing_search.py`,
  `docs/methods/growing_search.md`) answers a query of m frames exactly as
  `FeatureIndex.prefix(m).search` does. When the next query continues the last one, it
  updates that answer instead of searching again. Every stored situation keeps the final
  terms of its lower bound, which grow by one term per frame. The situations scored so far
  keep the last row and column of their DTW tables (`dtw/growing.py`), which grow by
  `2 * window + 1` cells per frame. `svp benchmark --prefix-seconds ... --growing`
  measures it by following each query a frame at a time. It is opt-in: the live browser and
  `svp search` still search afresh at each frame, and `end_state`, whose state a new
  frame replaces rather than extends, is not grown.
- **Why:** the research program asks for "incremental maintenance of the result set as the
  live prefix grows" (Project 4, problem statement (iv)), and for the live demo's "DTW
  matrices [to] extend by columns" while "candidates prune monotonically" (P4-c). A fresh
  search per frame took 48-263 ms at 10^6 situations under `multi_agent` and 112-1,072 ms
  under `interaction` (D35), and a frame arrives every 40 ms.
- **Measured** (`docs/methods/growing_search.md`, "Measured"): on the same 50 GRF
  possessions and the same corpus as D35 (the 5,831 situations of the 50 matches before
  D36), followed from 1 s to 5 s at 10^6 situations, an update takes a
  median of 3.2 ms under `ball`, 8.8 ms under `multi_agent` and 38 ms under
  `interaction`, 7 to 27 times faster than a fresh search of the same length;
  every `ball` update and 97% of `multi_agent` updates take less than the 40 ms between
  frames. Starting a search costs 1.2-2.5 times a fresh one. Every
  exhaustive check was exact.
- **Checked (D14):** `svp evaluate --datasets metrica` writes byte-identical
  `scores.csv`, `comparisons.csv` and `calibration.png` before (master, dfc4b8e) and
  after. The change to code P4-a runs is a rename (`banded.frame_costs`, `banded.min3`).
- **Not in it:** prefix signatures (P4-b), in a change of their own; using `GrowingSearch`
  in the live browser and `svp search`.

### D38. Prefix signatures order the clustered index's tree, as a third benchmark index

- **Date:** 2026-12-01
- **Agreed by:** Matthew ("can we do this now", on the research program's prefix-signature
  indexing and its incremental maintenance of the result set, D37).
- **Decision:** `PrefixSignatureIndex` (`nearest_neighbor_retrieval_algorithms/
  prefix_signature_index.py`, `docs/methods/prefix_signatures.md`) is a
  `ClusteredFeatureIndex` whose situations are put in order by their prefix signatures:
  their features averaged over 0.4 s blocks, each block scaled by the share of query
  lengths that include it, so the tree splits first on how situations start. It is the
  benchmark's third index, `svp benchmark --index signatures`. The flat index stays
  the default everywhere (D30), and the answers are identical whichever index is used.
- **Why:** P4-b asks for "cluster-based and prefix-signature indexing (coarse zone-sequence
  signatures so a growing prefix maps to a stable, refinable candidate set)". The live
  search's queries are prefixes (D19, D35), and the clustered index, ordered by frames of
  the whole 5 s, was hardly faster than the flat one for prefixes of 1-4 s in a prototype
  at 10^5. Of five orders tried there, the weighted 0.4 s blocks were the fastest at every
  length. A literal pitch-zone sequence of the ball, sorted lexicographically, was the
  slowest: the distance also compares the team shape.
- **Measured** (`docs/methods/prefix_signatures.md`, "Measured"): on D35's 50 GRF
  possessions and corpus at 10^6 situations, 1-5 s prefixes take 14-56 ms under
  `multi_agent`, 3.4-4.7 times less than the flat index. Every exhaustive check was exact. The
  other runs saw a corpus being rebuilt with D36's matches (the clustered index under
  `multi_agent` grew from 6,221 real situations, the signature index under `interaction`
  from 7,133), so they only indicate: the signature tree about 9-17% faster than the
  clustered one for 1-4 s, and 1.6-2.3 times faster than flat under `interaction`. At 10^4
  the flat index is faster. A tree takes 2.1 times the flat index's memory. All three
  indexes are to be measured again on the 83-match corpus, with `ball` and the clustered
  index under `interaction`, whose runs fell while another job loaded the machine.

### D39. The 33 added PFF matches are split between `end_state`'s development and test matches

- **Date:** 2026-12-01
- **Agreed by:** Matthew ("now that there are more matches we can like redo the split to be
  whatever % we had before on the new corpus"). Of three options (redraw all 83, keep the
  split and split only the 33, or add all 33 to the test matches), Matthew chose the second.
- **Decision:** `end_state`'s 26 development and 24 test matches (D6,
  `docs/methods/end_state_development.md`, section 1) stay as they are. The 33 PFF matches
  D36 added are split at random, 16 to development and 17 to test, so PFF has 32 of each and
  every dataset is about half and half again: 42 development and 41 test matches. This
  settles the open question on the 33 matches.
- **How:** the original split's rule, on the 33 alone: numpy `default_rng(2026)` shuffles
  their ids, sorted, and the first 16 are development. The lists are in
  `end_state_development.md`, section 1.
- **Why not redraw all 83:** `end_state` was designed on the 26 development matches. A new
  draw would move some of them into the test matches, whose scores would then be optimistic
  unless the design were redone on the new development matches.
- **Consequences:** `end_state`'s design does not change. Its test-match figures are
  re-scored on the 41 test matches, leave one match out within them
  (`docs/methods/end_state.md`, "How it was developed"); the 24-match figures stay as the
  record of the one look at the test matches during the design. Further design work uses the
  42 development matches only.

### D40. The evaluation's situation length is an option, 5 s by default

- **Date:** 2026-12-06
- **Agreed by:** Matthew ("make the possession size a configurable variable the cli can pass
  ... that way we can easily run the evaluation on different possession lengths")
- **Decision:** `svp evaluate --situation-seconds` sets how much of each possession's
  start is a situation. The default stays 5 s, so D6's protocol and the reported results do not
  change. The length is saved with the other settings in `evaluation.json` and `run.json`.
- **Why:** 5 s was never compared with another length, and `end_state` reads only the window's
  last 0.4 s, so its lead over the DTW distances may depend on the length.
- **How:** the prepared corpus holds whole matches, so no length needs `svp prepare`
  again. Every method follows the length; gradient boosting keeps one summary block per second.
  The shortest length allowed is 1 s.
- **Reading results across lengths:** each length has its own situations (shorter possessions
  are left out, `docs/methods/possessions.md`) and its own labels (the outcomes are what follows
  the window), so raw scores do not compare. Compare gains over the same run's base rate. Even
  those are over different possessions at each length.
- **Not changed:** `end_state`'s scales stay the ones fitted at 5 s, and `benchmark`, `search`,
  `figure` and the live browser stay at 5 s.

### D41. How much of a situation's end each distance compares is an option

- **Date:** 2026-12-06
- **Agreed by:** Matthew ("we should have another configurable param we can pass in the cli which
  is like configuring that 0.2 value", then "wouldn't it make sense to be able to pass the seconds
  to each distance function")
- **Decision:** `svp evaluate --last-seconds ball=0.2 end_state=1` sets, for each method it
  names, how much of each situation's end is compared, to the nearest frame. The defaults do not
  change: `ball`, `multi_agent`, `interaction` and its ablations compare the whole situation, and
  `end_state` averages the last 0.2 s. So the reported results do not change either. The lengths
  are saved with the other settings in `evaluation.json` and `run.json`.
- **How:** the DTW distances compute their features from the whole situation, then run the same
  DTW on the last frames only. `end_state` averages them. `play2vec` and the gradient-boosting
  baseline always read the whole situation.
- **Why:** `end_state` differs from the other distances both in how much of the end it reads and
  in its features. Giving every distance the same length separates the two.
- **Not the situation length (D40):** `--situation-seconds` sets where a possession is cut, so it
  changes the situations and their outcomes. `--last-seconds` changes neither, so its results
  compare directly with each other.
- **Choosing a value:** on the development matches only (D39). `evaluate` runs on every match of
  its datasets, test matches included, so its scores must not be used to pick one.
- **Not changed:** the velocities' 0.2 s lag, `end_state`'s scales (fitted at 0.2 s), and
  `benchmark`, `search`, `figure` and the live browser, which keep the defaults.

### D42. Writing and reading the prepared corpus is its own package, `prepared_corpus`

- **Date:** 2026-12-08
- **Agreed by:** Matthew ("I think we should have a dedicated module for read/writing the
  unified corpus", and on its name, "I think "prepared_corpus" would honestly be a better name")
- **Decision:** `dataset_loaders/prepared.py` is split in two. Writing, listing and reading
  prepared matches is now the top-level package `prepared_corpus` (`matches.py`), and no other
  code touches the files. It imports only `soccer_situation_domain`, and is a layer of its own
  between that package and `dataset_loaders`. Loading the raw matches and saving them
  (`prepare_corpus`) stays with the loaders, in `dataset_loaders/prepare.py`.
- **Why:** `dataset_loaders` held two layers (`docs/module-rebalance-proposal.md`, F9): the
  parsers, which only `svp prepare` runs, and the corpus everything else reads. So
  reading a prepared match also imported kloppy and every parser. `evaluation` no longer
  imports `dataset_loaders` at all. `svp prepare` runs it, and the rest of `cli`,
  `precedent_search` and the live browser take only the dataset names from its registry.
- **Import contract:** `prepared_corpus` is in `[tool.importlinter]` as a root package, in the
  domain contract's forbidden modules, and as the layer between `dataset_loaders` and
  `soccer_situation_domain`. import-linter therefore rejects a parser import inside it.
- **Names:** the package is named after `svp prepare`, like `list_prepared` and
  `PreparedMatch`. The *prepared corpus* is the whole matches on disk (D12), which the research
  program and the proposal call the *unified corpus*. The *evaluation corpus* is the
  situations cut from them (`situation_corpus`).
- **Not changed:** the files, their schema version and the function names. A corpus that is
  already prepared does not need `svp prepare` again.
- **Also moved:** `freeze`, which makes a match's arrays read-only, went from the loaders'
  match cache to `soccer_situation_domain/match.py`, since both packages use it.
- **Checked:** one match of every dataset (and one synthetic game), loaded from the raw files
  and written again, is byte-identical to the existing copy, and so is all of Metrica through
  `svp prepare`. `svp search`, `figure`, `evaluate` (Metrica) and `benchmark` give
  the same results as master (1150eae).
- **Changed by D44:** `prepare_corpus` left the loaders for `corpus_preparation`, and
  `prepared_corpus` is a driven adapter: the core no longer imports it. Only `svp prepare`
  takes the dataset names from the registry. The others take them from `situation_corpus`.

### D43. Packages import each other from the package root

- **Date:** 2026-12-08
- **Agreed by:** Matthew ("instead of "from evaluation.corpus import X" I'd want "from evaluation
  import X"")
- **Decision:** each package's `__init__.py` exports the names other packages use, in `__all__`,
  and other packages, the tools and the tests import them from there. This includes names in
  subpackages (`from distance_similarity_functions import CostTerm`, not `.dtw.banded`).
- **What is exported:** only what another package, a tool or another package's tests use.
  `cli` exports nothing, since nothing imports it.
- **Still imported from a file:** siblings inside a package (`from .base import X`), and a
  subpackage's imports from its own package (`evaluation/benchmark/speed.py`), because the root
  would be a cycle. Also, in tests only, the names a package does not export, and Metrica's
  `load_match`, since every parser has a function of that name.
- **Enforced by:** import-linter, for `src/` and `tools/`: one `protected` contract per package in
  `pyproject.toml`, so a new package needs one too. The tests are not a package, so
  `tests/test_package_roots.py` checks that they import exported names from the root.
- **Cost:** importing one name loads the whole package. `evaluation` brings in scikit-learn and
  matplotlib, so importing the live browser takes about 0.8 s instead of 0.2 s. The `svp`
  command already loaded everything and takes as long as before.
- **Renamed:** `evaluation/targets.py` is now `evaluation/outcome_targets.py`. An exported name
  must not also be the name of a file in the package: import-linter read `from evaluation import
  targets`, the function, as an import of the file.

### D44. The code is a hexagon: a core, its ports, and the adapters around it

- **Date:** 2026-12-08
- **Agreed by:** Matthew ("I want to align the codebase to be a hexagonal architecture", "test
  directory structure should follow the src", "have the folder structure more explicitly make it
  obvious its hex", and on the plan, "yeah go do all of this").
- **Decision:** `src/core` is the football and the methods (`domain`), what the core asks of the
  outside (`ports`) and what you can do with it (`application`). `src/adapters` is what calls the
  core (`driving`: the command line and the three web pages) and what it is connected to
  (`driven`: raw data, the prepared corpus, result files, figures). Imports point inward. `tests/`
  has the same folders. `src/README.md` shows it, and the rules are in `AGENTS.md`.
- **Why:** the rule before, "imports only go downward", had the packages that read files at the
  bottom, so everything could import them. 28 imports broke the new rules, 26 of them in
  `evaluation` and `precedent_search`. On a copy of master, `segmentation` importing the raw-data
  parsers, a distance importing matplotlib, `evaluation` importing kloppy (against D2) and an index
  importing `subprocess` all passed the checks. They no longer do.
- **New packages:**
  - `match_ports`: the two ports. `MatchSource` is a raw dataset (`dataset_loaders` implements it),
    and `MatchStore` the prepared matches (`prepared_corpus`).
  - `corpus_preparation`: `prepare_corpus`, the same loop as before over those two ports.
  - `situation_corpus`: matches to labelled situations, the targets and the forecasts, out of
    `evaluation`. The experiments and the live search both start from it. This settles the open
    question on such a layer. It also names the corpus datasets (D9), so that the live search and
    the live browser do not import every parser for four names. `LiveMatch` still cuts the
    possession in progress itself, with the same `segmentation` and `pitch_orientation` functions.
  - `run_records`: what a run leaves on disk (D16, D17), out of `evaluation`. The two results pages
    read files by the names it writes them under.
- **What it changes:** D13 (the web pages leave `tools/`), D25 (`precedent_search` is beside
  `evaluation`), D42 (`prepare_corpus` leaves the loaders) and D23 (`evaluation/forecasting/` and
  `dataset_loaders/sources/` are gone, each down to one thing).
- **A port only where the core calls out.** Results and figures have none: the core returns them,
  and the command line saves and draws them. A live tracking feed (D19) would build `LiveQuery`s,
  which `PrecedentSearch.search` already takes.
- **Coupled on purpose:** the indexes use the distances' compiled kernels directly, because that is
  what makes them exact. numpy, numba, scikit-learn and the process pool stay in the core: they are
  how it computes, not where its data comes from.
- **The import rules:** `[tool.importlinter]` has one line per layer, and forbids the core to import
  files, processes, plots or kloppy. Matthew allowed the agent to change it, `[tool.ruff]` and
  `[tool.mypy]` for this.
- **Worth knowing:**
  - The folders are not packages, so import names did not change (D18). A package must be in one
    of the five folders. Directly in `core/` it would make `core/` an import root, and hatch would
    install `segmentation` as `domain.segmentation`. That is why `ports/` holds `match_ports`.
  - Twelve test files find the raw data by counting folders up to the repository, and skip without
    it. A wrong count after a move would skip them everywhere, without an error.
    `tests/test_repository_paths.py` checks the counts.
  - Start-up (D43): importing the live browser takes 0.13 s instead of 0.74 s, because it no longer
    loads kloppy, scikit-learn and matplotlib. The two results pages take 0.72 s instead of 0.02 s,
    because `run_records` needs `evaluation`'s result types. `svp` is as before.
- **Checked (D14)** on the real data, at 188fbc0 against master (b97df1a):
  - `prepare` on all the raw data writes the files that are in `outputs/corpus` (83 matches) and
    `outputs/synthetic` (3,000), byte for byte.
  - `evaluate` on all 83 matches with `ball`, `multi_agent`, `interaction` and `end_state` gives the
    scores and comparisons of the recorded run `corpus-83` to the last digit, with and without
    SoccerTrack. Play2Vec, the ablations and the classifiers were compared on Metrica only:
    `scores.csv`, `comparisons.csv` and `calibration.png` are byte-identical.
  - `benchmark` gives the same results with every distance and index, for prefixes, growing queries
    and synthetic queries. It takes as long: with `interaction` on 20,000 situations, the median
    query took 212 to 256 ms on master and 210 to 249 ms here (three runs of 40 queries each).
  - `search` gives the same precedents and forecasts, and `figure` the same image.
  - The three web pages gave the same answers as master's to 771 requests. 210 of them were live
    searches in 14 matches, three of them synthetic.
  - All 1137 tests pass, the 30 that need the raw data among them.
  - Not checked: Linux, because CI does not start (billing).

### D45. Code is written in paragraphs, and a test checks it

- **Date:** 2026-12-08
- **Agreed by:** Matthew
- **Decision:** functions in `src/` are split by blank lines into paragraphs of one thought each, so
  that a reader can take them in step by step. The convention is in `AGENTS.md`, under "Readable
  code". Before this, 113 of the 166 functions with a body of 15 lines or more had no blank line.
- **Enforced by** `tests/test_code_paragraphs.py`, which `scripts/check.sh` runs with the tests
  (`--fast` skips it). It has two rules:
  - A blank line follows an indented block (`if`, `for`, `with`, ...). Exempt are guards in a row
    and bodies of at most 5 lines.
  - A paragraph of three or more statements has at most 8 lines. The body of a block does not
    count, because it has paragraphs of its own.
- **Why our own test:** ruff has no rule for blank lines inside functions. flake8-clean-block has
  the first rule, without the exemptions, and would add a second linter.
- **Not covered:** the tests, which have their own layout of three sections (`AGENTS.md`).

### D48. `evaluate` can run on the development or test matches, and without DTW

- **Date:** 2026-12-13
- **Agreed by:** Matthew ("could we have made these additions part of `evaluate` such that they
  are just cli params", and "this cli should not worry about formatting ... it should just be
  able to output the number").
- **Decision:** two options of `svp evaluate`, both off by default, so its results do not
  change:
  - `--matches development` or `--matches test` keeps only D39's development or test matches
    (`evaluation.DEVELOPMENT_MATCHES`, `TEST_MATCHES`); `all` is the default. Leave one match
    out then runs within those matches, base rate included.
  - `--band-seconds METHOD=SECONDS` sets a DTW distance's Sakoe-Chiba band, to the nearest frame,
    as `--last-seconds` (D41) sets how much of the end it compares. `0` compares frame t with
    frame t only: the same kernel, without DTW. The default stays 0.4 s; `end_state` and
    `play2vec` have no band.
- **Why:** the state-versus-path grid (D47, PR #246) becomes four ordinary evaluations, each with its own
  record, log-loss, k sensitivity and bootstrap intervals, and later experiments become options:

  ```bash
  svp evaluate --matches development --methods ball multi_agent interaction end_state
  svp evaluate --matches development --methods ball multi_agent interaction \
      --band-seconds ball=0 multi_agent=0 interaction=0                                 # + --last-seconds X=1 or X=0.04
  ```
- **Checked:** the four runs on the development matches (records
  `outputs/evaluations/2026-12-13_*_grid-*`) give every base-rate and k = 20 Brier score of the
  `state-versus-path` grid (`2026-12-11_23-08-19_state-versus-path`, PR #246) exactly: 87 scores,
  largest difference 0. They took 4.3, 3.7, 1.9 and 1.8 min (14 workers, cascade, without the
  classifiers), each with its D8 rerun without SoccerTrack.
- **Using `--matches test`:** only for the one look at the test matches, after every choice was
  made on the development matches (D6, D39).

### D49. The paper's experiments are all re-run from scratch on the full 83-match corpus

- **Date:** 2026-12-13
- **Agreed by:** Matthew ("starting now we need to do all experiments from scratch for the final
  paper and so that we are using the entire 80+ match unified corpus").
- **Decision:** every experiment whose numbers go into the final paper is run again, from now
  on, on the full prepared corpus: all 83 matches (D36: Metrica 2, IDSSE 7, PFF 64,
  SoccerTrack 10). Results from earlier runs are not reused in the paper, even where the
  method has not changed.
- **From scratch** means: re-run `svp prepare` from the current `master` first, then run
  each experiment with the CLI (`svp evaluate`, `benchmark`, `figure`, …) so that each
  result has its own record under `outputs/`. A figure or table in the paper cites the record
  it comes from.
- **Why:** results were collected over several weeks, on corpora of 50 and 83 matches and on
  subsets (the two Metrica matches, the 42 development matches), with code that has changed
  since. The paper needs one consistent set, all on the same corpus and the same code.
- **Consequences:**
  - Earlier records (on 50 matches, before D36, or on subsets) stay in `outputs/` and the
    method docs as the record of how the methods were developed; they are not the paper's
    results.
  - Google Research Football stays out of the corpus as precedents (D34); it is only the
    benchmark's live queries (D35).
  - How this fits `end_state`'s development/test split (D39, D48) is an open question below.
  - For the checkpoint paper, SoccerTrack is left out: 73 matches, not 83 (D57).

### D50. Distances are composed of features, one file each, in a folder per group

- **Date:** 2026-12-14
- **Agreed by:** Matthew ("I want us to have a folder of "features" where each feature is one
  file. distance functions should be composed of features", with the folder structure
  `{feature_group}/{feature}.py`, the fourteen groups below and a base class for a feature).
- **Decision:** `distance_similarity_functions/features/{group}/{feature}.py`, one column per file:
  14 groups (ball position, team centroids, team compactness, team extent, defensive line,
  defensive pressure, offensive support, closing speed, carrier status, ball motion, pitch
  context, attacking line, team motion, around-ball context) and 37 features. A `Feature` carries
  its physical scale, and a distance may set its own instead (`end_state` keeps its corpus
  spreads). `multi_agent`, `interaction` and `end_state` list the groups they compare
  (`docs/methods/features.md`).
- **A refactor:** every feature, distance and lower bound is byte-for-byte what it was
  (`features.md`, last section), so no recorded result changes. The weight classes and their
  field names (`FeatureWeights`, `InteractionWeights`) stay as they are.

### D51. The features `end_state` tried and left out are feature classes too

- **Date:** 2026-12-14
- **Agreed by:** Matthew ("do we know the features that were tested for end_state but didn't make
  it in? id like those represented as feature classes so its easy to recreate the ablation").
- **Decision:** the 39 features of `end_state_development.md`, section 5, that `end_state` does not
  use are in `features/`, in 15 more groups, just to keep their code. No distance uses them, and no
  code lists which row of the log each belongs to, so no result changes.
- **Rebuilt, not copied:** the experiments' code was not kept. Where the log's one-line
  descriptions leave a choice open (the passer of a passing lane, the Voronoi grid), the choice is
  recorded in `docs/methods/features.md`, so a rerun tests the same ideas but will not reproduce
  the log's numbers exactly.

### D52. A distance is a spec on one platform

- **Date:** 2026-12-14
- **Agreed by:** Matthew ("I basically want to get to the point the code is that each function ie
  ball_dtw, multi_agent, interaction, etc is basically a config that lives above some underlying
  platform like code that is common / abstracted away", so that an ablation is "a bunch of
  different configs" run and compared, with "our numbers the same before and after").
- **Decision:** `composed.py` holds the platform (`DistanceSpec`, `distance_from_spec`,
  `ComposedDistance`). `ball`, `multi_agent`, `interaction` and `end_state` are specs on it
  (`docs/methods/distance_specs.md`); their classes keep their arguments and methods and only
  build the spec. Every recorded result stays byte-for-byte what it was (checked on frozen
  situations and with full `svp evaluate` runs before and after).

### D53. Distances can be config files, and `evaluate` compares them

- **Date:** 2026-12-14
- **Agreed by:** Matthew (D52's request: "it is very easy to do an ablation cus you just run a
  bunch of different configs and compare them").
- **Decision:** a distance spec can be written as a JSON config (`spec_mapping.py`,
  `docs/methods/distance_specs.md`). `svp evaluate --distance-specs FILE ...` compares each
  under its own name, and records the configs in `evaluation.json`; `svp spec NAME` prints
  a named method's config to start from. `evaluation.METHODS` is built from the named specs
  (`NAMED_SPECS`), so a built-in method and the same config give identical results.
- **One shape for every config:** `name`, `time`, `frame_cost` and `groups`, all required, every
  value written out, each group listing every one of its features with its scale (Matthew: "when I
  see one function has something the others don't its confusing"). `time` holds the DTW band and
  `last_frames`, so each cell of the state-versus-path grid is one file. The carrier flag is the
  `carrier_status` group; whether players are needed follows from the groups; an end state gives a
  `fill` for each carrier feature.
- **Constant in configs:** mirror invariance (on), the carrier distance (2 m) and the velocity lag
  (5 frames) are the same for every distance, so a config cannot set them (Matthew: "lets just
  make those constants then", in configs only). The distance classes keep them as arguments.
- **Not changed:** the live search (`SEARCH_METHODS`) and the benchmark still name their
  distances in code. Building them from the same specs is the open question "one method
  registry" below.

### D54. The named distances are configs, with no module or class each

- **Date:** 2026-12-14
- **Agreed by:** Matthew ("now that functions are configs... I guess im confused why we still need
  a python file for each function", then "thats what we want").
- **Decision:** `ball`, `multi_agent`, `interaction` and `end_state` are configs in `named_specs.py`
  (`NAMED_CONFIGS`, read by `spec_from_mapping` into `NAMED_SPECS`), in the form of D53's config
  files. `ball_dtw.py`, `multi_agent.py`, `interaction.py` and `end_state.py` are gone, with their
  classes (`BallDTWDistance`, …) and their weight and scale types (`FeatureWeights`,
  `InteractionWeights`, `InteractionScales`). Code builds a distance with `named_distance(name,
  teams)` or `distance_from_spec`, and changes a setting with `spec_with`. `end_state`'s fitted
  scales and fill values are its config's; `fit_state_scales` refits them.
- **One method registry:** `evaluate` (`evaluation.METHODS`), the live search (`SEARCH_METHODS`) and
  the benchmark (`benchmark_distance`) all build their distances from `NAMED_SPECS`. This settles
  the open question "Module rebalance, one method registry" (proposal F3).
- **The carrier flag:** along a DTW path, a config's `carrier_status` group is compared as the
  carrier flag, so the named `interaction` is the flagged distance it was, and its feature index
  keeps the status as a flag rather than a feature column.
- **Nothing changes:** every evaluation, live search and benchmark gives the same result as before
  (`docs/methods/distance_specs.md`); a spec still rejects what the removed types rejected (a
  negative or all-zero weight, a scale that is not positive).

### D55. The named configs are typed objects whose numbers are named constants

- **Date:** 2026-12-15
- **Agreed by:** Matthew ("a folder where these functions are represented with like object types
  that map to the json where all the numbers are not hard coded and reference constants", in a
  subfolder of `distance_similarity_functions`, without changing what the code does).
- **Decision:** `distance_similarity_functions/named_configs/` holds one config per named distance
  (`ball.py`, `multi_agent.py`, `interaction.py`, `end_state.py`), typed by `config_types.py`
  (`DistanceConfig`, `DtwTime`, `EndStateTime`, `GroupConfig`, `FeatureSettings`, TypedDicts, so
  each config is the JSON itself). Every number is a named constant: the features' physical
  scales, `DEFAULT_WINDOW_FRAMES`, `STATE_FRAMES`, `settings.py` (`EQUAL_WEIGHT`, `NO_WEIGHT`,
  `METRE`) and `end_state_fit.py` (`end_state`'s fitted spreads and fills). These are config
  modules, not the classes D54 removed: `named_specs.py` still reads them with
  `spec_from_mapping`.
- **Nothing changes:** `NAMED_CONFIGS` serialises to the same JSON as before, byte for byte.

## Open questions

Not decided yet. Do not act on these without asking the user.

- **D49 and the development/test split.** D49 runs the paper's experiments on all 83 matches;
  D39 and D48 keep the 41 test matches for one final look. Does the paper report leave one match
  out over all 83 for every method (with `end_state`'s test-match figure beside it), or are
  experiments that choose something (the state-versus-path grid, D47; situation length, D40)
  still run on the 42 development matches, with only the final comparison over all 83?
- **Why 5 s? The paper's evaluation has to justify the situation length.** No reason for 5 s
  was recorded and no other length has been evaluated on the full corpus, so for now it reads
  as arbitrary.
  - *What we can say already:* a forecast needs a cutoff, so that the query does not contain its
    own outcome. At 5 s the possessions long enough cover 91% of all possession time, with a
    median of 9.3 s still to come (`docs/methods/possessions.md`, "Situation length").
  - *What the paper must admit:* 65% of possessions, and half of those that end in a shot, are
    shorter than 5 s, so the results are about possessions that last at least 5 s.
  - *What is missing:* the evaluation at other lengths, for example 3, 5 and 8 s (D40), ideally on
    the same possessions. Does the ranking of the methods hold, above all `end_state` over the
    DTW distances? If it does, 5 s is one reasonable choice among several. If it does not, the
    paper has to say so.
  - *Not evidence:* the runs at 1, 3, 5 and 8 s on the two Metrica matches (2026-12-06) only
    checked that the option works. Two matches are too few to compare lengths or methods.
- **SoccerTrack grid positions.** Smooth SoccerTrack positions in its loader (for example a
  short moving average) so that speeds and distances stop jumping, or use them as-is and let the
  with/without-SoccerTrack comparison (D8) show the effect.
- **The end-state distance (`end_state`).** It was designed on 26 development matches and
  checked once on the other 24; since D39 there are 41 test matches
  (`docs/methods/end_state.md`). How should the paper report it: as the main method, with
  the test-match figures as the clean estimate beside `svp evaluate`'s
  leave-one-match-out over all 83, or as an exploratory result? Its scales are standard
  deviations over all 83 matches (no labels, D36). Should they come from the development
  matches only? (Whether the live search gets it: D32.)
- **Google Research Football in the benchmark's corpus.** D35 makes GRF possessions the
  benchmark's queries; its corpus is still grown with augmented variants of the real
  situations only. GRF's about 48,000 situations (D34) and the 5,831 real ones would fill a
  10^4 corpus, about half of 10^5 and 5% of 10^6, so augmented variants would still be
  about 95% of the largest size, with D15's caveat. Index GRF situations in the
  benchmark's corpus too (an option, P4-a untouched, D14), and if so augment them as well
  as the real ones, or leave the corpus as it is?

### D56. The SoccerTrack folder is `data/raw/soccertrack/`, and there is one SoccerTrack

- **Date:** 2026-12-15
- **Agreed by:** Matthew
- **Decision:** the dataset in the corpus is called SoccerTrack, and its folder is
  `data/raw/soccertrack/`. The old `-v2` suffix was only a folder name. The 40 MB sample that
  used to sit in `data/raw/soccertrack/` is deleted, and the full dataset takes its place.
- **Consequences:** the code, tests and docs call it SoccerTrack, with no version. The
  dataset's id in the prepared corpus was already `soccertrack`, so prepared matches and run
  records are unchanged.

### D57. SoccerTrack is left out of the match sets for the checkpoint paper

- **Date:** 2026-12-15
- **Agreed by:** Matthew ("we're not gonna include soccertrack at all in the checkpoint paper
  due dec 18. This means I dont want it in the match sets, but we can mention it in the repo").
- **Decision:** the checkpoint paper's experiments run on Metrica, IDSSE and PFF: 73 matches.
  SoccerTrack's 10 matches leave `DEVELOPMENT_MATCHES` and `TEST_MATCHES`, and
  `svp evaluate` reads `EVALUATED_DATASETS` (Metrica, IDSSE, PFF) unless `--datasets`
  names SoccerTrack. SoccerTrack stays in the repository: its loader, `svp prepare`, the
  prepared corpus, the live search and the benchmark keep it, and the README mentions it.
- **The split stays balanced, without a redraw.** D39's draw put 5 SoccerTrack matches on each
  side, so removing them leaves 37 development matches (Metrica 1, IDSSE 4, PFF 32) and 36 test
  matches (Metrica 1, IDSSE 3, PFF 32): every dataset half and half, as before. A test checks
  it. No match changes side, so `end_state`'s design on the development matches stays clean
  (D39's reason not to redraw).
- **`end_state` came before this decision.** It was designed on the 26 development matches of
  D6 and checked on the 24 and then 41 test matches of D39, and those sets included SoccerTrack.
  Its method docs (`end_state.md`, `end_state_development.md`) record those sets as they were
  and are not changed by D57. Its scales were also fitted with SoccerTrack (D36).
- **Consequences:**
  - `--matches all` is the 73 matches, `development` the 37 and `test` the 36.
  - Without SoccerTrack in the run there is no D8 rerun (`without_soccertrack/`); passing
    `--datasets metrica idsse pff soccertrack` brings both back.
  - D49's "all 83 matches" becomes 73 for the checkpoint paper. The open question on SoccerTrack's
    grid positions does not block it.
  - Records from before this decision include SoccerTrack; they stay as records.

### D58. Each paper experiment is a folder `experiments/e<number>/`

- **Date:** 2026-12-15
- **Agreed by:** Matthew ("experiments like this need to be committed to the repo and also need
  the commands run so that they can be reproduced by reviewers … the results and guide of each
  experiment to live in a folder like /experiments/e{number}").
- **Decision:** every key experiment of the paper is committed as `experiments/e<number>/`, with
  a `README.md` (the question, the compared methods, the exact commands, the results and what
  they show), the JSON distance configs it ran (`configs/`), the run's log and its result folder
  (`results/`, written by `svp evaluate --output-dir`, with `evaluation.json` naming the
  commit and settings).
- **E1, the representation comparison (RQ1):** base rate, play2vec, ball-only (`ball_x`,
  `ball_y`) and ball and team shape (the ball plus `team_centroids`, `team_compactness` and
  `team_extent`), all DTW distances on 5 s situations over the 73 matches of D57, scored by
  Brier score and log-loss. It runs on a corpus prepared fresh with only Metrica, IDSSE and PFF.

### D59. E4, the tactical feature ablation, is pre-registered and runs on the split

- **Date:** 2026-12-15
- **Agreed by:** Matthew (the E4 specification: "conducted from scratch … every eligible
  feature group must receive an equal opportunity to be selected … freeze the resulting
  configurations before executing E4d").
- **Decision:** E4 follows `experiments/e4/e4-no-a-correction/PROTOCOL.md`, committed before any E4
  score.
  - **Feature groups:** the 29 groups fall into 8 tactical categories and 3 temporal classes.
  - **Temporal configurations:** three are compared:
    - the current state (last frame, T1 + T2)
    - the history-augmented state (last frame, all groups)
    - the full trajectory (all frames, DTW with E1's 10-frame band)
  - **Distance:** weighted RMS, every group at weight 1, each feature at its physical scale.
  - **Development and test:** E4a, E4b and E4c run on the 37 development matches. E4d runs
    once, on the 36 test matches, from a committed `frozen.json`.
  - **Forward selection:** starts from `ball_position` alone. It adds the best group only if
    its gain in macro Brier skill is at least 0.001 and the match-level 95% interval of that
    gain is above zero.
- **Unsupported configurations are N/A.** A configuration whose distance is undefined is not
  scored, and no situation is dropped or filled. That is the case when some compared frame
  has no defined group, or when the carrier flag is the only thing compared.
- **Code:** `evaluation` gains `feature_taxonomy`, `ablation_configs`, `ablation_scoring` and
  `feature_selection`. The new command is `svp feature-ablation`.
  - `ComposedDistance` can read a precomputed `FeatureTable`. It gives identical rankings and
    lets about 300 configurations share one feature computation.
  - `scoring` gains a match-level paired bootstrap.

### D60. E4's current state is corrected to a strict single-frame state

- **Date:** 2026-12-16
- **Agreed by:** Matthew (the E4 correction specification: "Configuration A must exclusively
  permit T1 (instantaneous) feature groups … Do not rerun or modify the existing results for
  configurations B and C").
- **Why:** E4's configuration A was not a single-frame state.
  - It admitted the five current-motion (T2) groups, which need the frames of their velocity lag.
  - Its features were computed from the whole 5 s situation before the last frame was
    compared. The goalkeepers are the players with the most extreme *mean* x over the
    situation, so earlier frames change `team_centroids`, `team_compactness`, `team_extent` and
    `defensive_line` at the final frame. E4's protocol had judged this harmless for last-frame
    configurations; it is not.
- **Decision:** the corrected A (`instantaneous_state`) follows
  `experiments/e4/e4-a-correction/PROTOCOL.md`, committed before any corrected score.
  - **Eligible groups:** the 19 instantaneous groups only. The audit of every implementation
    keeps all 19 as instantaneous, provided each is computed from the final frame alone.
  - **Every feature is computed from the final frame alone.** A DTW spec can now say so:
    `Dtw.feature_frames` (`"feature_frames": 1` in a config) cuts the situation to its last
    frames before any feature is computed, so the keepers are found in that frame. A config
    without the key computes from the whole situation, as every earlier config did.
  - **Everything else is E4's:** the corpus, split, situations, distance, scoring, selection rule
    and bootstrap. E4a to E4c run again for A on the development matches, from `ball_position`
    alone; E4d runs once on the test matches from a committed `frozen.json`.
  - **B and C are E4's, unchanged:** their frozen selections and, where a config is identical,
    their cached test scores.
- **Kept as they are:** E4's results (`experiments/e4/e4-no-a-correction/`), `frozen.json`
  included. E4's `current_state` stays in the code so that E4 still reproduces.
- **Code:** `distance_similarity_functions` gains `Dtw.feature_frames`; `evaluation` gains
  `INSTANTANEOUS_STATE`, the correction's benchmark plan and the final-frame feature table;
  `svp feature-ablation` gains `--plan a_correction`.

### D61. E4 and its correction share one folder, `experiments/e4/`

- **Date:** 2026-12-17
- **Agreed by:** Matthew ("have the current e4 and e4a correct live in one e4 folder … a readme
  that explains at a high level what went wrong and what the results should be with the
  correction").
- **Decision:** `experiments/e4/` holds both runs: `e4-no-a-correction/` (E4 as first run, D59)
  and `e4-a-correction/` (the correction of A, D60). Its `README.md` explains what went wrong
  with A and gives E4's results with the correction, which are the ones to cite.
- **Kept as committed:** the protocols and result records of both runs, whose paths name the old
  folders (`experiments/e4/`, `experiments/e4-a-correction/`).
- **Code:** `svp feature-ablation` defaults `--results-dir` and `--e4-results-dir` to
  `experiments/e4/e4-no-a-correction/results`.

### D62. The project is State vs. Path

- **Date:** 2026-12-17
- **Agreed by:** Matthew ("rename the project to something not stratalign2.0 cus this is my
  course project and not the final publishable thing for my prof").
- **Decision:** the project is called **State vs. Path**, after its paper, *State vs. Path:
  Evaluating Outcome-Predictive Validity in Multi-Agent Tactical Precedent Retrieval*. The
  repository and the `pyproject.toml` project are renamed from `stratalign2` to
  `state-vs-path`. The command stays `svp` (D12). This replaces D11's name for the project.
- **Why:** this is a course project. StratAlign 2.0, the research program's name for Project 4,
  is kept for the lab's final, publishable work.
- **Kept as they are:** **StratAlign 1.0** still names the original, ball-only method (D11),
  and `sources/stratalign_paper.pdf` keeps its name. The Hugging Face dataset stays `p4a-raw`,
  and the logo and the local folder are not renamed.
- **Run records:** the experiments' `evaluation.json` and `run.json` files name the package
  `state-vs-path` in their versions.
- **To do by hand:** rename the GitHub repository to `state-vs-path` (GitHub redirects the old
  URL).

### D63. `svp evaluate`'s intervals resample whole matches

- **Date:** 2026-12-18
- **Agreed by:** Matthew ("fix the code and rerun e1 - e3", after the audit found the
  situation-level bootstrap).
- **Decision:** every planned comparison of `svp evaluate` (`comparisons.csv`) is a paired
  bootstrap that resamples whole matches with replacement (`scoring.paired_match_bootstrap`),
  as E4's comparisons already did (D59). This replaces D6's resampling of situations.
- **Why:** forecasts from one match share its teams, players and conditions, so they are not
  independent. Resampling single situations treats them as independent and makes the intervals
  too narrow. E1 to E3 and E4 were also reported on different footings.
- **Re-run:** E1, E2 and E3 are run again from scratch on the same corpus, configs and commands.
  Their scores are unchanged (the bootstrap touches only the intervals); their
  `comparisons.csv`, `summary.csv` and READMEs are replaced by the new run's.

### D64. E2's and E3's shortened windows compute team shape from the compared frames only

- **Date:** 2026-12-18
- **Agreed by:** Matthew ("we need to rerun e2 now (ie I would not merge the poisoned e2
  results)", after the audit found that E2's last-frame state was not a pure state).
- **Decision:** in E2 and E3, every `ball_team_shape.json` that compares fewer than the 5 s
  sets `"feature_frames"` equal to its `"last_frames"` (D60's `Dtw.feature_frames`). The
  features are then computed from the compared frames alone, so the goalkeepers are found in
  those frames too. The 5 s configs, which compare the whole situation, are unchanged, and so is
  `ball` (it reads only the ball).
- **Why:** without it, the goalkeepers were the deepest players *on average over the 5 s*, and
  `team_centroids`, `team_compactness` and `team_extent` leave them out. The frames before the
  window could then change a compared value, which is the flaw D60 corrected in E4's
  configuration A. E2's last-frame run was therefore not a pure state, and the README's "state"
  column came from it.
- **Re-run:** E2's and E3's 4 s to 1-frame windows are run again; their earlier results are
  replaced, not kept beside the new ones.
