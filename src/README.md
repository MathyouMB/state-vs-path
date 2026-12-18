# src

StratAlign 2.0 is a hexagon (ports and adapters, `docs/decisions.md`, D44). The **core** is the
football, the methods, the experiments and the live search. The **adapters** around it connect it
to everything else: files, kloppy, matplotlib, the command line, web pages.

```
src/
├── core/
│   ├── domain/            the football and the methods
│   ├── ports/             what the core asks of the outside
│   └── application/       what you can do with it: prepare, evaluate, search
└── adapters/
    ├── driving/           they call the core: the command line and the web pages
    └── driven/            files and figures: raw data, the prepared corpus, results, plots
```

Each package has its own `README.md` for the details. This page shows how they depend on each other
and what runs when you use the entry points:

1. [Preparing the corpus](#1-preparing-the-corpus-stratalign-prepare) (`stratalign prepare`)
2. [Loading the corpus](#2-loading-the-prepared-corpus-load_corpus), the step every
   other entry point starts with
3. [The CLI](#3-the-cli-stratalign-evaluate-search-figure-benchmark) (`stratalign evaluate`,
   `search`, `figure`, `benchmark`, `feature-ablation`)
4. [The live browser](#4-the-live-browser-live_browser) (`python -m live_browser`)

> **Keep this page current.** When a package or module is added, moved, renamed or
> removed, or an entry point starts calling something different, update the diagrams
> here in the same PR (see `AGENTS.md`).

## Packages and their dependencies

Imports point inward: a package may import only from the rows below its own. import-linter
enforces it (`pyproject.toml`, `[tool.importlinter]`).

| folder | package | what it is |
|---|---|---|
| `adapters/driving` | `cli` | the `stratalign` command: arguments and output only |
| | `live_browser` | a web page that replays a match and searches it as it plays (P4-c) |
| | `evaluation_browser`, `benchmark_browser` | web pages for reading results |
| `adapters/driven` | `dataset_loaders` | the raw data: one parser per dataset |
| | `prepared_corpus` | the prepared corpus on disk (D42) |
| | `run_records` | what a run leaves on disk: its folder, its record and its result files |
| | `visualization` | figures |
| `core/application` | `corpus_preparation` | raw matches in, matches in one format out |
| | `evaluation` | the experiments: accuracy protocol, classifier baseline, speed benchmark |
| | `precedent_search` | the live search (P4-c) |
| | `situation_corpus` | matches to labelled situations, the targets and the forecasts; `evaluation` and `precedent_search` both start from it |
| `core/ports` | `match_ports` | where the core gets whole matches from: `MatchSource` and `MatchStore` |
| `core/domain` | `nearest_neighbor_retrieval_algorithms` | exact k-NN retrieval |
| | `segmentation`, `pitch_orientation`, `distance_similarity_functions` | possessions and 5 s situations; attacking direction; the distances and their DTW engine |
| | `soccer_situation_domain` | the shared types; depends on nothing in the project |

- **The core touches no files, processes or plots.** It is handed a `MatchStore` and returns its
  results. import-linter rejects `pathlib`, `json`, `subprocess`, `matplotlib`, kloppy and the like
  anywhere in it.
- **Adapters on the same side never import each other.** A driving adapter connects the rest: it
  opens the driven adapters, passes them to the core, and passes on what comes back.
- **The folders are not packages.** `core/`, `domain/` and the others only group the packages, so
  it is `from evaluation import evaluate`, whatever folder `evaluation` is in.
- **Packages import each other from the root** (D43): a package's `__init__.py` exports the names
  other packages use, and its files are its own business. import-linter enforces this too. The
  sequence diagrams below still name the file that does the work.

`tests/` has the same folders as `src/`.

Almost every package imports `soccer_situation_domain`, so those arrows are left out:

```mermaid
flowchart TD
    subgraph driving["adapters/driving"]
        evalpage[evaluation_browser]
        benchpage[benchmark_browser]
        cli[cli]
        live[live_browser]
    end
    subgraph driven["adapters/driven"]
        viz[visualization]
        records[run_records]
        loaders[dataset_loaders]
        prepared[prepared_corpus]
    end
    subgraph core["core"]
        subgraph application["application"]
            evaluation[evaluation]
            search[precedent_search]
            preparation[corpus_preparation]
            corpus[situation_corpus]
        end
        subgraph ports["ports"]
            match_ports[match_ports]
        end
        subgraph domain["domain"]
            nn[nearest_neighbor_retrieval_algorithms]
            dist[distance_similarity_functions]
            orient[pitch_orientation]
            seg[segmentation]
            types[(soccer_situation_domain)]
        end
    end

    cli --> viz
    cli --> records
    cli --> loaders
    cli --> prepared
    cli --> evaluation
    cli --> search
    cli --> preparation
    cli --> corpus
    cli --> dist
    cli --> nn

    live --> prepared
    live --> search
    live --> corpus
    live --> seg

    evalpage --> records
    benchpage --> records

    viz --> evaluation
    viz --> corpus
    records --> evaluation
    loaders --> match_ports
    prepared --> match_ports

    evaluation --> corpus
    evaluation --> match_ports
    evaluation --> nn
    evaluation --> dist

    search --> corpus
    search --> match_ports
    search --> nn
    search --> dist
    search --> orient
    search --> seg

    preparation --> match_ports

    corpus --> match_ports
    corpus --> orient
    corpus --> seg
    corpus --> dist

    nn --> dist
    dist --> types
    orient --> types
    seg --> types
```

### Where does new code go?

- **Would you still need it if the terminal became a website and the files a database?** Then it
  is core. If not, it is an adapter.
- **The core needs something from the outside:** describe it as a protocol in `core/ports` and
  implement it in a driven adapter. The caller passes the adapter in.
- **The core has something to give:** return it. Results and figures have no port, because the core
  never calls out to save or draw them.

## 1. Preparing the corpus (`stratalign prepare`)

The raw provider files are parsed once and saved as the prepared corpus, one folder per
match: `outputs/corpus/<dataset>/<match_id>/` holds `match.json` and `tracking.npz`. Only
`prepared_corpus` writes and reads these files.
Matches already prepared are skipped, unless you pass `--overwrite`.
`stratalign prepare --synthetic` does the same for synthetic play (Google Research
Football, `SYNTHETIC_DATASETS`), into `outputs/synthetic/` instead, so it never enters the
corpus (D15, D34).

```mermaid
sequenceDiagram
    actor User
    participant CLI as cli/prepare.py
    participant Prepare as corpus_preparation/prepare.py
    participant Source as dataset_loaders/registry.py<br/>RawDataset, a MatchSource
    participant Parser as dataset_loaders/<br/>metrica, idsse, pff, soccertrack, grf
    participant Store as prepared_corpus/matches.py<br/>PreparedCorpus, a MatchStore
    participant Disk as outputs/corpus

    User->>CLI: stratalign prepare [--synthetic] --datasets ...
    CLI->>Source: raw_sources(raw_dir, datasets, synthetic)
    Note over CLI,Source: corpus datasets, or synthetic ones with --synthetic<br/>(saved in outputs/synthetic instead)
    CLI->>Prepare: prepare_corpus(sources, PreparedCorpus(out), overwrite)
    loop every dataset
        Prepare->>Source: list_matches()
        Source-->>Prepare: match ids
        loop every match
            Prepare->>Store: has(dataset, match_id)?
            alt not prepared yet, or --overwrite
                Prepare->>Source: load_match(match_id)
                Source->>Parser: load_match(...)
                Parser-->>Prepare: Match (tracking at 25 Hz, events)
                Prepare->>Store: save(match, dataset)
                Store->>Disk: match.json + tracking.npz
            end
            Prepare-->>CLI: PrepareStep (written or skipped)
            CLI-->>User: one progress line
        end
    end
```

## 2. Loading the prepared corpus (`load_corpus`)

`evaluate`, `benchmark`, `search`, `figure` and the live browser all start by turning the
prepared matches into an `EvaluationCorpus`. Each match is cut into oriented, labelled
situations: the first 5 s of each possession, or `situation_seconds` (`stratalign evaluate
--situation-seconds`, D40).

```mermaid
sequenceDiagram
    participant Caller as cli/evaluate.py, cli/benchmark.py,<br/>PrecedentSearch.load
    participant Corpus as situation_corpus/corpus.py
    participant Store as prepared_corpus/matches.py<br/>PreparedCorpus, a MatchStore
    participant Orient as pitch_orientation
    participant Poss as segmentation/possessions.py
    participant Sit as segmentation/situations.py
    participant Outcomes as segmentation/outcomes.py
    participant Inter as distance_similarity_functions/<br/>named_specs.py: interaction

    Caller->>Corpus: load_corpus(store, datasets, situation_seconds)
    Corpus->>Store: matches([dataset])
    loop every prepared match
        Corpus->>Store: StoredMatch.load()
        Store-->>Corpus: Match
        Corpus->>Orient: infer_attacking_directions(match.tracking)
        Corpus->>Poss: segment_possessions(match)
        Poss-->>Corpus: PossessionSegments
        Corpus->>Sit: extract_situations(segments, situation_seconds)
        Sit-->>Corpus: SituationWindows, plus why others were left out
        Corpus->>Orient: normalize_window(window, directions)
    end
    loop every window
        Corpus->>Outcomes: label_window(window)
        Corpus->>Inter: named_distance("interaction").frame_features(situation), to drop incomplete tracking
    end
    Corpus-->>Caller: EvaluationCorpus (situations, outcomes, teams, start_rows)
```

## 3. The CLI (`stratalign evaluate`, `spec`, `search`, `figure`, `benchmark`)

`cli/main.py` builds one parser and hands each subcommand its `run`.

### `stratalign evaluate`: the accuracy experiment (D6)

```mermaid
sequenceDiagram
    actor User
    participant CLI as cli/evaluate.py
    participant Corpus as situation_corpus/corpus.py
    participant Records as run_records
    participant Run as evaluation/run.py
    participant Methods as evaluation/methods.py
    participant Protocol as evaluation/protocol.py
    participant Retriever as nearest_neighbor_retrieval_algorithms<br/>brute_force or cascade
    participant Specs as distance_similarity_functions/<br/>spec_mapping.py
    participant Distance as distance_similarity_functions<br/>composed.py (every spec), play2vec
    participant Classifiers as evaluation/classifiers.py
    participant Report as evaluation/report.py and scoring.py
    participant Viz as visualization/calibration.py

    User->>CLI: stratalign evaluate --datasets ... [--distance-specs FILE ...]
    CLI->>Specs: spec_from_mapping(each JSON file), to check it (D53)
    CLI->>Corpus: load_corpus(PreparedCorpus(corpus), ...) (section 2)
    CLI->>Run: selected_matches (evaluation/development_split.py): all, development or test matches (D39)
    CLI->>Records: start_record, then write evaluation.json (running)
    loop runs_required: every dataset, then without SoccerTrack (D8)
        CLI->>Run: evaluate(corpus, config)
        loop every method
            Run->>Methods: Method.rank(corpus, ...): a named method, or spec_method(a config's spec)
            Methods->>Distance: distance_from_spec(spec, teams, last_frames, band)
            Methods->>Protocol: cross_match_rankings, or per_fold_rankings for play2vec
            loop every query, other matches only
                Protocol->>Retriever: search(query, corpus, distance, k)
                Retriever->>Distance: distances_to, lower_bounds_to (dtw/ kernels, for the query and its mirror image, D29)
                Retriever-->>Protocol: k nearest
            end
            Protocol-->>Run: Rankings
        end
        Run->>Classifiers: situation_features(corpus)
        loop every classifier and target (gradient boosting, D26)
            Classifiers-->>Run: classifier_forecasts, refitted per held-out match
        end
        Run->>Report: forecast_all (precedent, base-rate and classifier forecasts), comparisons (bootstrap)
        Run-->>CLI: EvaluationResult
        CLI->>Viz: evaluation_calibration(result)
        Viz-->>CLI: the reliability diagrams
        CLI->>Records: write_result: scores.csv, comparisons.csv, calibration.png, run.json
        CLI->>Records: add the run summary to evaluation.json
    end
    CLI->>Records: finish_record (complete, failed or interrupted)
```

### `stratalign spec`: a named method's distance as a config (D53)

```mermaid
sequenceDiagram
    actor User
    participant CLI as cli/spec.py
    participant Methods as evaluation/methods.py
    participant Specs as distance_similarity_functions/<br/>spec_mapping.py

    User->>CLI: stratalign spec interaction
    CLI->>Methods: METHODS[name].spec
    CLI->>Specs: spec_to_mapping(spec)
    CLI-->>User: the JSON config, to edit and pass to evaluate --distance-specs
```

### `stratalign feature-ablation`: experiment E4 (D59) and its correction of A (D60)

`develop` runs E4a to E4c on the development matches; `freeze` writes the selected configurations;
`benchmark` scores them once on the test matches (`experiments/e4/e4-no-a-correction/PROTOCOL.md`).
Every feature is computed once per situation into a `FeatureTable`, which every config's distance
reads, and each config's scores are cached, so a stopped run resumes. A second table holds the
instantaneous groups computed from each situation's final frame alone, which the corrected A reads;
`--plan a_correction` freezes and benchmarks it beside E4's frozen B and C
(`experiments/e4/e4-a-correction/PROTOCOL.md`).

```mermaid
sequenceDiagram
    actor User
    participant CLI as cli/feature_ablation.py
    participant Corpus as situation_corpus/corpus.py
    participant Scoring as evaluation/ablation_scoring.py
    participant Configs as evaluation/ablation_configs.py
    participant Selection as evaluation/feature_selection.py
    participant Records as run_records/ablation_files.py
    participant Viz as visualization/ablation.py

    User->>CLI: stratalign feature-ablation develop --configurations ...
    CLI->>Corpus: load_corpus, then selected_matches (development)
    CLI->>Scoring: corpus_feature_table (every feature, once; and FINAL_FRAME_GROUPS)
    loop each temporal configuration
        CLI->>Configs: reference_configs, category_trials, group_trials
        loop each config not in the cache
            CLI->>Scoring: undefined_situations, then score_config (reads the table)
            CLI->>Records: ScoreCache.save
        end
        CLI->>Scoring: gain_differences, selection_score_difference (contributions)
        CLI->>Selection: forward_selection (evaluates through the cache)
        CLI->>Records: write_rows, write_json (trials, references, selection, candidates)
    end
    User->>CLI: stratalign feature-ablation freeze, then benchmark
    CLI->>Configs: benchmark_entries(selected), or correction_entries with --plan a_correction
    CLI->>Scoring: score_config on the test matches; built-in methods rank as in evaluate
    CLI->>Records: benchmark.csv, comparisons.csv
    User->>CLI: stratalign feature-ablation figures
    CLI->>Viz: ablation_figures(rows)
```

### `stratalign search` and `stratalign figure`: one moment of a match (D19)

`figure` takes the same steps, draws the query and its precedents with
`visualization/pitch.py`, and saves a PNG instead of printing.

```mermaid
sequenceDiagram
    actor User
    participant CLI as cli/search.py
    participant Moments as cli/moments.py
    participant Prepared as prepared_corpus/matches.py
    participant Live as precedent_search/live_match.py
    participant Search as precedent_search/search.py
    participant Corpus as situation_corpus/corpus.py
    participant Index as nearest_neighbor_retrieval_algorithms/<br/>feature_index.py, state_index.py
    participant Forecast as situation_corpus/prediction.py
    participant Serialise as precedent_search/serialise.py

    User->>CLI: stratalign search --match ... --at MM:SS
    CLI->>Moments: load_moment_match(args): find_match, then load it
    Moments->>Prepared: list_prepared(corpus), PreparedMatch.load()
    CLI->>Live: LiveMatch(match): segment possessions, infer directions
    CLI->>Live: query_at(period, row)
    Live-->>CLI: LiveQuery (or NoQuery with the reason)
    CLI->>Search: PrecedentSearch.load(PreparedCorpus(corpus), datasets, methods)
    Search->>Corpus: load_corpus (section 2)
    loop every method: ball, multi_agent, interaction, end_state
        Search->>Index: FeatureIndex.build(distance, situations), StateIndex.build for end_state
    end
    CLI->>Search: search(query, k)
    loop every method
        Search->>Index: prefix(query.frames).search_with_stats(query, k, own match excluded), query and mirror image (D29)
        Index-->>Search: nearest situations
        Search->>Forecast: precedent_distribution(labels, base rate)
    end
    Search-->>CLI: MethodSearch per method
    CLI->>Serialise: result_dict, when --json
    CLI-->>User: precedents and forecasts
```

### `stratalign benchmark`: speed at scale (P4-b, D15, D17)

`cli/benchmark.py` loads the corpus (section 2) and calls
`evaluation/benchmark/speed.py`. For each size, `run_benchmark` grows the corpus with
`augmentation.py` variants (speed only, never quality), builds a `FeatureIndex` (or, with
`--index clustered`, a `ClusteredFeatureIndex` from `clustered_index.py`, and with
`--index signatures` one ordered by prefix signatures, `prefix_signature_index.py`), and times
real queries. With `--queries-from`, `load_query_pool` first builds the situations of other
prepared matches (from another `MatchStore`, with `build_corpus` from section 2) and the queries
come from them instead, never indexed (D35). With `--prefix-seconds`, each query is cut to
each length and searched in the index's `prefix`, as the live search does; for `end_state`
the index is then a `StateIndex` (`state_index.py`). With `--growing` as well, each query is
instead followed a frame at a time by a `GrowingSearch` (`growing_search.py`, D37), which
updates its answer by growing DTW tables (`dtw/growing.py`). `cli/benchmark.py` then saves the
results, with the machine they were measured on, in `outputs/benchmarks/<timestamp>/`, through
`run_records`.

## 4. The live browser (`live_browser`)

The one tool for looking through the prepared corpus (D28): the page replays a
prepared match, with its possessions and events, and searches the possession in progress
at the playhead. The server answers as soon as it starts. Search requests get a 503 until the
background indexing has finished. Synthetic play prepared into `outputs/synthetic/` is
listed too: it is watched and searched from, but never indexed, and its possessions are
labelled with a one-match `build_corpus` so the outcome can be shown (D34).

```mermaid
sequenceDiagram
    actor User
    participant Main as live_browser/__main__.py
    participant Server as live_browser/server.py
    participant Browser as live_browser/live.py<br/>LiveBrowser
    participant Playback as live_browser/playback.py
    participant Search as precedent_search/search.py
    participant Live as precedent_search/live_match.py
    participant Serialise as precedent_search/serialise.py

    User->>Main: uv run python -m live_browser
    Main->>Browser: LiveBrowser(corpus, datasets, methods, threads, synthetic_dir)
    Browser->>Playback: Corpus(corpus_dir, synthetic_dir): the prepared matches
    Main->>Server: make_server(browser, host, port)
    Main->>Browser: start_indexing(), in a background thread
    Browser->>Search: PrecedentSearch.load(PreparedCorpus(corpus_dir), ...) (load_corpus, then an index per method)

    User->>Server: open the page, GET /api/status (polled)
    Server->>Browser: status(): indexing message, or ready
    User->>Server: GET /api/matches, /api/matches/{dataset}/{match}, .../tracking
    Server->>Playback: listing, overview, chunk of tracking rows
    User->>Server: GET .../live?period=&row= (as the playhead moves)
    Server->>Browser: live(dataset, match, period, row, k)
    alt still indexing
        Browser-->>Server: NotReadyError, sent as 503
    else ready
        Browser->>Live: live_match(...): LiveMatch, cached per match
        Browser->>Live: query_at(period, row)
        Browser->>Search: search(query, k)
        opt a synthetic match
            Browser->>Browser: _labels: situation_corpus.build_corpus of this match alone
        end
        Browser->>Serialise: query_dict, result_dict, outcome_dict
        Browser-->>Server: JSON: query, precedents, forecasts, actual outcome
    end
    Server-->>User: the page updates the precedents and forecasts
```
