# src

The StratAlign 2.0 packages and how they work together. Each package has its own
`README.md` for the details; this page shows how they depend on each other and what
runs when you use the three entry points:

1. [Preparing the corpus](#1-preparing-the-corpus-stratalign-prepare) (`stratalign prepare`)
2. [Loading the corpus](#2-loading-the-prepared-corpus-load_corpus), the step every
   other entry point starts with
3. [The CLI](#3-the-cli-stratalign-evaluate-search-figure-benchmark) (`stratalign evaluate`,
   `search`, `figure`, `benchmark`)
4. [The live browser](#4-the-live-browser-toolslive_browser) (`tools/live_browser`)

> **Keep this page current.** When a package or module is added, moved, renamed or
> removed, or an entry point starts calling something different, update the diagrams
> here in the same PR (see `AGENTS.md`).

## Packages and their dependencies

Imports only go downward. import-linter enforces the layers (`pyproject.toml`,
`[tool.importlinter]`):

| layer | package | what it is |
|---|---|---|
| 1 | `cli` | the `stratalign` command: arguments and output only |
| 2 | `precedent_search` | the live search (P4-c) over the evaluation corpus |
| 3 | `evaluation` | the experiments: corpus, accuracy protocol, forecasting, the classifier baseline, speed benchmark |
| 4 | `visualization`, `pitch_orientation`, `nearest_neighbor_retrieval_algorithms` | figures; attacking direction; exact k-NN retrieval |
| 5 | `segmentation`, `distance_similarity_functions` | possessions and 5 s situations; the distances and their DTW engine |
| 6 | `dataset_loaders` | the raw data: the four dataset parsers and the synthetic one, GRF (`sources/`), and preparing the corpus with them |
| 7 | `prepared_corpus` | the prepared corpus on disk: writing, listing and reading its matches (D42) |
| 8 | `soccer_situation_domain` | the shared types; depends on nothing in the project |

Packages import each other from the root (`from evaluation import load_corpus`): a package's
`__init__.py` exports the names other packages use, and its files are its own business (D43).
import-linter enforces this too, for `src/` and `tools/`.
The sequence diagrams below still name the file that does the work.

Every package imports `soccer_situation_domain`, so those arrows are left out:

```mermaid
flowchart TD
    cli[cli]
    live[tools/live_browser]
    search[precedent_search]
    evaluation[evaluation]
    viz[visualization]
    orient[pitch_orientation]
    nn[nearest_neighbor_retrieval_algorithms]
    seg[segmentation]
    dist[distance_similarity_functions]
    loaders[dataset_loaders]
    prepared[prepared_corpus]
    domain[(soccer_situation_domain)]

    cli --> search
    cli --> evaluation
    cli --> viz
    cli --> seg
    cli --> dist
    cli --> loaders
    cli --> prepared

    live --> search
    live --> evaluation
    live --> seg
    live --> loaders
    live --> prepared

    search --> evaluation
    search --> nn
    search --> orient
    search --> seg
    search --> dist
    search --> loaders
    search --> prepared

    evaluation --> viz
    evaluation --> orient
    evaluation --> nn
    evaluation --> seg
    evaluation --> dist
    evaluation --> prepared

    viz --> seg
    orient --> seg
    nn --> dist
    loaders --> prepared

    seg --> domain
    dist --> domain
    prepared --> domain
```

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
    participant Prepare as dataset_loaders/prepare.py
    participant Registry as dataset_loaders/sources/registry.py
    participant Source as dataset_loaders/sources/<br/>metrica, idsse, pff, soccertrack, grf
    participant Domain as soccer_situation_domain
    participant Prepared as prepared_corpus/matches.py
    participant Disk as outputs/corpus

    User->>CLI: stratalign prepare [--synthetic] --datasets ...
    CLI->>Prepare: prepare_corpus(raw_dir, out, datasets, synthetic)
    Note over Prepare,Registry: DATASETS, or SYNTHETIC_DATASETS with --synthetic<br/>(written to outputs/synthetic instead)
    loop every dataset
        Prepare->>Registry: DATASETS[name].list_matches(raw_dir)
        Registry-->>Prepare: match ids
        loop every match
            Prepare->>Prepared: is_prepared(out, dataset, match_id)?
            alt not prepared yet, or --overwrite
                Prepare->>Registry: DATASETS[name].load_match(raw_dir, match_id)
                Registry->>Source: load_match(...)
                Source->>Domain: Match, TrackingSequence at 25 Hz, MatchEvents
                Source-->>Prepare: Match
                Prepare->>Prepared: write_match(match, dataset, out)
                Prepared->>Disk: match.json + tracking.npz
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
    participant Caller as evaluate, benchmark,<br/>PrecedentSearch.load
    participant Corpus as evaluation/corpus.py
    participant Prepared as prepared_corpus/matches.py
    participant Orient as pitch_orientation
    participant Poss as segmentation/possessions.py
    participant Sit as segmentation/situations.py
    participant Outcomes as segmentation/outcomes.py
    participant Inter as distance_similarity_functions/<br/>interaction.py

    Caller->>Corpus: load_corpus(corpus_dir, datasets, situation_seconds)
    Corpus->>Prepared: list_prepared(corpus_dir, [dataset])
    loop every prepared match
        Corpus->>Prepared: PreparedMatch.load() (read_match)
        Prepared-->>Corpus: Match
        Corpus->>Orient: infer_attacking_directions(match.tracking)
        Corpus->>Poss: segment_possessions(match)
        Poss-->>Corpus: PossessionSegments
        Corpus->>Sit: extract_situations(segments, situation_seconds)
        Sit-->>Corpus: SituationWindows, plus why others were left out
        Corpus->>Orient: normalize_window(window, directions)
    end
    loop every window
        Corpus->>Outcomes: label_window(window)
        Corpus->>Inter: features(situation), to drop incomplete tracking
    end
    Corpus-->>Caller: EvaluationCorpus (situations, outcomes, teams, start_rows)
```

## 3. The CLI (`stratalign evaluate`, `search`, `figure`, `benchmark`)

`cli/main.py` builds one parser and hands each subcommand its `run`.

### `stratalign evaluate`: the accuracy experiment (D6)

```mermaid
sequenceDiagram
    actor User
    participant CLI as cli/evaluate.py
    participant Corpus as evaluation/corpus.py
    participant Folders as evaluation/folders.py
    participant Run as evaluation/run.py
    participant Methods as evaluation/methods.py
    participant Protocol as evaluation/protocol.py
    participant Retriever as nearest_neighbor_retrieval_algorithms<br/>brute_force or cascade
    participant Distance as distance_similarity_functions<br/>ball, multi_agent, interaction, end_state, play2vec
    participant Classifiers as evaluation/classifiers.py
    participant Report as evaluation/report.py and forecasting/
    participant Viz as visualization/calibration.py

    User->>CLI: stratalign evaluate --datasets ...
    CLI->>Corpus: load_corpus (section 2)
    CLI->>Folders: start_record, then write evaluation.json (running)
    loop runs_required: every dataset, then without SoccerTrack (D8)
        CLI->>Run: evaluate(corpus, config)
        loop every method
            Run->>Methods: Method.rank(corpus, ...)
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
        CLI->>Run: write_result(result, folder)
        Run->>Report: scores.csv, comparisons.csv
        Run->>Viz: calibration.png
        CLI->>Folders: add the run summary to evaluation.json
    end
    CLI->>Folders: finish_record (complete, failed or interrupted)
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
    participant Corpus as evaluation/corpus.py
    participant Index as nearest_neighbor_retrieval_algorithms/<br/>feature_index.py, state_index.py
    participant Forecast as evaluation/forecasting/prediction.py
    participant Serialise as precedent_search/serialise.py

    User->>CLI: stratalign search --match ... --at MM:SS
    CLI->>Moments: load_moment_match(args): find_match, then load it
    Moments->>Prepared: list_prepared(corpus), PreparedMatch.load()
    CLI->>Live: LiveMatch(match): segment possessions, infer directions
    CLI->>Live: query_at(period, row)
    Live-->>CLI: LiveQuery (or NoQuery with the reason)
    CLI->>Search: PrecedentSearch.load(corpus, datasets, methods)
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
prepared matches (`list_prepared`, then `build_corpus` from section 2) and the queries
come from them instead, never indexed (D35). With `--prefix-seconds`, each query is cut to
each length and searched in the index's `prefix`, as the live search does; for `end_state`
the index is then a `StateIndex` (`state_index.py`). With `--growing` as well, each query is
instead followed a frame at a time by a `GrowingSearch` (`growing_search.py`, D37), which
updates its answer by growing DTW tables (`dtw/growing.py`). Results go to
`outputs/benchmarks/<timestamp>/`, through `evaluation/folders.py`.

## 4. The live browser (`tools/live_browser`)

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
    Browser->>Search: PrecedentSearch.load(...) (load_corpus, then FeatureIndex or StateIndex per method)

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
            Browser->>Browser: _labels: evaluation.corpus.build_corpus of this match alone
        end
        Browser->>Serialise: query_dict, result_dict, outcome_dict
        Browser-->>Server: JSON: query, precedents, forecasts, actual outcome
    end
    Server-->>User: the page updates the precedents and forecasts
```
