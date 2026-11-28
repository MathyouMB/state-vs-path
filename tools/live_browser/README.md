# live_browser

The P4-c demo: watch a prepared match as if it were live, while the possession in
progress is searched for precedents under every distance as it unfolds (D19).

```bash
uv run python -m live_browser                    # http://127.0.0.1:8768/
uv run python -m live_browser --open             # and open it in a browser
uv run python -m live_browser --datasets metrica idsse --methods interaction
```

Run it from the repository root, so the default `outputs/corpus` is found. Matches play
straight away; the search is ready once the corpus is indexed in the background (about
12 s for all four datasets; the chip in the header says when). Like the other tools it
needs nothing beyond the project's own dependencies and has no build step.

**What is faked, and what is not.** The input is a recorded match replayed frame by frame,
standing in for streaming tracking from broadcast video (P1-a). The retrieval is real:
exact k-nearest-neighbour search over the corpus, with the evaluation's distances and
forecasts.

## The page

It looks and works like the corpus browser, with a precedents panel on the right.

- **Matches** on the left, and under them the period's **possessions**: start, team,
  how it ended and its length. Faded ones are not in the corpus (shorter than 5 s or too
  incompletely tracked). Click one to pause at the end of its 5 s situation.
- **The pitch** and **transport** are the corpus browser's. The dashed line is the
  **query**: the ball's path since the possession started, up to 5 s. On the timeline
  the same window is outlined, and possessions in the corpus are drawn stronger.
- **Live precedents** (right), refreshed as the playhead moves (at most every 0.14 s
  while playing):
  - the **query**: the team in possession and how much of the possession is searched.
    It is a growing *prefix* until 5 s ("live prefix"), then the whole 5 s situation
    ("final"), after which the forecast stops changing, because the evaluation forecasts
    what happens after the first 5 s. It also says how long the search took and how
    many candidates each distance scored exactly.
  - **Forecasts**: for each target (next action, possession end, reaching the final
    third), each distance's forecast side by side (outcome shares among its k
    precedents, shrunk toward the base rate), with the base rate as a tick. *Show
    outcome* (key `O`) marks what actually happened, when the possession is in the corpus.
  - **Precedents** for one distance (tabs, keys `1` `2` `3`): match, time, distance and
    outcome. Click one to **preview** its first 5 s, turned so the team in possession
    attacks right, with the query's ball path overlaid. **Watch it in the replay** opens
    that match at that moment; **Back** in the header returns.
  - `k` (5 to 40) is the number of precedents per distance.
- Precedents never come from the match being watched, as in the evaluation.
- **Keys**: Space play/pause, ←/→ 5 s (Shift 30 s), `,`/`.` one frame, `N`/`P`
  next/previous possession, `[`/`]` speed, `1` `2` `3` distance, `O` outcome, `M`/`F`
  hide or show the side panels, Esc close the preview. The address bar keeps the match,
  period and frame, as in the corpus browser.

## Code

- `live.py`: what is served. `LiveBrowser` reuses `corpus_browser.corpus.Corpus` for
  playback and builds an `evaluation.precedent_search.search.PrecedentSearch` in a background
  thread (`start_indexing`); `live` answers a moment with `LiveMatch.query_at` and
  `PrecedentSearch.search` (the interface `stratalign search` uses too), `situations`
  marks which possessions are in the corpus, and `situation` gives a precedent's
  oriented tracking for the preview.
- `server.py`: the HTTP routes (listed at the top of the file). The playback routes are
  the corpus browser's. `/live` answers 503 until the index is ready.
- `__main__.py`: the command line (`--corpus`, `--datasets`, `--methods`, `--threads`,
  `--host`, `--port`, `--open`).
- `static/`: the page (`index.html`, `style.css`, `app.js`). The stylesheet starts from
  the corpus browser's so the tools look alike.

Tests are in `tests/live_browser/`.

## Checks

`tools/` is linted and formatted by ruff, and its tests run with the suite. It is not
covered by mypy or the import contracts (D13). It passes
`MYPYPATH=tools:src uv run mypy tools/live_browser tools/corpus_browser` when run by hand.
