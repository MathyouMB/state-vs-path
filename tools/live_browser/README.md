# live_browser

The tool for looking through the prepared corpus (`outputs/corpus/`, written by
`stratalign prepare`), and the P4-c demo: play a match back on a pitch with its
possessions and events, while the possession in progress is searched for precedents under
every distance as it unfolds (D19). It replaced the corpus browser, whose playback and
events it took over (D28).

```bash
uv run python -m live_browser                    # http://127.0.0.1:8768/
uv run python -m live_browser --open             # and open it in a browser
uv run python -m live_browser --datasets metrica idsse --methods interaction
```

Run it from the repository root, so the default `outputs/corpus` is found.

**Synthetic play.** Google Research Football games prepared with `uv run stratalign
prepare --synthetic` (`outputs/synthetic`, or `--synthetic <dir>`) are listed under `grf`,
tagged *synthetic*. They play and are searched from like any match, but are never
indexed, so every precedent comes from the real corpus (D15, D34). Their possessions are
labelled the way the corpus labels its own, so *Show outcome* works for them too. GRF has
no event feed; its events are derived from ball ownership (`dataset_loaders/README.md`). Matches play
straight away; the search is ready once the corpus is indexed in the background (about
18 s for all four datasets; the chip in the header says when). Like the other tools it
needs nothing beyond the project's own dependencies and has no build step.

**What is faked, and what is not.** The input is a recorded match replayed frame by frame,
standing in for streaming tracking from broadcast video (P1-a). The retrieval is real:
exact k-nearest-neighbour search over the corpus, with the evaluation's distances and
forecasts.

## The page

- **Matches** on the left, grouped by dataset, with a filter box. Under them, two tabs
  (key `E` switches; remembered in this browser):
  - **Possessions** of the period: start, team, how it ended and its length. Faded ones
    are not in the corpus (shorter than 5 s or too incompletely tracked). Click one to
    pause at the end of its 5 s situation.
  - **Events** of the period, filtered by type (shots, set pieces, turnovers, passes).
    The one at the playhead is highlighted; click one to jump to 1 s before it.
- **The pitch**: home in blue, away in orange, the ball in white with a 2 s trail
  (*Ball trail*). Positions are as prepared (metres from the centre spot, y up, attacking
  direction as recorded, so teams swap ends at half-time); playback interpolates between
  the 25 Hz frames. Players are slots, not named players (D10). Each event is labelled on
  the pitch for a moment (*Event labels*). The dashed line is the **query**: the ball's
  path since the possession started, up to 5 s (*Query path*).
- **Transport**: play/pause, speed (0.25× to 16×), period tabs, a clock (time since the
  start of the period) and the possession at the playhead.
- **Timeline**: the possessions as bands (home above, away below; those in the corpus
  stronger), shots as tall ticks and set pieces as short ones, and the query window
  outlined. Click or drag to seek.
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
  - **Precedents** for one distance (tabs, keys `1` to `4`): match, time, distance and
    outcome. Click one to **preview** its first 5 s, turned so the team in possession
    attacks right, with the query's ball path overlaid. **End state** compares one moment,
    each situation's state after as many frames as the query has, not the path there, so
    its preview pauses at that moment, rings the precedent's ball and the query's ball
    there, and draws the query's path faint; its list says "by their state at … s".
    Every distance is mirror-invariant (D29), and the preview does not flip a precedent
    that matched the query's mirror image (y -> -y). That is about half of them: 49% of
    End state's precedents, over 10,000 from 500 random live queries (2026-12-01), with
    the ball on the other side of the pitch's long axis from the query's.
    **Watch it in the replay** opens that match at that moment; **Back** in the header
    returns.
  - `k` (5 to 40) is the number of precedents per distance.
- Precedents never come from the match being watched, as in the evaluation.
- **Keys**: Space play/pause, ←/→ 5 s (Shift 30 s), `,`/`.` one frame, `N`/`P`
  next/previous possession or event (whichever tab is showing), `E` possessions or events,
  `[`/`]` speed, `1` to `4` distance, `O` outcome, `M`/`F` hide or show the side panels,
  Esc close the preview. The address bar keeps the match, period and frame
  (`#/pff/10505?p=2&t=1234`), so a moment can be bookmarked or shared with someone who has
  the same corpus.

## Code

- `playback.py`: `Corpus` lists and loads prepared matches (keeping the two most recent in
  memory, since a PFF match is about 120 MB of arrays). `match_overview` gives the
  periods, events and possessions with frames converted to **row indices** within the
  period. `tracking_chunk` encodes a slice of rows as float32: little-endian, shaped
  `(rows, 1 + n_home + n_away, 2)`, the ball then the home slots then the away slots, each
  `(x, y)`; NaN where not tracked.
- `live.py`: what is served. `LiveBrowser` uses `playback.Corpus` for playback and builds an `precedent_search.search.PrecedentSearch` in a background
  thread (`start_indexing`); `live` answers a moment with `LiveMatch.query_at` and
  `PrecedentSearch.search` (the interface `stratalign search` uses too), `situations`
  marks which possessions are in the corpus, and `situation` gives a precedent's
  oriented tracking for the preview.
- `server.py`: the HTTP routes (listed at the top of the file). A request can only reach
  a match that `list_prepared` found, and only files directly in `static/`. `/live`
  answers 503 until the index is ready.
- `__main__.py`: the command line (`--corpus`, `--synthetic`, `--datasets`, `--methods`,
  `--threads`, `--host`, `--port`, `--open`).
- `static/`: the page (`index.html`, `style.css`, `app.js`). It fetches tracking 30 s at
  a time and two chunks ahead of the playhead. The other tools' stylesheets follow this
  one, so they look alike.

Tests are in `tests/live_browser/`.

## Checks

`tools/` is linted and formatted by ruff, and its tests run with the suite. It is not
covered by mypy or the import contracts (D13). It passes
`MYPYPATH=tools:src uv run mypy tools/live_browser` when run by hand.
