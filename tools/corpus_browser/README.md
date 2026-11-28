# corpus_browser

A local web tool for looking through the prepared corpus (`outputs/corpus/`, written by
`stratalign prepare`) and playing a match back on a pitch.

```bash
uv run python -m corpus_browser                  # http://127.0.0.1:8765/
uv run python -m corpus_browser --open           # and open it in a browser
uv run python -m corpus_browser --corpus other/corpus --port 9000
```

Run it from the repository root, so the default `outputs/corpus` is found. It needs no
dependencies beyond the project's own: a standard-library HTTP server and a plain
HTML/JavaScript page, with no build step.

## The page

- **Matches** on the left, grouped by dataset, with a filter box.
- **The pitch**: home in blue, away in orange, the ball in white with a 2 s trail.
  Positions are as prepared (metres from the centre spot, y up, attacking direction as
  recorded, so teams swap ends at half-time). Playback interpolates between the 25 Hz frames.
  Players are slots, not named players: the domain types keep no player IDs (D10).
- **Transport**: play/pause, speed (0.25× to 16×), period tabs, a clock (time since the
  start of the period) and the possession at the playhead, from
  `segmentation.segment_possessions`.
- **Timeline**: the possessions as bands (home above, away below), shots as tall ticks and
  set pieces as short ones. Click or drag to seek.
- **Events** on the right, for the current period, with a filter. Clicking one jumps to
  1 s before it.
- **Keys**: Space play/pause, ←/→ 5 s (with Shift 30 s), `,`/`.` one frame, `N`/`P`
  next/previous event, `[`/`]` speed, `M`/`E` hide or show the match and event panels
  (also the buttons at either end of the header; remembered in this browser).
- The address bar keeps the match, period and frame (`#/pff/10505?p=2&t=1234`), so a
  moment can be bookmarked or shared with someone who has the same corpus.

## Code

- `corpus.py`: what is served. `Corpus` lists and loads prepared matches (keeping the two
  most recent in memory, since a PFF match is about 120 MB of arrays). `match_overview`
  gives the periods, events and possessions with frames converted to **row indices** within
  the period. `tracking_chunk` encodes a slice of rows as float32.
- `server.py`: the HTTP routes (listed at the top of the file). The sidebar logo and tab icon are the project logo, served from `assets/logo.svg`. A request can only reach a
  match that `list_prepared` found, and only files directly in `static/`.
- `__main__.py`: the command line.
- `static/`: the page (`index.html`, `style.css`, `app.js`). It fetches tracking 30 s at a
  time and two chunks ahead of the playhead.

The tracking chunk format: float32 little-endian, shaped `(rows, 1 + n_home + n_away, 2)`,
the ball then the home slots then the away slots, each `(x, y)`; NaN where not tracked.

Tests are in `tests/corpus_browser/`.

## Checks

`tools/` is linted and formatted by ruff, and its tests run with the suite. It is **not**
yet covered by mypy or the import contracts, because `[tool.mypy] files` and
`[tool.importlinter]` only list `src/` (and agents may not edit those sections). It passes
`uv run mypy tools/corpus_browser` when run by hand.
