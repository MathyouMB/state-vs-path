<p align="center">
  <img src="assets/logo.svg" alt="" width="128">
</p>

<h1 align="center">State vs. Path</h1>

<p align="center">
  <b>Evaluating Tactical Similarity for Precedent Retrieval in Soccer</b><br>
  The code and experiments behind the paper, and StratAlign 2.0, the search engine they run on
</p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/moment-still.svg">
    <img src="assets/moment.svg" width="100%" alt="An animated pitch. The home side wins the ball, and play stops at 6:19 with the ball on the left wing. The ball paths of the 20 closest moments in 82 other matches flow in from all over, meet there, and carry on. Seven of them, in orange, end in a shot, where the usual rate is 1 in 10. Then the real continuation is shown: it ends in a shot too, at 6:25.">
  </picture>
</p>

Six minutes into a match, the home side wins the ball, and five seconds later it is out on the left
wing. StratAlign 2.0 searches 82 other matches for the twenty moments most like this one. Seven of
them ended in a shot, where one in ten is normal. Six seconds later this one did too, and the keeper
saved it.

Now watch the pale lines. The twenty precedents come from all over the pitch: by the way they got
there, they have little in common. What they share is where they ended up. That is the question this
project ended up asking.

<p align="center">
  <a href="#the-question">The question</a> ·
  <a href="#what-we-found">What we found</a> ·
  <a href="#before-you-believe-us">Before you believe us</a> ·
  <a href="#try-it">Try it</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#check-our-work">Check our work</a> ·
  <a href="#field-notes">Field notes</a> ·
  <a href="#the-data">The data</a>
</p>

## The question

Coaches reason by precedent: *we have been here before, so what did we do next, and did it work?* A
search engine for precedents needs to know when two moments of soccer are *alike*, and there are two
quite different answers:

- **The path.** Two moments are alike if play got there the same way: the same run of the ball, the
  same movement of the teams over the last few seconds. This is how trajectory retrieval usually works,
  the lab's original [StratAlign](sources/stratalign_paper.pdf) included. It compares whole clips and
  aligns them in time with dynamic time warping.
- **The state.** Two moments are alike if everyone is in the same place *now*: where the ball is, where
  both teams stand and how they are moving, who is pressing the player on the ball. How they got there
  does not count.

We do not settle it by asking which precedents *look* more alike. A search always finds something, and
twenty little pitches that look alike are very convincing. We settle it by asking which precedents
**forecast what happens next**: the next action, how the possession ends, and whether the ball reaches the
final third, in matches the search has never seen.

## What we found

**The state wins.** We took the three similarity measures this project started with (the ball alone,
the ball plus the shape of both teams, and that plus the interactions around the ball) and made each
compare more or less of the past: the whole five seconds with time warping, the whole five seconds frame
by frame, the last second, and only the last frame. Then we scored the forecasts of each.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/state-path-dark.svg">
    <img src="assets/state-path-light.svg" width="100%" alt="A line chart of the Brier score each similarity measure gains over the base rate, as it compares less of the past: the whole 5 seconds time-warped, the whole 5 seconds frame by frame, the last second, and the last frame. All three measures do best on the last frame. The ball alone goes from +0.055 to +0.059. Ball and team shape goes from +0.052 to +0.063, and with interactions from +0.050 to +0.064. Over the whole 5 seconds both are below the ball alone; at the last frame both are above it. A dashed reference line for the end-state distance, 37 features of the last 0.2 seconds, sits above them all at +0.070.">
  </picture>
</p>

For every measure, the last frame alone forecasts better than the whole five seconds, on all three
outcomes. The ball's position on the last frame (+0.059) beats every measure that follows the whole path
(at most +0.055). Comparing less of the past helps the measures more the more they know about the
players: +0.004 for the ball, +0.011 with team shape, +0.014 with interactions.

**Warping the path does not help either.** Over the whole five seconds, time warping gains at most 0.001
over comparing frame by frame. Our time warping mostly *is* frame by frame: it gives exactly the same
distance for 73 to 99% of pairs of situations, depending on the measure.

**The players matter, but only in the state.** Over five seconds, adding the shape of both teams to the
ball made the forecasts slightly *worse* (+0.052 against +0.055). On the last frame it made them better:
by 0.012 on the next action, with a 95% interval of 0.006 to 0.018, and by 0.004 on how the
possession ends. (On the final third it was 0.005 worse. That outcome is mostly about where the ball is,
[see below](#before-you-believe-us).) This was the question of our
[proposal](sources/project_proposal.pdf), *Do Player Interactions Improve Predictive Soccer Play
Retrieval?*, and it turned out to depend on when you look.

**Interactions add little on top of team shape.** Pressure on the player on the ball, how close the
support is and how fast the nearest defender is closing in: on the last frame they gain 0.0004, and over
the whole path they lose 0.003.

**A richer state does better still.** [`end_state`](docs/methods/end_state.md) is a state built on
purpose: 37 features of the last 0.2 s, of the ball, both teams' positions *and motion*, and the player on
the ball. It gains +0.070, the best on all three outcomes. On the whole corpus of 83 matches it beats the
ball alone on all three outcomes, and it does so again on the 41 matches that had no part in its design.

<details>
<summary><b>The numbers behind the chart</b></summary>
<br>

Mean Brier score gained over the base rate (higher is better), averaged over the three outcomes, with
k&nbsp;=&nbsp;20 precedents. 42 development matches, 4,507 situations, each forecast from the other 41
matches. The base rate's own Brier scores are 0.383, 0.513 and 0.500.

|  | Whole 5 s, time-warped | Whole 5 s, frame by frame | Last 1 s, frame by frame | Last frame |
|---|---|---|---|---|
| Ball (`ball`) | +0.0549 | +0.0541 | +0.0546 | +0.0593 |
| Ball + team shape (`multi_agent`) | +0.0525 | +0.0523 | +0.0583 | +0.0632 |
| Ball + shape + interactions (`interaction`) | +0.0495 | +0.0484 | +0.0587 | **+0.0636** |

`end_state`, same matches: **+0.0697**. Every outcome on its own, the intervals, and an audit of the
whole grid are in [`state_versus_path.md`](docs/methods/state_versus_path.md)
([D47](docs/decisions.md)).

Over all 83 matches, every method at its own setting, in Brier scores (lower is better). The last
column is the fairest, because `end_state` was designed on other matches. (Only its feature scales come
from all 83, and they use no outcomes.)

|  | The next action | How the possession ends | Reaching the final third | Mean gain | … on the 41 test matches |
|---|---|---|---|---|---|
| base rate | 0.375 | 0.511 | 0.500 |  |  |
| `play2vec` | 0.364 | 0.517 | 0.389 | +0.038 | +0.031 |
| `interaction` | 0.351 | 0.513 | 0.373 | +0.050 | +0.045 |
| `multi_agent` | 0.348 | 0.513 | 0.369 | +0.052 | +0.046 |
| `ball` (StratAlign 1.0) | 0.350 | 0.508 | 0.364 | +0.055 | +0.049 |
| `gradient_boosting` (no retrieval) | 0.339 | 0.502 | **0.342** | +0.068 | +0.041 |
| `end_state` | **0.329** | **0.498** | 0.345 | **+0.071** | **+0.064** |

Log-loss, every paired comparison and the same run without SoccerTrack are in
[`end_state.md`](docs/methods/end_state.md#the-official-evaluation-all-83-matches).

</details>

## Before you believe us

- **Part of "the final third" is already decided.** In 18% of situations the ball is in the final third
  when the search is made, and all of them are counted as reaching it. That outcome rewards knowing where
  the ball is now, which favours the ball alone and the last frame. It is also most of the mean gain (75
  to 87%). Scored the usual binary way, which halves it, the order stays the same: `end_state` +0.044, the
  last frame with interactions +0.039, the ball's last frame +0.034, the ball's whole path +0.031.
- **We tested one kind of path, and one kind of time warping.** Our time warping divides the cost by the
  number of frames, so any warp costs extra and it rarely warps at all. "Path" here means our three
  measures over the whole window. A path measure built differently, or a mix of the two (the state now
  plus a weighted amount of the path), might do better. We have not tried it yet.
- **The grid ran on 42 development matches only**, with no interval for the difference between two
  settings, and the best of twelve cells is flattered by being picked. On 26 matches, differences of
  about 0.0015 were within the noise. The direction is the same for all three measures, but the small
  steps are not significant.
- **"The last frame" is not quite one frame.** Goalkeepers are found, and players required to be seen,
  over the whole five seconds, and the closing speed looks back 0.2 s. And 53% of last frames have no
  clear player on the ball, so there the interaction measure is the team-shape measure.
- **`end_state` was designed on these same development matches.** Its lead over the plain last frame
  (+0.006) may be partly that. Its result on the 41 untouched test matches is in the table above.
- **You may not need retrieval.** Gradient boosting, an ordinary classifier that finds no precedents, is
  about as good: behind `end_state` on the next action and level with it on the other two. On our
  development matches, a well-regularised logistic regression
  [beat every retrieval method](docs/methods/end_state_development.md#8-classifiers-and-comparing-predicted-outcomes).
  If a probability is all you want, train a classifier. What retrieval adds is the evidence: twenty real
  moments you can go and watch.
- **Five seconds was our choice.** [Two thirds of possessions](docs/methods/possessions.md#situation-length)
  are over before then, and so are half of those that end in a shot. These results are about the ones that
  last. We have not yet shown that the state still wins at three seconds, or at eight.
- **Much of the tracking is estimated.** Seven in ten situations come from World Cup matches tracked from
  the TV broadcast, where more than half of the player positions we sampled were estimates of people off
  camera. SoccerTrack v2 has no observed ball at all. Its ball is drawn from event to event, which can give
  away where it goes next, so we run everything a second time without SoccerTrack.
- **The speed tests use invented situations. The accuracy tests never do.** To time a million situations we
  fill the corpus with mirrored, stretched and jittered copies of real ones
  ([D15](docs/decisions.md#d15-augmented-and-synthetic-situations-are-for-speed-benchmarks-only)). They sit
  closer together than real soccer would, which probably flatters the search.

## Try it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which fetches Python and everything
else. Two of the matches, from Metrica, are a `git clone` away, so you can start without asking us for
anything:

```bash
git clone https://github.com/MathyouMB/stratalign2 && cd stratalign2
git clone https://github.com/metrica-sports/sample-data data/raw/metrica
uv run stratalign prepare --datasets metrica   # about 20 s
uv run python -m live_browser --open           # http://127.0.0.1:8768/
```

The last line opens the [live browser](src/adapters/driving/live_browser/README.md). This is it at the
moment from the top of the page, with the full corpus:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/live-browser-dark.webp">
    <img src="assets/live-browser-light.webp" width="100%" alt="The live browser. On the left, the pitch with both teams, the ball and its path, above a timeline of the match's possessions. On the right, the forecasts of four distances side by side with the base rate, what really happened ticked, and the list of precedents.">
  </picture>
</p>

It replays a match and searches as it plays. Every time the possession grows it looks again, with path
and state measures side by side, and the forecasts move with the play. Pause anywhere, open a precedent,
or jump to it in its own match. What really happened stays hidden until you press <kbd>O</kbd>, so you can
guess first. Only the input is pretend: a recorded match, played back frame by frame in place of a live
tracking feed. The search is the real one.

Metrica alone gives you 275 situations, which is enough to see everything work and far too few to forecast
with. The full corpus has 9,088 ([how to get it](#the-data)).

### In the terminal

Everything else is one command, `uv run stratalign`:

| Command | What it does |
|---|---|
| `prepare` | Reads the raw datasets once, and saves every match in the same format |
| `search` | Finds one moment's precedents, and prints the forecasts they give |
| `figure` | Draws the same answer on a pitch, as a PNG |
| `evaluate` | Scores every method's forecasts over the corpus, comparing as much of the path as you ask |
| `benchmark` | Times the search on up to a million situations |

`--help` lists each one's options, and the [command-line README](src/adapters/driving/cli/README.md)
explains them. Here is the same moment once more, in the full corpus:

```console
$ uv run stratalign search --match Sample_Game_1 --at 6:19.1
…
metrica/Sample_Game_1 · period 1 · 06:19.1
Home in possession since 06:14.1: searching with the whole 5 s situation

                                     ball  multi_agent  interaction    end_state    base
…
possession_end  shot                  24%          29%          20%          34%     10%
                turnover              32%          41%          51%          56%     66%
                out_of_play           34%          20%          20%          10%     19%
                foul_won              10%          10%          10%           0%      5%
…
end_state: 40 of 8949 candidates scored exactly, 3.4 ms
   1  idsse/DFL-MAT-J03WQQ           P1 07:58.1  d=  2.549  loss / turnover / yes
   2  pff/3853                       P2 11:56.9  d=  3.399  pass / shot / yes
   3  soccertrack/128058             P2 38:20.4  d=  3.473  pass / turnover / yes
…
what happened (next action / possession end / final third): pass / shot / yes
```

## How it works

1. **Make the matches alike.** The four datasets disagree about frame rates, units, which way is up and what
   counts as an event. `stratalign prepare` turns them all into one kind of match: metres from the centre
   spot, 25 frames a second, nine types of event.
2. **Cut them into situations.** [A few rules](docs/methods/possessions.md) group the events into
   possessions. The first five seconds of a possession are a *situation*, turned so that the team on the
   ball attacks to the right. Its last frame is the moment of the search, and what comes after is its
   *outcome*: the next action, how the possession ends, and whether the ball reaches the final third.
3. **Measure how alike two situations are.** This is the part we experiment on:

   | Distance | What it compares | Path or state |
   |---|---|---|
   | `ball` | The ball's position. Over the whole path, time-warped, this is StratAlign 1.0. | either |
   | [`multi_agent`](docs/methods/multi_agent.md) | The same, plus the shape of both teams: where they are, how compact, how wide and deep, how high the defence sits | either |
   | [`interaction`](docs/methods/interaction.md) | The same again, plus the pressure, support and closing speed around the ball carrier | either |
   | [`play2vec`](docs/methods/play2vec.md) | A vector learned from the whole situation (our re-implementation) | path |
   | [`end_state`](docs/methods/end_state.md) | 37 features of the last 0.2 s, motion included | state |

   The first three compare frames, so they can be run over any part of the situation: the whole five
   seconds with time warping (their default), frame by frame without it (`--band-seconds`), or only the
   end (`--last-seconds`). None of them cares which player is which, or whether a move went down the left
   or the right ([how](docs/methods/mirror_invariance.md)). None of them ever sees an outcome.
4. **Forecast.** The 20 nearest situations from other matches are the precedents. The share of them that
   ended each way, nudged towards the base rate, is the forecast.
5. **Score.** Every situation takes a turn as the query, and its forecast is scored against what really
   happened, with the Brier score. [`gradient_boosting`](docs/methods/gradient_boosting.md) forecasts the
   same situations without retrieving anything, to keep us honest.

### Exact, and fast enough to follow a match

The search never approximates. [Lower bounds](docs/methods/lower_bounds.md) rule out situations that cannot
be among the nearest 20, and what comes back is exactly what a full scan would return. Every benchmark
re-runs some of its queries as a full scan to check. These are milliseconds per query, the median of 50 with
the 95th percentile in brackets, on one laptop (Apple M4 Max, 12 threads):

| Situations searched | `end_state` | `ball` | `multi_agent` | `interaction` |
|---|---|---|---|---|
| 10,000 | 2 (2) | 2 (3) | 8 (10) | 27 (36) |
| 100,000 | 3 (4) | 6 (8) | 27 (31) | 74 (123) |
| 1,000,000 | 13 (16) | 47 (55) | 210 (244) | 556 (1,145) |

The state is cheaper as well as better: `end_state` compares one short window instead of a whole warped
path. At the largest size, [a tree of boxes](docs/methods/clustered_index.md) brings `multi_agent` down from
210 ms to 40, for twice the memory.

A new frame of tracking arrives every 40 ms. [`GrowingSearch`](docs/methods/growing_search.md) updates the
last answer instead of starting again, and over a million situations that takes a median of 3 ms under `ball`,
9 ms under `multi_agent` and 38 ms under `interaction`. The live browser does not use it yet: with 9,088
situations, searching afresh is quick enough.

## Check our work

Every run writes itself down. `evaluate` and `benchmark` each start a new folder with the results and a
record of the command, the commit, whether the checkout was clean, the package versions, the settings and
how long it took. The numbers on this page come from those records, or from the
[log of how `end_state` was developed](docs/methods/end_state_development.md). To get them again:

```bash
# The moment at the top of the page (30 s)
uv run stratalign search --match Sample_Game_1 --at 6:19.1

# State versus path: the four columns of the grid, on the 42 development matches (12 min in all)
uv run stratalign evaluate --matches development --retriever cascade \
    --methods ball multi_agent interaction end_state
uv run stratalign evaluate --matches development --retriever cascade \
    --methods ball multi_agent interaction --band-seconds ball=0 multi_agent=0 interaction=0
uv run stratalign evaluate --matches development --retriever cascade \
    --methods ball multi_agent interaction --band-seconds ball=0 multi_agent=0 interaction=0 \
    --last-seconds ball=1 multi_agent=1 interaction=1
uv run stratalign evaluate --matches development --retriever cascade \
    --methods ball multi_agent interaction --band-seconds ball=0 multi_agent=0 interaction=0 \
    --last-seconds ball=0.04 multi_agent=0.04 interaction=0.04

# End state beats the ball on all three outcomes, over all 83 matches (9 min)
uv run stratalign evaluate --methods ball end_state --classifiers

# ... and on the 41 test matches it was not designed on (22 min)
uv run stratalign evaluate --matches test --methods ball end_state

# Every other method in the full-corpus table (1 h 47 min)
uv run stratalign evaluate --retriever cascade

# A million situations, searched exactly, in 13 ms (20 min)
uv run stratalign benchmark --method end_state --threads 12
```

The times are for the same laptop, with 64 GB of memory and 14 workers, and they need the full corpus. With
Metrica's two matches, `uv run stratalign evaluate --datasets metrica` takes a minute and a half and shows
that the pipeline runs, nothing more.

Two more local web pages read the records, and can lay any two runs over each other:

```bash
uv run python -m evaluation_browser --open   # scores, comparisons and their intervals, calibration
uv run python -m benchmark_browser --open    # latency by corpus size, pruning, hardware
```

The figures on this page are drawn from the corpus and the records too, by
[`readme_moment.py`](scripts/readme_moment.py) and [`readme_state_path.py`](scripts/readme_state_path.py),
which also prints the grid's table. [`readme_results.py`](scripts/readme_results.py) prints the full-corpus
table.

## Field notes

A lot of the work was finding out what the data really is. Some things we know now:

- **We were asking the right question at the wrong moment.** Adding the players to the ball's path did
  nothing, and for a while it looked as if the players did not matter. They did. We were comparing them
  over five seconds of play that had already happened
  ([the log](docs/methods/end_state_development.md)).
- **PFF's smoothed ball knows the future.** It is drawn from event to event, so halfway through a situation
  it is already drifting towards the next one. We use the raw ball, which is missing from about a third of
  the frames, and leave out the situations it is missing from
  ([D7](docs/decisions.md#d7-pff-raw-ball-smoothed-players)).
- **The staircases at the top of this page are not a bug.** SoccerTrack v2 puts everyone on a grid of about
  a metre. One step of it in a fifth of a second looks like a 5 m/s run
  ([D3](docs/decisions.md#d3-soccertrack-v2-is-in-the-corpus)).
- **Both teams can have the ball.** Metrica sometimes logs it as won up to a second before it is lost. The
  possession rules have [a special case](docs/methods/possessions.md#metricas-late-ball-lost) for that.
- **We mislaid half a World Cup.** For the first week we worked with 31 of PFF's 64 matches. Google Drive
  splits a big download into several zip files, and we had most likely not got them all
  ([D36](docs/decisions.md#d36-all-64-pff-world-cup-matches-are-in-the-corpus)).
- **Scale is a modelling decision.** Our first pressure feature measured the nearest defender against the
  diagonal of the whole pitch, which made being closed down count about ten times less than where the ball
  was ([notes](docs/methods/interaction.md#normalisation-local-physically-motivated-scales-interactionscales)).
- **More was not better.** We tried sixteen more groups of features in `end_state`, passing lanes and control
  of space among them. None helped, and some made it worse. Weights learned from the outcomes came out nearly
  equal and gained nothing ([the log](docs/methods/end_state_development.md#adding-more)).
- **An experiment can change while it runs.** The distance code was edited in the same folder during our
  first full evaluation, and nothing on disk would have told us. That is why every run now records its commit
  and whether the checkout was clean
  ([D16](docs/decisions.md#d16-every-evaluation-gets-its-own-timestamped-folder-described-by-evaluationjson)).

## Find your way around

- **Why is it like this?** [`docs/decisions.md`](docs/decisions.md) has every decision, numbered and dated,
  with its reasons, and then the questions that are still open. "D7" on this page is number 7.
- **How does a method work?** [`docs/methods/`](docs/methods/README.md) has a note on each, including what we
  tried first.
- **How was a result found?** [`state_versus_path.md`](docs/methods/state_versus_path.md) is the grid and its
  audit, and [`end_state_development.md`](docs/methods/end_state_development.md) is the whole experiment log
  that led to it, dead ends included.
- **How does the code fit together?** [`src/README.md`](src/README.md) draws the packages, and what each
  command calls.
- **Where did the idea come from?** [`sources/`](sources/README.md) has our proposal, the lab's research
  program and the first StratAlign paper.

## The data

The corpus is four public releases, and the credit for it belongs to the people who made them.

| Folder | Size | What it is | Matches | Situations |
|---|---|---|---|---|
| `pff-world-cup-2022` | 5.7&nbsp;GB | The 2022 World Cup, tracked from the broadcast, [released by PFF FC](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data) | 64 | 6,348 |
| `soccertrack-v2` | 62&nbsp;GB | University matches filmed in panorama: [SoccerTrack v2](https://arxiv.org/abs/2508.01802), Scott et al. (2025), CC BY 4.0 | 10 | 1,673 |
| `idsse` | 2.6&nbsp;GB | Bundesliga matches, tracked optically: [IDSSE](https://doi.org/10.1038/s41597-025-04505-y), Bassek et al. (2025), CC BY 4.0 | 7 | 792 |
| `metrica` | 180&nbsp;MB | Anonymised [sample games](https://github.com/metrica-sports/sample-data) from Metrica Sports | 2 | 275 |
| `skillcorner` | 1.9&nbsp;GB | SkillCorner's [open broadcast tracking](https://github.com/SkillCorner/opendata). Left out, as the only one at 10 Hz ([D1](docs/decisions.md#d1-skillcorner-is-excluded-from-the-corpus)). | | |
| `soccertrack` | 40&nbsp;MB | The sample from the first SoccerTrack. Left out, as it has no full match ([D3](docs/decisions.md#d3-soccertrack-v2-is-in-the-corpus)). | | |

The raw files are not in Git. They are in a private Hugging Face dataset,
[`MathyouMB/p4a-raw`](https://huggingface.co/datasets/MathyouMB/p4a-raw) (about 73 GB), and you need an
account that has been given access to it. From the repository root:

```bash
uvx --from huggingface_hub hf auth login   # with a token from huggingface.co/settings/tokens
uvx --from huggingface_hub hf download MathyouMB/p4a-raw --repo-type dataset --local-dir data/raw
uv run stratalign prepare                  # every match, once, into outputs/corpus/ (10 GB)
```

If the download is interrupted, run it again and it carries on. To fetch only some folders, add an
`--include` for each, such as `--include "idsse/*" --include "metrica/*"`.

Each dataset keeps its own licence (see the `LICENSE` or `README` in its folder). Do not make the Hugging
Face copy public without checking them.

The live browser can also play simulated games, from Google Research Football
([Radke and Tilbury, 2025](https://arxiv.org/abs/2503.19809)). They are only ever queries. No precedent and no
accuracy result comes from one
([D34](docs/decisions.md#d34-grf-games-can-be-watched-and-searched-from-in-the-live-browser-never-as-precedents)).

## Working on the code

```bash
uv sync                               # install everything, including the dev tools
git config core.hooksPath .githooks   # run the quality gate before every commit
scripts/check.sh                      # ruff, mypy, import contracts, tests
```

The code is a hexagon (ports and adapters). `src/core/` is the football, the methods, the experiments and the
live search, and `src/adapters/` connects it to files, plots, the command line and the web pages. `tests/` has
the same folders. Rules for AI coding agents, and the guardrails that enforce them, are in
[AGENTS.md](AGENTS.md).

## Where it comes from

This is Project 4 of
[*From Pixels to Decisions*](sources/cards_soccer_analytics_research_program.pdf), the soccer analytics
research program of the CARDS lab (Carleton Analytics & Research in Data Systems) at Carleton University, and a
course project for COMP 5118 (Trends in Big Data Management, Fall 2026). The program calls the system
StratAlign 2.0. It builds on the lab's original [StratAlign](sources/stratalign_paper.pdf), which finds
similar possessions by the path of the ball alone. Here that method is the one to beat. We call it
**StratAlign 1.0**, and the code calls it `ball`.

The program splits the project into three parts:

| Part | What it asks for | Where it stands |
|---|---|---|
| **P4&#8209;a** | One corpus, a multi-agent distance, and a test of whether precedents forecast better than base rates and the ball alone | Built and evaluated. It became the state-versus-path question, and it is most of this page. |
| **P4&#8209;b** | Indexing, lower bounds and scale | Exact search, timed at up to a million situations. Not built: a distance that pairs up individual players. |
| **P4&#8209;c** | Retrieval while a match is being played | A demo on replayed matches. Not built: a live tracking feed, and video of the precedents. |

(The Hugging Face dataset is called `p4a-raw` after the first part.)

To cite it:

```bibtex
@misc{macraebovell2026statevspath,
  author       = {MacRae-Bovell, Matthew},
  title        = {State vs. Path: Evaluating Tactical Similarity for Precedent Retrieval in Soccer},
  year         = {2026},
  howpublished = {\url{https://github.com/MathyouMB/stratalign2}}
}
```
