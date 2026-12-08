# Possession segmentation

Code: `src/core/domain/segmentation/possessions.py` (`segment_possessions`). Every corpus situation is the
first 5 s of a possession (`segmentation/situations.py`), so these rules decide what the corpus
contains.

## Where the rules come from

They follow Metrica's event definitions (`data/raw/metrica/documentation`): a player keeps
possession until another player takes over, a shot is deflected, the ball goes out of play, or
the referee stops play. Every loader translates its events into the same event types (D9), so
the same rules segment every dataset.

| Event type | Role | Meaning |
|---|---|---|
| SET PIECE | opens a possession | a restart |
| RECOVERY | opens a possession | the ball is won, or play restarts after a dead ball |
| PASS | continues it | |
| BALL LOST, BALL OUT, SHOT, FAULT RECEIVED | closes it | the other team takes over, the ball leaves the pitch, a shot ends the attack, or the referee stops play |
| CHALLENGE | ignored | a duel, recorded once for each side |
| CARD | ignored | not part of play |

Events are taken in order within each period, and nothing spans a period boundary.

## How a possession starts and ends

- An opening event closes the open possession, if there is one: a SET PIECE as `next_restart`,
  a RECOVERY as `unmarked_turnover`. The new possession starts with the event's type as its
  reason.
- A pass or a closing event of the other team, with no closing event in between, closes the
  open possession as `unmarked_turnover` and opens a new one as `inferred`. A pass or a closing
  event with no possession open also opens an `inferred` one.
- A closing event ends the possession with the event's type as its reason, and a possession
  still open when the period ends ends as `period_end`.

Possessions with an inferred start or an unmarked turnover are kept, labelled, so that they can
be filtered.

## Metrica's late BALL LOST

Metrica sometimes records the winner's RECOVERY up to about 1 s before the loser's BALL LOST for
the same turnover. Read in order, that BALL LOST would cut the winner's new possession short and
open a one-event possession for the team that has just lost the ball. Instead it is added to the
possession before, which then ends with BALL LOST (`_is_late_turnover_record`;
`LATE_TURNOVER_FRAMES` is 1 s).

## Frames

A possession runs from its first event's start frame to the latest end frame among its events
(an event without an end frame ends where it starts). It is clipped to end on the frame before
the next possession's first event, and to the period. A possession left with no frames after
clipping, for example because its first event shares a frame with the next possession's, is
dropped.

## Limitations

- Events are annotations, not ground truth. Carries between events are assumed to stay with the
  possessing team, and short loose-ball phases are absorbed into a neighbouring possession.
- Metrica has no ball-in-play flag. Dead-ball time before a restart is left out only because
  possessions start at the restart event.
- Event frames are annotated, so possession boundaries are only as accurate as the annotation,
  within a few frames.

## Situation length

A situation is the first 5 s of a possession. `stratalign evaluate --situation-seconds` sets
another length (D40). The length decides which possessions are long enough to be used.
Measured on 2026-12-06 over the 83 prepared matches (31,823 possessions, 2,014 of them ending
in a shot):

| length | possessions long enough | their share of all possession time | possessions ending in a shot kept | median time left after it |
|---|---|---|---|---|
| 2 s | 15,754 (50%) | 98% | 1,268 (63%) | 7.2 s |
| 3 s | 13,749 (43%) | 96% | 1,167 (58%) | 8.1 s |
| **5 s** | 11,050 (35%) | 91% | 999 (50%) | 9.3 s |
| 8 s | 8,601 (27%) | 84% | 784 (39%) | 10.1 s |
| 10 s | 7,432 (23%) | 80% | 681 (34%) | 10.3 s |

- These counts are before the evaluation's other exclusions (missing ball, a closing event
  inside the window, incomplete tracking), which leave 9,088 situations at 5 s.
- 38% of all possessions last a single frame: one recorded touch, with no sequence to compare.
- Half of the possessions that end in a shot are shorter than 5 s, so results at 5 s describe
  possessions that last at least 5 s, not all possessions.

## On the corpus

Measured on 2026-12-01 over the 50 prepared matches (76,425 events):

| | Metrica | IDSSE | PFF | SoccerTrack v2 | All |
|---|---|---|---|---|---|
| matches | 2 | 7 | 31 | 10 | 50 |
| possessions | 737 | 2,141 | 12,104 | 3,670 | 18,652 |
| start `inferred` | 7% | 63% | 36% | 49% | 41% |
| end in an `unmarked_turnover` | 8% | 10% | 19% | 70% | 28% |
| median length | 4.2 s | 2.5 s | 1.7 s | 3.8 s | 2.2 s |

- Inferred starts and unmarked turnovers are rare in Metrica, whose definitions the rules follow,
  and common in the other datasets, whose events are translated into Metrica's types.
  SoccerTrack v2's events have no BALL LOST, FAULT RECEIVED, CHALLENGE or CARD. So a SoccerTrack
  possession that does not end in a shot, with the ball out or at the end of the period ends in
  an unmarked turnover. IDSSE records few RECOVERY events (206, against 1,217 BALL LOST), so most
  of its possessions after a turnover have no opening event and start as inferred.
- The late BALL LOST rule applies to 52 records: 30 in Metrica, 22 in PFF and none in IDSSE or
  SoccerTrack v2.
- 399 of the 19,051 possessions found (2.1%) are empty after clipping and dropped: 206 in PFF,
  188 in IDSSE, 4 in SoccerTrack v2 and 1 in Metrica.
