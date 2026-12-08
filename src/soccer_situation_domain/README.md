# soccer_situation_domain

Core types for the P4A prototype: find past soccer situations similar to a
given one, and see what happened next.

- `tracking.py`: ball and player positions over time, the corpus frame rate
  (`FRAME_RATE_HZ` = 25, `FRAME_SECONDS`), and `mirrored`, the same tracking reflected
  left to right (y -> -y)
- `match.py`: a loaded match (`Match`) and its events (`MatchEvent`), the shared
  event vocabulary (`EventType`) every loader maps onto, the `HOME`/`AWAY` labels, and
  `freeze`, which makes a match's arrays read-only
- `situation.py`: possessions and the situations inside them, and `SituationKey`
  (`situation_key(situation)` = `(match_id, situation id)`), which identifies a situation
  everywhere a corpus is indexed, ranked or labelled
- `pitch.py`: the 105 x 68 m pitch (`PITCH_LENGTH_M`, `PITCH_WIDTH_M`) and the
  final-third line used to label territory (`FINAL_THIRD_X_M`)
- `events.py`: outcome labels (`NextAction`, `PossessionEnd`, `SituationOutcome`)
