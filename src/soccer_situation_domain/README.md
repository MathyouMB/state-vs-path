# soccer_situation_domain

Core types for the P4A prototype: find past soccer situations similar to a
given one, and see what happened next.

- `tracking.py`: ball and player positions over time, and the corpus frame rate
  (`FRAME_RATE_HZ` = 25, `FRAME_SECONDS`)
- `match.py`: a loaded match (`Match`) and its events (`MatchEvent`), the shared
  event vocabulary (`EventType`) every loader maps onto, and the `HOME`/`AWAY` labels
- `situation.py`: possessions and the situations inside them
- `events.py`: outcome labels (`NextAction`, `PossessionEnd`, `SituationOutcome`)
  and the final-third line used to label territory
