# soccer_situation_domain

Core types for the P4A prototype: find past soccer situations similar to a
given one, and see what happened next.

- `tracking.py`: ball and player positions over time
- `situation.py`: possessions and the situations inside them
- `events.py`: outcome labels (`NextAction`, `PossessionEnd`, `SituationOutcome`)
  and the final-third line used to label territory
