# segmentation

Turns a loaded match into `Possession`s and 5 s `Situation`s for retrieval.

- `possessions.py`: rule-based possession segmentation, from Metrica's event
  definitions: `segment_possessions(match)` gives each possession as a
  `PossessionSegment`, with how it started and ended. The rules, their limitations
  and how often each applies: `docs/methods/possessions.md`.
- `situations.py`: situation extraction. Each situation is the first 5 s of a
  possession (`SituationWindow.situation`); what followed is kept separately as its
  continuation. `extract_situations` also says why each other possession was left out
  (too short, ball not tracked: `ball_rejection`).
- `outcomes.py`: outcome labels for each situation, from its possession's
  events and continuation: next action, how the possession ends, and whether
  the ball reaches the final third. Situations whose possession ended inside
  the 5 s window get no labels. Definitions are in the module docstring and in
  `docs/decisions.md` (D6).
