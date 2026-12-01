# pitch_orientation

Rotates situations so the team in possession always attacks toward +x.

- `attacking_direction.py`: infers each team's direction per period from
  goalkeeper positions (only players on the pitch for at least half the period
  count, so a late substitute can't be mistaken for the keeper; if the two
  teams contradict each other, a team whose keeper is unmistakably deep
  decides, which handles a striker camped deeper than a high-playing keeper),
  rotates tracking 180° (x, y → -x, -y) when needed, and `normalize_window`
  applies it to a situation and its continuation. Source arrays are never
  modified.
  Why: `docs/methods/attacking_direction.md`.
