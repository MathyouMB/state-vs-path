# pitch_orientation

Rotates situations so the team in possession always attacks toward +x.

- `attacking_direction.py`: infers each team's direction per period from
  goalkeeper positions, rotates tracking 180° (x, y → -x, -y) when needed, and
  `normalize_window` applies it to a situation and its continuation. Source
  arrays are never modified.
