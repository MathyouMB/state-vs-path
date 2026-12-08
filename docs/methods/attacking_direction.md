# Attacking direction

Code: `src/core/domain/pitch_orientation/attacking_direction.py`. Every situation is oriented with it
before a distance sees it (`situation_corpus`, `precedent_search.live_match`), so that the
team in possession always attacks toward +x.

## A half-turn, not a reflection

A team that attacks toward -x is rotated 180° about the centre spot, (x, y) -> (-x, -y). Any
further ball columns, such as height, are unchanged. This is exactly what happens when the
teams change ends at half-time, so each team's flanks are kept: a player on the attacking
team's right is still on its right. Negating x alone would also turn the attack around, but it
would move every player on the right to the left.

Left and right are handled separately: every distance treats a situation and its mirror image
across the long axis as the same ([mirror_invariance.md](mirror_invariance.md), D29).

## Finding each team's direction

In each period, a team's goalkeeper is taken to be the player whose mean x is furthest from
the centre line, and the team attacks away from that goal. Three rules guard this.

**Presence** (`MIN_PRESENCE = 0.5`). Only players who are on the pitch for at least half of
the period's frames can be the goalkeeper, so a substitute who comes on late and spends a few
minutes in the opponents' box is not taken for the keeper. A keeper always qualifies, even
after a goalkeeper substitution, because the two keepers' time adds up to the whole period.
The rule was added with the IDSSE loader (PR #7), after such a substitute broke the inference
on match DFL-MAT-J03WR9.

**Depth** (`MIN_GOALKEEPER_DEPTH_M = 25 m`). Both keepers' mean |x| must be at least 25 m,
about halfway from the centre line to the goal line, so that both are clearly in their own
half. Otherwise the period is ambiguous.

**Contradiction** (`CLEAR_GOALKEEPER_DEPTH_M = 40 m`). The two teams must come out attacking
opposite ways. In a one-sided game the dominant team's striker can spend a half deeper in the
opponents' half than its own keeper, who plays high, so the striker is taken for the keeper
and both teams appear to attack the same way. Then, if exactly one team's keeper is
unmistakable, with a mean |x| of at least 40 m (inside the penalty area on average), that team
decides and the other attacks the opposite way. Otherwise `AmbiguousAttackingDirectionError` is
raised rather than guessing. The rule only applies when the two teams contradict each other,
so it never changes a period the first rule settles. It was added with the SoccerTrack v2
loader (PR #13), for match 118576.

## On the corpus

Measured on 2026-12-01 over the 50 prepared matches (PFF 31, SoccerTrack v2 10, IDSSE 7,
Metrica 2), 102 periods in all:

- Every period gets a direction. None is ambiguous.
- The keepers' mean |x| runs from 27.4 m (SoccerTrack v2 132831, period 2) to 46.7 m, with a
  median of 38.2 m, so the 25 m depth rule rejects nothing. 148 of the 204 keepers are less
  than 40 m deep, so most of them could not overrule the other team.
- The presence rule changes which player is picked in 5 periods, but the direction in only
  one: DFL-MAT-J03WR9, period 2, which is ambiguous without it.
- The contradiction rule decides one period: SoccerTrack v2 118576, period 1, which is
  ambiguous without it.
