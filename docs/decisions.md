# Decisions

Project decisions that are not obvious from the code: what was agreed, with whom, and why.
Agents and contributors must follow these. Do not reverse one without asking the user. Add new
decisions at the end of the log, and move an open question into the log once it is settled.

## Decision log

### D1. SkillCorner is excluded from the corpus

- **Date:** 2026-11-25
- **Agreed by:** Matthew and the course professor
- **Decision:** SkillCorner open data is not used in the retrieval corpus, the experiments or the
  reported results. Do not write a SkillCorner loader or add SkillCorner situations to the corpus.
- **The data stays.** `data/raw/skillcorner/` is kept as it is; it is excluded only from the
  corpus, not deleted. It stays listed in the README's download table, and the data inspector may
  still read it.
- **Why:** it is the only 10 Hz source, a different broadcast tracking product (with off-camera
  players extrapolated). The other datasets are 25–30 Hz.
- **Consequences:**
  - The corpus is Metrica + IDSSE + PFF World Cup 2022. SoccerTrack's status is an open question,
    below.
  - The paper must state that SkillCorner was excluded, and why.

### D2. Dataset loaders use kloppy

- **Date:** 2026-11-27
- **Agreed by:** Matthew
- **Decision:** tracking data is loaded through kloppy (PySport, BSD-3), wrapped by thin adapters in
  `dataset_loaders/` that return our own domain types. Nothing above `dataset_loaders` imports
  kloppy. Metrica is migrated first; IDSSE and PFF follow once Metrica is shown unchanged.
- **Why:** the research program names kloppy as the canonical loader (Section 2.2, and the S0.1
  data platform), and it already reads Metrica, Sportec (IDSSE) and PFF tracking. That saves
  writing those parsers by hand.
- **Type checking:** kloppy has inline annotations but ships no `py.typed` marker, so mypy rejects
  the import. A `[[tool.mypy.overrides]]` entry for `kloppy.*` sets
  `follow_untyped_imports = true`, so mypy reads kloppy's annotations and still checks our calls
  into it. Matthew added this override himself; agents may not edit `[tool.mypy]`.
- **Known gaps:** kloppy cannot read Metrica's legacy CSV event files (only Game 3's JSON events),
  and its PFF event support is marked partial. Our adapters parse what kloppy does not cover.

## Open questions

Not decided yet. Do not act on these without asking the user.

- **Common sampling rate.** Proposal: 25 Hz, which is native for Metrica and IDSSE, with PFF
  (29.97 Hz) resampled to it.
- **SoccerTrack.** Only a sample of v1 is available locally, and v2 has no confirmed event data.
  Proposal: exclude it from the corpus and say so in the paper.
- **PFF coverage.** Only 33 of 64 matches have tracking files locally. Can the rest be
  recovered, or do we use 33?
- **Broadcast estimated positions.** Whether to accept PFF's estimated off-camera player
  positions, and report results both with and without them.
