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

## Open questions

Not decided yet. Do not act on these without asking the user.

- **Common sampling rate.** Proposal: 25 Hz, which is native for Metrica and IDSSE, with PFF
  (29.97 Hz) resampled to it.
- **kloppy.** Whether to add it (`uv add kloppy`) for the IDSSE, PFF and Metrica Game 3 loaders,
  rather than writing parsers by hand.
- **SoccerTrack.** Only a sample of v1 is available locally, and v2 has no confirmed event data.
  Proposal: exclude it from the corpus and say so in the paper.
- **PFF coverage.** Only 33 of 64 matches have tracking files locally. Can the rest be
  recovered, or do we use 33?
- **Broadcast estimated positions.** Whether to accept PFF's estimated off-camera player
  positions, and report results both with and without them.
