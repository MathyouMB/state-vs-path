# soccer_situation_domain

Core types for the P4A prototype: find past soccer situations similar to a
given one, and see what happened next.

- `tracking.py`: ball and player positions over time, the corpus frame rate
  (`FRAME_RATE_HZ` = 25, `FRAME_SECONDS`), `mirrored`, the same tracking reflected
  left to right (y -> -y), and `slice_tracking`, some of its frames
- `match.py`: a loaded match (`Match`) and its events (`MatchEvent`), the shared
  event vocabulary (`EventType`) every loader maps onto, the `HOME`/`AWAY` labels, and
  `freeze`, which makes a match's arrays read-only
- `situation.py`: possessions and the situations inside them, how a possession was found
  (`PossessionSegment`), a situation with what followed it (`SituationWindow`) and how much of
  a possession is one by default (`PREFIX_SECONDS`). `segmentation` makes them. Also `SituationKey`
  (`situation_key(situation)` = `(match_id, situation id)`), which identifies a situation
  everywhere a corpus is indexed, ranked or labelled
- `pitch.py`: the 105 x 68 m pitch (`PITCH_LENGTH_M`, `PITCH_WIDTH_M`) and the
  final-third line used to label territory (`FINAL_THIRD_X_M`)
- `datasets.py`: the dataset names: `CORPUS_DATASETS`, in corpus order (D9), and
  `SYNTHETIC_DATASETS`, which never enter the corpus (D15). `dataset_loaders` reads them
- `events.py`: outcome labels (`NextAction`, `PossessionEnd`, `SituationOutcome`)
