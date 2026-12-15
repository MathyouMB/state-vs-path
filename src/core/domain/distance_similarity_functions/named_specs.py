"""The named distances, as specs read from their configs (``named_configs/``).

Each config is in the form of a config file, written out in full, and ``NAMED_SPECS`` reads them with
``spec_from_mapping``, the same reader ``stratalign evaluate --distance-specs`` uses. Adding a
distance means adding a config to ``named_configs/``, or a config file. Why each one is set as it is:
``docs/methods/ball.md``, ``multi_agent.md``, ``interaction.md`` and ``end_state.md``.
"""

from collections.abc import Mapping

from soccer_situation_domain import SituationKey

from .composed import ComposedDistance, DistanceSpec, distance_from_spec
from .named_configs import NAMED_CONFIGS
from .spec_mapping import spec_from_mapping

NAMED_SPECS: dict[str, DistanceSpec] = {
    name: spec_from_mapping(config) for name, config in NAMED_CONFIGS.items()
}


def named_distance(
    name: str,
    possessing_teams: Mapping[SituationKey, str] | None = None,
    *,
    cache: bool = False,
    last_frames: int | None = None,
) -> ComposedDistance:
    """The named distance `name` (``NAMED_SPECS``), as ``distance_from_spec`` makes it."""

    if name not in NAMED_SPECS:
        raise ValueError(f"unknown distance {name!r}; choose from {list(NAMED_SPECS)}")
    return distance_from_spec(
        NAMED_SPECS[name], possessing_teams, cache=cache, last_frames=last_frames
    )
