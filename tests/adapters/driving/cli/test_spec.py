import json

import pytest

from cli.main import main
from distance_similarity_functions import (
    NAMED_SPECS,
    spec_from_mapping,
    spec_to_mapping,
)


def test_spec_prints_a_named_methods_config(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["spec", "interaction"])

    printed = json.loads(capsys.readouterr().out)
    assert code == 0
    assert printed == spec_to_mapping(NAMED_SPECS["interaction"])
    assert spec_to_mapping(spec_from_mapping(printed)) == printed


def test_spec_knows_only_the_methods_with_a_spec() -> None:
    with pytest.raises(SystemExit):
        main(["spec", "play2vec"])
