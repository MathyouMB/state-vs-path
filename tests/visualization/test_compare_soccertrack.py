import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/demo_retrievals/compare_soccertrack.py"
ST_DIR = ROOT / "data/raw/soccertrack-v2"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("compare_soccertrack", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_soccertrack"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not ST_DIR.is_dir(), reason="SoccerTrack v2 raw data not downloaded")
def test_soccertrack_demo_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = load_script()
    out = tmp_path / "soccertrack.png"

    exit_code = script.main(["--output", str(out)])
    printed = capsys.readouterr().out
    summary = script.run(output=tmp_path / "again.png")

    assert exit_code == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert summary.query.startswith(script.QUERY_MATCH)
    assert summary.corpus_size > 20
    for method, neighbours in summary.results.items():
        ids = [sid for sid, _ in neighbours]
        assert len(ids) == 3 and all(sid.startswith(script.CORPUS_MATCH) for sid in ids)
        assert all(sid in printed for sid in ids), method
        distances = [d for _, d in neighbours]
        assert distances == sorted(distances)


@pytest.mark.skipif(not ST_DIR.is_dir(), reason="SoccerTrack v2 raw data not downloaded")
def test_soccertrack_demo_rejects_same_match_for_query_and_corpus(tmp_path: Path) -> None:
    script = load_script()

    with pytest.raises(SystemExit, match="different matches"):
        script.run(output=tmp_path / "x.png", corpus_match=script.QUERY_MATCH)
