"""Working-directory helper: run every feasibility script from <repo>/data/interim/feasibility
(override with P4A_WORK). It holds cache/ (parsed pickles) and the results_*.json outputs.
data/raw is only ever read."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("P4A_WORK", ROOT / "data" / "interim" / "feasibility"))
(WORK / "cache").mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
