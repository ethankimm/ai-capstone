from latentreasoning.runlog.index import render_experiments_log, render_results_index
from latentreasoning.runlog.manifest import RESULTS_DIR

STALE = "stale -- run `uv run python scripts/rebuild_index.py` and commit the result"


def test_results_index_up_to_date():
    assert (RESULTS_DIR / "INDEX.md").read_text() == render_results_index(), f"results/INDEX.md {STALE}"


def test_experiments_log_up_to_date():
    assert (RESULTS_DIR / "EXPERIMENTS.md").read_text() == render_experiments_log(), f"results/EXPERIMENTS.md {STALE}"
