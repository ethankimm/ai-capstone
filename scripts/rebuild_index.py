#!/usr/bin/env python3
"""Regenerate results/INDEX.md and results/EXPERIMENTS.md from results/<run_id>/. Run after
adding or editing a run record; commit the output."""
from latentreasoning.runlog.index import rebuild

if __name__ == "__main__":
    rebuild()
    print("rewrote results/INDEX.md and results/EXPERIMENTS.md")
