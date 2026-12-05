#!/usr/bin/env python3
"""Turn the rule-swap pairs written by rule_swap.py (artifacts/rule_swap/simcoconut/pairs.json) into CODI eval inputs, so every
model answers exactly the same original and edited questions. Writes <out>/startfirst.json and <out>/startlast.json: one row per
unique question (A items keep their test id; B items get "<A id>|<dir>"), with level, answer and steps as eval_synthetic_codi
expects.

  python scripts/analysis/rule_swap_inputs.py <pairs.json> <out dir>"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO))
from latentreasoning.tasks.synthetic_v2 import parse_chain_question, render_chain  # noqa: E402
from make_rulechain_startlast import start_last  # noqa: E402


def row(rid, level, q, ans):
    rc = render_chain(parse_chain_question(q))
    assert rc["answer"] == str(ans).strip(), (rid, rc["answer"], ans)  # gold recomputed from the question itself
    return dict(id=rid, level=level, task="depth2", question=q, answer=rc["answer"], steps=rc["steps"])


def main():
    pairs, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    rows, seen = [], set()
    for p in pairs:
        if p["id"] not in seen:
            seen.add(p["id"]); rows.append(row(p["id"], p["L"], p["A_q"], p["A_gold"]))
        rows.append(row(f"{p['id']}|{p['dir']}", p["L"], p["B_q"], p["B_gold"]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "startfirst.json").write_text(json.dumps(rows, indent=0))
    (out / "startlast.json").write_text(json.dumps([dict(r, question=start_last(r["question"])) for r in rows], indent=0))
    print(f"{len(seen)} originals, {len(rows) - len(seen)} edited, {len(rows)} rows")


if __name__ == "__main__":
    main()
