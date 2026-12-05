#!/usr/bin/env python3
"""Score one model's predictions on the shared swap pairs, with the same summary as rule_swap.py.

  python scripts/analysis/rule_swap_score.py <name> <preds.json> <pairs.json> <out_dir>
Writes <out_dir>/summary.json (all levels and per level) and prints the table."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rule_swap import LEVELS, summarize  # noqa: E402  (same statistics as the SIM-Coconut run)


def main():
    name, preds, out = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[4])
    pairs = json.loads(Path(sys.argv[3]).read_text())
    ok = lambda pid, gold: int(str(preds.get(pid)).strip() == str(gold).strip())
    P = [dict(p, A_ok=ok(p["id"], p["A_gold"]), B_ok=ok(f"{p['id']}|{p['dir']}", p["B_gold"])) for p in pairs]
    missing = sum(p["id"] not in preds for p in pairs) + sum(f"{p['id']}|{p['dir']}" not in preds for p in pairs)
    assert missing == 0, f"{missing} predictions missing"
    acc_A = {L: sum(a for i, a in {p["id"]: p["A_ok"] for p in P if p["L"] == L}.items()) /
             len({p["id"] for p in P if p["L"] == L}) for L in LEVELS}
    s = dict(model=name, levels=list(LEVELS), clean_accuracy_by_level=acc_A, all_levels=summarize(P),
             by_level={L: summarize([p for p in P if p["L"] == L]) for L in LEVELS})
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(name, "clean accuracy by level:", {L: round(v, 3) for L, v in acc_A.items()})
    print(f"{'dir':6} {'n':>5} {'acc A':>6} {'acc B':>6} {'change':>7}  95% CI          p")
    for k, v in s["all_levels"].items():
        print(f"{k:6} {v['n']:5d} {v['acc_A']:6.3f} {v['acc_B']:6.3f} {v['change_pts']:+7.1f}  "
              f"[{v['ci_pts'][0]:+5.1f}, {v['ci_pts'][1]:+5.1f}]  {v['mcnemar_p']:.2g}")


if __name__ == "__main__":
    main()
