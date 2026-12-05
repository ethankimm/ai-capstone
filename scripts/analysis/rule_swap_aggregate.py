#!/usr/bin/env python3
"""Collect every model's rule-type swap summary (artifacts/rule_swap/<key>/summary.json) into one table
(artifacts/rule_swap/aggregate.md, aggregate.json): paper Tables tab:rule-swap-models and tab:rule-swap-pooled (Pooled row, and a pooled table with 95% CIs).

Per model: change in accuracy (points) for each of the 9 directions, with significance. Pooled row: inverse-variance weighted
mean over the informative models (originals neither at ceiling, > 0.95, nor near floor, < 0.10), with the SE taken from each
model's bootstrap 95% CI (width / 3.92). No model is run.

  python scripts/analysis/rule_swap_aggregate.py"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "artifacts/rule_swap"
DIRS = [f"{x}->{y}" for x in "PTD" for y in "PTD"]
MODELS = [
    ("CODI (start last)", "latent", "startlast"),
    ("CODI (stabilized)", "latent", "stab"),
    ("CODI (relay)", "latent", "relay"),
    ("Coconut", "latent", "coconut"),
    ("Rule-gated CODI", "per-step", "gated"),
    ("SIM-CODI (start last)", "per-step", "sim"),
    ("SIM-CODI (start first)", "per-step", "simsf"),
    ("SIM-Coconut", "per-step", "simcoconut"),
    ("CODI-0 (start last)", "no-loop", "startlast0"),
    ("CODI-0 (start first)", "no-loop", "stab0"),
    ("Pause-token CODI", "no-loop", "pause"),
]  # (paper name, group, folder under artifacts/rule_swap/)
BONF = 0.05 / 9


def mark(v):
    return "**" if v["mcnemar_p"] < BONF else "*" if v["mcnemar_p"] < 0.05 else ""


def main():
    rows, missing = [], []
    for name, group, rel in MODELS:
        f = HERE / rel / "summary.json"
        if not f.exists():
            missing.append(name); continue
        s = json.loads(f.read_text())["all_levels"]
        acc = sum(s[d]["acc_A"] * s[d]["n"] for d in DIRS) / sum(s[d]["n"] for d in DIRS)
        status = "ceiling" if acc > 0.95 else "floor" if acc < 0.10 else "informative"
        rows.append(dict(model=name, group=group, acc=acc, status=status, dirs=s))
    pooled = {}
    inf = [r for r in rows if r["status"] == "informative"]
    for d in DIRS:
        w = [(r["dirs"][d]["change_pts"], ((r["dirs"][d]["ci_pts"][1] - r["dirs"][d]["ci_pts"][0]) / 3.92) or 1e-6) for r in inf]
        if w:
            W = sum(1 / se ** 2 for _, se in w); m = sum(x / se ** 2 for x, se in w) / W; se = math.sqrt(1 / W)
            p = math.erfc(abs(m / se) / math.sqrt(2))
            pooled[d] = dict(change_pts=m, ci_pts=[m - 1.96 * se, m + 1.96 * se], mcnemar_p=p, n_models=len(w))
    (HERE / "aggregate.json").write_text(json.dumps(dict(models=rows, pooled=pooled, missing=missing)))

    head = "| Model | Group | Acc. on originals | " + " | ".join(DIRS) + " |\n|" + "---|" * (3 + len(DIRS)) + "\n"
    body = "".join(f"| {r['model']} | {r['group']} | {r['acc']:.2f}{'' if r['status'] == 'informative' else ' (' + r['status'] + ')'} | "
                   + " | ".join(f"{r['dirs'][d]['change_pts']:+.1f}{mark(r['dirs'][d])}" for d in DIRS) + " |\n" for r in rows)
    if pooled:
        body += (f"| **Pooled** ({len(inf)} informative models) | | | "
                 + " | ".join(f"**{pooled[d]['change_pts']:+.1f}**{mark(pooled[d])}" for d in DIRS) + " |\n")
    note = ("\nChange in accuracy, in points, when one rule of the first type is replaced by a fresh rule of the second type "
            "(L3–6, same items for every model). `*` p < 0.05, `**` p < 0.0056 (Bonferroni over 9 directions). "
            "Pooled = inverse-variance mean over models whose originals score between 0.10 and 0.95.\n")
    if pooled:
        cell = lambda v: f"{v['change_pts']:+.1f} ({v['ci_pts'][0]:+.1f} to {v['ci_pts'][1]:+.1f}){mark(v)}"
        names = dict(P="Parity", T="Threshold", D="Double")
        note += (f"\n## Pooled over the {len(inf)} informative models, with 95% CI (paper Table tab:rule-swap-pooled)\n\n"
                 "| Original rule | to Parity | to Threshold | to Double |\n|---|---|---|---|\n"
                 + "".join(f"| {names[x]} | " + " | ".join(cell(pooled[f"{x}->{y}"]) for y in "PTD") + " |\n" for x in "PTD"))
    if missing:
        note += f"\nMissing: {', '.join(missing)}.\n"
    (HERE / "aggregate.md").write_text("# Rule-type swap test: all models\n\n" + head + body + note)
    print(head + body + note)


if __name__ == "__main__":
    main()
