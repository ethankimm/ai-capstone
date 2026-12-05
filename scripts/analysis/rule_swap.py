#!/usr/bin/env python3
"""Rule-type swap test (paper Appendix B.1, Tables tab:rule-swap-pooled and tab:rule-swap-models): builds the swap pairs and
answers them with a Coconut-stack model (SIM-Coconut by default, plain Coconut with --ckpt). The CODI models answer the same
pairs with rule_swap_inputs.py, rule_swap_codi.sh and rule_swap_score.py; rule_swap_aggregate.py pools every model.

For each RuleChain test item A and each direction X->Y (X, Y in P/T/D), replace one randomly chosen rule of type X with a freshly
sampled rule of type Y (generator ranges, same position, everything else unchanged). The edited chain B must have a valid walk and
pass synthetic_v2.chain_accepted, like every test item. The model answers both A and B; the effect of X->Y is acc(B) - acc(A) on the
same items. Each direction is measured on its own pairs, so X->Y and Y->X are separate measurements, not one sign-flipped number.
Same-type swaps (X->X) are the control: they change only the constants, so they show how much a swap moves accuracy by itself.

  python scripts/analysis/rule_swap.py --out <dir> [--smoke] [--per_level 500] [--ckpt <dir>] [--data <test.json>]

Run with the Coconut-stack environment (the one scripts/eval_synthetic_coconut.py uses). Defaults: the SIM-Coconut checkpoint
<RULECHAIN_CKPTS>/pilot_k8_simcot_c1m6/checkpoint_26 and <workspace>/synthetic_data_v2/depth2_k8/test.json. Plain Coconut:
--ckpt <RULECHAIN_CKPTS>/gpt2_depth2_coconut_c1m6/checkpoint_10 (docs/models.md).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("LRM_WORKSPACE", REPO.parent))  # workspace folder (docs/reproduce.md)
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
from coconut_common import (encode_question, extract_answer_after_delimiter, finish_and_decode,  # noqa: E402
                            load_coconut, mcnemar_exact_p, run_passes)
from latentreasoning.tasks.synthetic_v2 import (Rule, RuleChain, chain_accepted, parse_chain_question,  # noqa: E402
                                                render_chain, run_chain)

CKPT = Path(os.environ.get("RULECHAIN_CKPTS", REPO / "rulechain-checkpoints")) / "pilot_k8_simcot_c1m6/checkpoint_26"
TEST = BASE / "synthetic_data_v2/depth2_k8/test.json"
K = 6
LEVELS = range(3, 7)
DIRS = [(x, y) for x in "PTD" for y in "PTD"]  # includes X->X controls
TRIES = 100


def sample_kind(rng, kind):
    """synthetic_v2.sample_rule with the type fixed."""
    if kind == "P":
        return Rule("P", a=rng.randint(1, 25))
    if kind == "T":
        t = rng.randint(20, 80)
        return Rule("T", t=t, a=rng.randint(1, min(20, 100 - t)), b=rng.randint(1, min(20, t)))
    t = rng.randint(10, 50)
    return Rule("D", t=t, b=rng.randint(1, t))


def swap(c, x, y, rng):
    """Replace one random rule of type x with a fresh rule of type y. -> (question, answer, position) or None."""
    pos = [i for i, r in enumerate(c.rules) if r.kind == x]
    if not pos:
        return None
    p = rng.choice(pos)
    for _ in range(TRIES):
        new = sample_kind(rng, y)
        if new == c.rules[p]:
            continue
        cc = RuleChain(c.x0, c.rules[:p] + (new,) + c.rules[p + 1:])
        if run_chain(cc.x0, cc.rules) is None or not chain_accepted(cc, random.Random(0)):
            continue
        rc = render_chain(cc)
        return rc["question"], rc["answer"], p + 1
    return None


def summarize(pairs, seed=0, nboot=2000):
    rng = random.Random(seed)
    out = {}
    for x, y in DIRS:
        q = [r for r in pairs if r["dir"] == f"{x}->{y}"]
        if not q:
            continue
        d = [r["B_ok"] - r["A_ok"] for r in q]
        bs = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(nboot))
        b = sum(r["A_ok"] and not r["B_ok"] for r in q); c = sum(r["B_ok"] and not r["A_ok"] for r in q)
        out[f"{x}->{y}"] = dict(n=len(q), acc_A=sum(r["A_ok"] for r in q) / len(q), acc_B=sum(r["B_ok"] for r in q) / len(q),
                                change_pts=100 * sum(d) / len(d),
                                ci_pts=[100 * bs[int(0.025 * nboot)], 100 * bs[int(0.975 * nboot) - 1]],
                                A_right_B_wrong=b, A_wrong_B_right=c, mcnemar_p=mcnemar_exact_p(b, c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--per_level", type=int, default=500); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default=str(CKPT), help="Coconut-stack checkpoint (default: SIM-Coconut)")
    ap.add_argument("--data", default=str(TEST), help="RuleChain test items (L <= 8)")
    ap.add_argument("--out", required=True, help="results folder")
    a = ap.parse_args()
    per_level = 5 if a.smoke else a.per_level
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)

    tok, model, emb, sid = load_coconut("openai-community/gpt2", a.ckpt, a.device)
    eos, dev = tok.eos_token_id, a.device

    @torch.no_grad()
    def answer(q):
        ids, attn = encode_question(tok, sid, q, K, dev)
        _, ie, kv, ncr = run_passes(model, emb, ids, attn, dev, K, latent_token_id=sid["latent"])
        return extract_answer_after_delimiter(finish_and_decode(model, emb, tok, ie, kv, ncr, attn, dev, 16, eos))

    rows = [r for r in json.loads(Path(a.data).read_text()) if int(r["level"]) in LEVELS]
    by = defaultdict(list)
    for r in rows:
        by[int(r["level"])].append(r)

    pairs, skipped, t0, nruns = [], defaultdict(int), time.time(), 0
    for L in LEVELS:
        items = by[L][:]; random.Random(a.seed * 1000 + L).shuffle(items)
        erng = random.Random(a.seed * 1000 + L + 500)
        for A in items[:per_level]:
            c = parse_chain_question(A["question"])
            a_ans = answer(A["question"]); nruns += 1
            a_ok = str(a_ans).strip() == str(A["answer"]).strip()
            for x, y in DIRS:
                s = swap(c, x, y, erng)
                if s is None:
                    skipped[f"L{L} {x}->{y}"] += 1; continue
                qb, ab, p = s
                b_ans = answer(qb); nruns += 1
                pairs.append(dict(id=A["id"], L=L, pos=p, dir=f"{x}->{y}", A_q=A["question"], A_gold=str(A["answer"]),
                                  A_pred=a_ans, A_ok=int(a_ok), B_q=qb, B_gold=ab, B_pred=b_ans,
                                  B_ok=int(str(b_ans).strip() == ab)))
        print(f"L{L} done, {len(pairs)} pairs, {nruns} runs, {time.time() - t0:.0f}s", flush=True)

    summary = dict(model=a.ckpt, test=a.data, levels=list(LEVELS), per_level=per_level, seed=a.seed, runs=nruns,
                   seconds=round(time.time() - t0), skipped=dict(skipped), all_levels=summarize(pairs),
                   by_level={L: summarize([r for r in pairs if r["L"] == L]) for L in LEVELS})
    (out_dir / "pairs.json").write_text(json.dumps(pairs, indent=0))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\n{'dir':6} {'n':>5} {'acc A':>6} {'acc B':>6} {'change':>7}  95% CI          p")
    for k, v in summary["all_levels"].items():
        print(f"{k:6} {v['n']:5d} {v['acc_A']:6.3f} {v['acc_B']:6.3f} {v['change_pts']:+7.1f}  "
              f"[{v['ci_pts'][0]:+5.1f}, {v['ci_pts'][1]:+5.1f}]  {v['mcnemar_p']:.2g}")


if __name__ == "__main__":
    main()
