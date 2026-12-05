#!/usr/bin/env python3
"""Placebo-donor negative control for the hop count on our RuleChain SIM-Coconut (paper Appendix E, Table tab:placebo).
Plan and pass rule: docs/preregistration.md, "Validity tests". The CODI models use placebo_donor_codi.py.

B = a RuleChain test item. C = B with one constant changed on a branch B's walk never takes, so B and C have the same value at
every step and the same answer. We run C's question with B's latents (M_0) and refresh as the hop count does (M_n = C's question
with the latents M_{n-1} produced). Drift at M_0, or a placebo hop count above 0, is a false positive of the swap itself.
(The paper calls the two questions A and B: the script's B is the paper's A, and the script's C is the paper's B.)

  python scripts/analysis/placebo_donor.py --out <dir> [--multi] [--smoke] [--device mps] [--ckpt <dir>] [--data <test.json>]

Run with the Coconut-stack environment (the one scripts/eval_synthetic_coconut.py uses). Defaults: the SIM-Coconut checkpoint
<RULECHAIN_CKPTS>/pilot_k8_simcot_c1m6/checkpoint_26 (docs/models.md) and <workspace>/synthetic_data_v2/depth2_k8/test.json
(docs/reproduce.md, 'Workspace layout'). --multi changes every untaken-branch constant at once.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("LRM_WORKSPACE", REPO.parent))  # workspace folder (docs/reproduce.md)
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
from coconut_common import (encode_question, extract_answer_after_delimiter, finish_and_decode,  # noqa: E402
                            load_coconut, run_passes)
from latentreasoning.tasks.synthetic_v2 import (RuleChain, chain_accepted, parse_chain_question,  # noqa: E402
                                                render_chain, run_chain)

CKPT = Path(os.environ.get("RULECHAIN_CKPTS", REPO / "rulechain-checkpoints")) / "pilot_k8_simcot_c1m6/checkpoint_26"
TEST = BASE / "synthetic_data_v2/depth2_k8/test.json"
K = 6
LEVELS = range(2, 7)


# ---------------------------------------------------------------- twin builder (no model)
def untaken(rule, s):
    """Field name of the constant on the branch the rule does not take at value s, or None."""
    if rule.kind == "P":
        return "a" if s % 2 == 0 else None
    if rule.kind == "T":
        return "a" if s >= rule.t else "b"
    return "b" if s < rule.t else None


def field_range(rule, f):
    """The generator's range for that constant (synthetic_v2.sample_rule)."""
    if rule.kind == "P":
        return 1, 25
    if rule.kind == "T":
        return (1, min(20, 100 - rule.t)) if f == "a" else (1, min(20, rule.t))
    return 1, rule.t


def new_values(r, f, rng):
    """Other values for constant f of rule r: the generator's range, same digit count, shuffled."""
    old = getattr(r, f); lo, hi = field_range(r, f)
    v = [x for x in range(lo, hi + 1) if x != old and len(str(x)) == len(str(old))]
    rng.shuffle(v)
    return v


def make_twin(row, rng, tok, multi=False):
    """-> dict(C question, rule index, field, old, new) or None. C keeps B's walk, passes the generator's filters and has B's token
    length. multi: change every untaken-branch constant at once (rule/field/old/new become lists, s = farthest edit)."""
    c = parse_chain_question(row["question"])
    vals = [c.x0] + [w[3] for w in run_chain(c.x0, c.rules)]
    elig = [(i, f) for i, r in enumerate(c.rules) if (f := untaken(r, vals[i]))]
    rng.shuffle(elig)
    ntok = len(tok.encode(row["question"]))
    if multi:
        elig.sort()
        choices = [new_values(c.rules[i], f, rng) for i, f in elig]
        if not elig or not all(choices): return None
        for _ in range(50):
            rules = list(c.rules); new = [rng.choice(v) for v in choices]
            for (i, f), v in zip(elig, new): rules[i] = replace(rules[i], **{f: v})
            cc = RuleChain(c.x0, tuple(rules)); rc = render_chain(cc)
            if len(tok.encode(rc["question"])) != ntok or not chain_accepted(cc, random.Random(0)):
                continue
            return dict(question=rc["question"], steps=rc["steps"], answer=rc["answer"], rule=[i + 1 for i, _ in elig],
                        kind="".join(c.rules[i].kind for i, _ in elig), field=[f for _, f in elig],
                        old=[getattr(c.rules[i], f) for i, f in elig], new=new, s=len(c.rules) - elig[0][0], n_edits=len(elig))
        return None
    for i, f in elig:
        r = c.rules[i]; old = getattr(r, f); lo, hi = field_range(r, f)
        cand = [v for v in range(lo, hi + 1) if v != old and len(str(v)) == len(str(old))]
        rng.shuffle(cand)
        for v in cand:
            rules = list(c.rules); rules[i] = replace(r, **{f: v}); cc = RuleChain(c.x0, tuple(rules))
            rc = render_chain(cc)
            if len(tok.encode(rc["question"])) != ntok or not chain_accepted(cc, random.Random(0)):
                continue
            return dict(question=rc["question"], steps=rc["steps"], answer=rc["answer"], rule=i + 1, kind=r.kind, field=f,
                        old=old, new=v, s=len(c.rules) - i, n_edits=1)
    return None


def check0(B, C, tok):
    """C is a true twin: same steps, same answer, same token length, passes the filters."""
    cc = parse_chain_question(C["question"])
    return (C["steps"] == B["steps"] and C["answer"] == str(B["answer"]) and C["question"] != B["question"]
            and len(tok.encode(C["question"])) == len(tok.encode(B["question"])) and chain_accepted(cc, random.Random(0)))


# ---------------------------------------------------------------- model runs
def wilson(x, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = x / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round((c - h) / d, 4), round((c + h) / d, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--multi", action="store_true", help="change every untaken-branch constant, not one")
    ap.add_argument("--per_level", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default=str(CKPT)); ap.add_argument("--data", default=str(TEST)); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    per_level = 2 if a.smoke else a.per_level
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)

    tok, model, emb, sid = load_coconut("openai-community/gpt2", a.ckpt, a.device)
    eos, dev = tok.eos_token_id, a.device

    @torch.no_grad()
    def run(q, feed=None):
        """-> (answer string, raw text, natural latents [K tensors]). feed = K vectors spliced into the K latent slots."""
        ids, attn = encode_question(tok, sid, q, K, dev)
        override = {p: feed[p] for p in range(K)} if feed is not None else None
        recs, ie, kv, ncr = run_passes(model, emb, ids, attn, dev, K, override_at_pass=override, latent_token_id=sid["latent"])
        text = finish_and_decode(model, emb, tok, ie, kv, ncr, attn, dev, 16, eos)
        return extract_answer_after_delimiter(text), text, [r["live_hidden"] for r in recs]

    rows = json.loads(Path(a.data).read_text())
    by = defaultdict(list)
    for r in rows:
        if int(r["level"]) in LEVELS: by[int(r["level"])].append(r)

    rng = random.Random(a.seed); P = []; stats = defaultdict(int); t0 = time.time()
    for L in LEVELS:
        cand = by[L][:]; rng.shuffle(cand); kept = 0
        for B in cand:
            if kept >= per_level: break
            C = make_twin(B, rng, tok, a.multi)
            if C is None: stats["no_twin"] += 1; continue
            c0 = check0(B, C, tok); stats["check0_fail"] += not c0
            assert c0, f"check 0 failed: {B['id']}"
            aB, tB, zB = run(B["question"]); aC, tC, zC = run(C["question"])
            # check 1: own latents written back reproduce the run exactly (B and C)
            aB1, tB1, zB1 = run(B["question"], zB); aC1, tC1, zC1 = run(C["question"], zC)
            dz = max(max((x - y).abs().max().item() for x, y in zip(zB, zB1)), max((x - y).abs().max().item() for x, y in zip(zC, zC1)))
            c1 = tB1 == tB and tC1 == tC and dz == 0.0
            stats["check1_fail"] += not c1
            assert c1, f"check 1 failed on {B['id']}: dz={dz} {tB!r}/{tB1!r} {tC!r}/{tC1!r}"
            rec = dict(id=B["id"], level=L, B=B["question"], C=C["question"], gold=str(B["answer"]),
                       **{k: C[k] for k in ("rule", "kind", "field", "old", "new", "s", "n_edits")}, aB=aB, aC=aC)
            if aB != str(B["answer"]) or aC != str(B["answer"]):
                stats["unqualified"] += 1
                stats["natural_C_differs_from_B"] += aB == str(B["answer"]) and aC != aB
                rec["qualified"] = False; P.append(rec); continue
            # check 2: placebo swap and refresh
            feed = zB; A = []
            for n in range(K + 1):
                an, tn, zn = run(C["question"], feed); A.append(an); feed = zn
            assert A[K] == aC, f"M_K did not reproduce C's run on {B['id']}"
            hops = next(n for n in range(K + 1) if all(x == aC for x in A[n:]))
            # power check: latents of an unrelated same-level item with a different answer should move C's answer
            D = rng.choice([r for r in by[L] if r["answer"] != B["answer"] and r["id"] != B["id"]])
            aCD = run(C["question"], run(D["question"])[2])[0]
            rec.update(qualified=True, A=A, drift=A[0] != aC, placebo_hops=hops, power_id=D["id"], power_drift=aCD != aC)
            P.append(rec); kept += 1
        print(f"L{L}: {kept} qualified pairs ({time.time() - t0:.0f}s)", flush=True)

    Q = [p for p in P if p["qualified"]]

    def agg(sub):
        n = len(sub); d = sum(p["drift"] for p in sub); h = [p["placebo_hops"] for p in sub]; w = sum(p["power_drift"] for p in sub)
        return dict(n=n, drift=d, drift_rate=round(d / n, 4) if n else None, drift_ci=wilson(d, n),
                    power_drift_rate=round(w / n, 4) if n else None,
                    mean_placebo_hops=round(sum(h) / n, 4) if n else None, nonzero_hops=sum(x > 0 for x in h))

    summary = dict(model=a.ckpt, data=a.data, seed=a.seed, stats=dict(stats), all=agg(Q),
                   by_level={L: agg([p for p in Q if p["level"] == L]) for L in LEVELS},
                   by_s={s: agg([p for p in Q if p["s"] == s]) for s in sorted({p["s"] for p in Q})},
                   by_kind={} if a.multi else {k: agg([p for p in Q if p["kind"] == k]) for k in sorted({p["kind"] for p in Q})},
                   by_n_edits={k: agg([p for p in Q if p["n_edits"] == k]) for k in sorted({p["n_edits"] for p in Q})},
                   elapsed_sec=round(time.time() - t0))
    (out_dir / "pairs.json").write_text(json.dumps(P, indent=1))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))

    def table(title, d):
        lines = [f"### {title}", "", "| group | n | drift | drift 95% CI | mean placebo hops | pairs with hops > 0 | power check drift |",
                 "|---|---|---|---|---|---|---|"]
        for k, v in d.items():
            lines.append(f"| {k} | {v['n']} | {v['drift_rate']} | {v['drift_ci'][0]}–{v['drift_ci'][1]} | {v['mean_placebo_hops']} "
                         f"| {v['nonzero_hops']} | {v['power_drift_rate']} |")
        return "\n".join(lines) + "\n"
    md = (f"# Placebo-donor results\n\nStats: {dict(stats)}\n\n" + table("All", {"all": summary["all"]})
          + "\n" + table("By level", summary["by_level"]) + "\n" + table("By s (rules from the farthest edit to answer)", summary["by_s"])
          + "\n" + table("By number of edited constants", summary["by_n_edits"])
          + ("" if a.multi else "\n" + table("By rule type", summary["by_kind"])))
    (out_dir / "tables.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
