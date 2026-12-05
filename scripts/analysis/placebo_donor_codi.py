#!/usr/bin/env python3
"""Placebo-donor negative control for the hop count, on the RuleChain CODI checkpoints (gated / sim / startlast / relay; paper
Appendix E, Table tab:placebo). Plan and pass rule: docs/preregistration.md, "Validity tests".

Same test as placebo_donor.py (SIM-Coconut); only the model calls differ. The model is driven exactly as hops.py does it:
adapters.RuleChainCODI's begin / latent / finish, with nat_run's feed of K = 6 latent input vectors. Batch 1, fp32.
Data: the model's own valid split (as the paper's CODI hop counts), L2-L6. Start-last questions are converted to start-first to
build the twin, then back; the token-length check uses the form the model reads. pairs.json also keeps the logits of the 100
number tokens at every refresh (field `logits`).

  $P scripts/analysis/placebo_donor_codi.py --key sim --ckpt <checkpoint-* dir> --data <synthetic_data_... dir> --out <dir> [--multi] [--smoke]
  $P scripts/analysis/placebo_donor_codi.py --key sim --ckpt ... --data ... --out ... --acc_only      # clean accuracy by level (gate)

Run with the CODI venv ($P = ../codi/.venv/bin/python; docs/reproduce.md, section 2).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True, choices=["gated", "sim", "simsf", "startlast", "relay", "stab"])
ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda"); ap.add_argument("--multi", action="store_true"); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--acc_only", action="store_true"); ap.add_argument("--per_level", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
a.ckpt, a.data, a.out = (os.path.abspath(x) for x in (a.ckpt, a.data, a.out))  # harness chdirs into codi/

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch  # noqa: E402
import adapters  # noqa: E402
from latentreasoning.tasks.synthetic_v2 import RuleChain, chain_accepted, parse_chain_question, render_chain, run_chain  # noqa: E402

torch.use_deterministic_algorithms(True)
K = 6
LEVELS = range(2, 7)
START_LAST = a.key in ("gated", "sim", "startlast")
SF = re.compile(r"^(Start with \d+\.) (Rule 1: .*) (What is the final number\?)$")
SL = re.compile(r"^(Rule 1: .*) (Start with \d+\.) (What is the final number\?)$")


def to_last(q):  # make_rulechain_startlast.start_last
    m = SF.match(q.strip()); assert m, q[:80]
    return f"{m.group(2)} {m.group(1)} {m.group(3)}"


def to_first(q):
    m = SL.match(q.strip()); assert m, q[:80]
    return f"{m.group(2)} {m.group(1)} {m.group(3)}"


form = to_last if START_LAST else (lambda q: q)        # start-first text -> the text the model reads
first = to_first if START_LAST else (lambda q: q)      # data text -> start-first text


# ---------------------------------------------------------------- model (adapters.RuleChainCODI with an explicit checkpoint path)
class CODI(adapters.RuleChainCODI):
    def __init__(self, path, gate, device):
        import harness  # noqa: chdirs into the CODI checkout
        from src.model import RuleGate
        from eval_codi import PadInvariant, question_position_ids
        self.h, self.RuleGate, self.PadInvariant, self.qpos = harness, RuleGate, PadInvariant, question_position_ids
        self.m, self.tok, _ = harness.load(path, self.n_latents, device); self.m.eval()
        self.dev = device; self.gate = gate; self.body = harness.body_of(self.m)
        self.dec = torch.tensor([self.m.eot_id] + self.tok.encode("The answer is:"), device=device)
        self.num = {self.tok.encode(f"The answer is: {n}")[-1]: n for n in range(100)}; assert len(self.num) == 100
        self.ids = torch.tensor(sorted(self.num, key=self.num.get), device=device)  # column n = token of number n

    def finish(self, ctx, past, hide=()):  # adapters.RuleChainCODI.finish, plus self.last = number-token logits
        pi = ctx["pi"]
        if self.gate: pi.mask[:, :ctx["W"]] = ctx["g"].answer()
        for s in hide: pi.mask[:, ctx["W"] + s] = 0
        emb = self.m.get_embd(self.m.codi, self.m.model_name)(self.dec)[None].expand(ctx["B"], -1, -1)
        o = self.body(inputs_embeds=emb, use_cache=True, past_key_values=past, **pi.next(emb.size(1)))
        lg = self.m.codi.get_base_model().lm_head(o.last_hidden_state[:, -1, :])[:, :50257]
        self.last = lg[:, self.ids].float().cpu()
        return [self.num.get(x, -999) for x in lg.argmax(-1).tolist()]


@torch.no_grad()
def nat_run(ad, rows, feed=None):  # hops.py, verbatim
    ctx, past, z = ad.begin(rows)
    nat = [z]
    for s in range(ad.n_latents):
        zin = feed[s].to(device=z.device, dtype=z.dtype) if feed is not None else z
        past, z = ad.latent(ctx, past, zin, s)
        nat.append(z)
    return ad.finish(ctx, past), [x.detach() for x in nat]


ad = CODI(a.ckpt, a.key == "gated", a.device)
tok = ad.tok


def run(q, feed=None):
    """q = the text the model reads. -> (int answer, the K latent inputs this run produced: nat[0..K-1])."""
    ans, nat = nat_run(ad, [dict(question=q)], feed)
    return ans[0], nat[:K]


rows = [r for r in json.load(open(Path(a.data) / "depth2/valid.json")) if int(r["level"]) in LEVELS]
by = defaultdict(list)
for r in rows: by[int(r["level"])].append(r)
out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)

if a.acc_only:
    acc = {L: sum(run(r["question"])[0] == int(r["answer"]) for r in by[L]) / len(by[L]) for L in LEVELS}
    print("clean acc by level", {L: round(v, 4) for L, v in acc.items()}, flush=True)
    (out_dir / "clean_acc.json").write_text(json.dumps(dict(key=a.key, ckpt=a.ckpt, acc=acc), indent=1))
    sys.exit()


# ---------------------------------------------------------------- twin builder (placebo_donor.py, token length on the model's form)
def untaken(rule, s):
    if rule.kind == "P": return "a" if s % 2 == 0 else None
    if rule.kind == "T": return "a" if s >= rule.t else "b"
    return "b" if s < rule.t else None


def field_range(rule, f):
    if rule.kind == "P": return 1, 25
    if rule.kind == "T": return (1, min(20, 100 - rule.t)) if f == "a" else (1, min(20, rule.t))
    return 1, rule.t


def new_values(r, f, rng):
    old = getattr(r, f); lo, hi = field_range(r, f)
    v = [x for x in range(lo, hi + 1) if x != old and len(str(x)) == len(str(old))]
    rng.shuffle(v)
    return v


def ntoks(q_first): return len(tok.encode(form(q_first)))


def make_twin(row, rng, multi=False):
    qf = first(row["question"]); c = parse_chain_question(qf)
    assert form(qf) == row["question"].strip(), row["id"]
    vals = [c.x0] + [w[3] for w in run_chain(c.x0, c.rules)]
    elig = [(i, f) for i, r in enumerate(c.rules) if (f := untaken(r, vals[i]))]
    rng.shuffle(elig)
    n0 = ntoks(qf)
    if multi:
        elig.sort()
        choices = [new_values(c.rules[i], f, rng) for i, f in elig]
        if not elig or not all(choices): return None
        for _ in range(50):
            rules = list(c.rules); new = [rng.choice(v) for v in choices]
            for (i, f), v in zip(elig, new): rules[i] = replace(rules[i], **{f: v})
            cc = RuleChain(c.x0, tuple(rules)); rc = render_chain(cc)
            if ntoks(rc["question"]) != n0 or not chain_accepted(cc, random.Random(0)): continue
            return dict(question=form(rc["question"]), steps=rc["steps"], answer=rc["answer"], rule=[i + 1 for i, _ in elig],
                        kind="".join(c.rules[i].kind for i, _ in elig), field=[f for _, f in elig],
                        old=[getattr(c.rules[i], f) for i, f in elig], new=new, s=len(c.rules) - elig[0][0], n_edits=len(elig))
        return None
    for i, f in elig:
        r = c.rules[i]; old = getattr(r, f); lo, hi = field_range(r, f)
        cand = [v for v in range(lo, hi + 1) if v != old and len(str(v)) == len(str(old))]
        rng.shuffle(cand)
        for v in cand:
            rules = list(c.rules); rules[i] = replace(r, **{f: v}); cc = RuleChain(c.x0, tuple(rules)); rc = render_chain(cc)
            if ntoks(rc["question"]) != n0 or not chain_accepted(cc, random.Random(0)): continue
            return dict(question=form(rc["question"]), steps=rc["steps"], answer=rc["answer"], rule=i + 1, kind=r.kind, field=f,
                        old=old, new=v, s=len(c.rules) - i, n_edits=1)
    return None


def check0(B, C):
    cc = parse_chain_question(first(C["question"]))
    return (C["steps"] == B["steps"] and C["answer"] == str(B["answer"]) and C["question"] != B["question"]
            and len(tok.encode(C["question"])) == len(tok.encode(B["question"])) and chain_accepted(cc, random.Random(0)))


def wilson(x, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = x / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round((c - h) / d, 4), round((c + h) / d, 4)


# ---------------------------------------------------------------- main loop (placebo_donor.py)
per_level = 2 if a.smoke else a.per_level
rng = random.Random(a.seed); P = []; stats = defaultdict(int); t0 = time.time()
for L in LEVELS:
    cand = by[L][:]; rng.shuffle(cand); kept = 0
    for B in cand:
        if kept >= per_level: break
        C = make_twin(B, rng, a.multi)
        if C is None: stats["no_twin"] += 1; continue
        c0 = check0(B, C); stats["check0_fail"] += not c0
        assert c0, f"check 0 failed: {B['id']}"
        gold = int(B["answer"])
        aB, zB = run(B["question"]); aC, zC = run(C["question"])
        # check 1: own latents written back reproduce the run exactly (B and C)
        aB1, zB1 = run(B["question"], zB); aC1, zC1 = run(C["question"], zC)
        dz = max(max((x - y).abs().max().item() for x, y in zip(zB, zB1)), max((x - y).abs().max().item() for x, y in zip(zC, zC1)))
        c1 = aB1 == aB and aC1 == aC and dz == 0.0
        stats["check1_fail"] += not c1
        assert c1, f"check 1 failed on {B['id']}: dz={dz} {aB}/{aB1} {aC}/{aC1}"
        rec = dict(id=B["id"], level=L, B=B["question"], C=C["question"], gold=str(gold),
                   **{k: C[k] for k in ("rule", "kind", "field", "old", "new", "s", "n_edits")}, aB=str(aB), aC=str(aC))
        if aB != gold or aC != gold:
            stats["unqualified"] += 1
            stats["natural_C_differs_from_B"] += aB == gold and aC != aB
            rec["qualified"] = False; P.append(rec); continue
        # check 2: placebo swap and refresh
        feed = zB; A = []; LG = []
        for n in range(K + 1):
            an, zn = run(C["question"], feed); A.append(an); LG.append([round(x, 4) for x in ad.last[0].tolist()]); feed = zn
        assert A[K] == aC, f"M_K did not reproduce C's run on {B['id']}"
        hops = next(n for n in range(K + 1) if all(x == aC for x in A[n:]))
        # power check: latents of an unrelated same-level item with a different answer should move C's answer
        D = rng.choice([r for r in by[L] if r["answer"] != B["answer"] and r["id"] != B["id"]])
        aCD = run(C["question"], run(D["question"])[1])[0]
        rec.update(qualified=True, A=[str(x) for x in A], logits=LG, drift=A[0] != aC, placebo_hops=hops, power_id=D["id"], power_drift=aCD != aC)
        P.append(rec); kept += 1
    print(f"L{L}: {kept} qualified pairs of {len(cand)} items ({time.time() - t0:.0f}s)", flush=True)

Q = [p for p in P if p["qualified"]]


def agg(sub):
    n = len(sub); d = sum(p["drift"] for p in sub); h = [p["placebo_hops"] for p in sub]; w = sum(p["power_drift"] for p in sub)
    return dict(n=n, drift=d, drift_rate=round(d / n, 4) if n else None, drift_ci=wilson(d, n),
                power_drift_rate=round(w / n, 4) if n else None,
                mean_placebo_hops=round(sum(h) / n, 4) if n else None, nonzero_hops=sum(x > 0 for x in h))


summary = dict(model=a.key, ckpt=a.ckpt, data=str(Path(a.data) / "depth2/valid.json"), seed=a.seed, multi=a.multi, stats=dict(stats),
               all=agg(Q), by_level={L: agg([p for p in Q if p["level"] == L]) for L in LEVELS},
               by_s={s: agg([p for p in Q if p["s"] == s]) for s in sorted({p["s"] for p in Q})},
               by_kind={} if a.multi else {k: agg([p for p in Q if p["kind"] == k]) for k in sorted({p["kind"] for p in Q})},
               by_n_edits={k: agg([p for p in Q if p["n_edits"] == k]) for k in sorted({p["n_edits"] for p in Q})},
               nonzero_pairs=[dict(id=p["id"], A=p["A"], gold=p["gold"]) for p in Q if p["placebo_hops"] > 0],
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


md = (f"# Placebo-donor results: {a.key}{' (multi)' if a.multi else ''}\n\nStats: {dict(stats)}\n\n" + table("All", {"all": summary["all"]})
      + "\n" + table("By level", summary["by_level"]) + "\n" + table("By s", summary["by_s"])
      + "\n" + table("By number of edited constants", summary["by_n_edits"]) + ("" if a.multi else "\n" + table("By rule type", summary["by_kind"])))
(out_dir / "tables.md").write_text(md)
print(md)
