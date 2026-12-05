#!/usr/bin/env python3
"""Shortcut baselines on RuleChain (paper Table tab:baselines). No model; reads the generated canonical splits.

  python3 scripts/shortcut_baselines.py [<data dir>]     (default: $LRM_WORKSPACE/synthetic_data_v2/depth2, docs/reproduce.md)

  best constant guess   share of test items whose answer is that level's most frequent test answer
                        (the generator also writes it to stats.json as best_constant_guess)
  last 6 rules          a solver that sees only the last six rules: it weights every value that can enter rule L-5 by how
                        often that value enters rule L-5 in the training split (same L), runs the six rules on each, and
                        answers the most likely final value (L >= 7; for L <= 6 it would see every rule)
  sensitivity (L = 12)  mean number of rules, counted back from the last one, at which shifting the running value by
                        -2, -1, +1 or +2 changes the final answer for most valid shifts (the generator's nudge_depth;
                        stats.json nudge_depth_mean)
Expected output (generator 2.0.0, seed 5980): constant .026-.040; last 6 rules .054-.064 except .092 at L = 11; 11.93 of 12.
"""
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from latentreasoning.tasks.synthetic_v2 import nudge_depth, parse_chain_question, run_chain  # noqa: E402

data = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get('LRM_WORKSPACE', REPO.parent)) / 'synthetic_data_v2/depth2'


def split(name):
    by = defaultdict(list)
    for r in json.load(open(data / f'{name}.json')):
        by[int(r['level'])].append((parse_chain_question(r['question']), int(r['answer'])))
    return by


test, train = split('test'), split('train')
print(' L    n   best constant   last 6 rules   sensitivity')
for L in sorted(test):
    items = test[L]
    const = Counter(a for _, a in items).most_common(1)[0][1] / len(items)
    last6 = sens = ''
    if L >= 7:
        prior = Counter()   # training distribution of the value entering rule L-5
        for c, _ in train[L]:
            prior[([c.x0] + [w[3] for w in run_chain(c.x0, c.rules)])[L - 6]] += 1
        hits = 0
        for c, a in items:
            out = Counter()
            for x, n in prior.items():
                w = run_chain(x, c.rules[-6:])
                if w: out[w[-1][3]] += n
            hits += out.most_common(1)[0][0] == a
        last6 = f'{hits / len(items):.3f}'
    if L == 12:
        sens = f'{sum(nudge_depth(c) for c, _ in items) / len(items):.2f} of {L}'
    print(f'{L:>2} {len(items):>4}   {const:>9.3f}   {last6:>12}   {sens}')
