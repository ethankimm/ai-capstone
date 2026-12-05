#!/usr/bin/env python3
"""RuleChain data statistics for Appendix B of the paper. No model; reads the canonical splits and re-runs the generator's filters.

  python3 scripts/rulechain_stats.py [<data dir>] [<out dir>]
      default data: $LRM_WORKSPACE/synthetic_data_v2/depth2 (docs/reproduce.md); default out: paper/figures

Writes
  fig_rule_mix.png                       share of each rule type by chain length, test split (fig:rule-mix)
  fig_rulechain_answer_distribution.pdf  final-answer distribution, train and test pooled over L = 1-12
                                         (fig:rulechain-answer-distribution)
and prints the numbers the appendix quotes: the rule mix per L, how many distinct answers each split has, and, from fresh
samples of the generator, the share of sampled chains that each filter rejects by the rule types they contain.
"""
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import latentreasoning.tasks.synthetic_v2 as G  # noqa: E402

data = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get('LRM_WORKSPACE', REPO.parent)) / 'synthetic_data_v2/depth2'
out = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / 'paper/figures'
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
KIND = {'P': 'parity', 'T': 'threshold', 'D': 'double'}
COL = {'P': '#2a78d6', 'T': '#eb6834', 'D': '#1baf7a'}
load = lambda s: json.load(open(data / f'{s}.json'))
train, test = load('train'), load('test')

# ---- rule mix by chain length (test split)
mix = defaultdict(Counter)
for r in test:
    for rule in G.parse_chain_question(r['question']).rules: mix[int(r['level'])][rule.kind] += 1
Ls = sorted(mix)
print('rule mix (share of rules), test split:')
for L in Ls:
    n = sum(mix[L].values()); print(f'  L {L:2d}: ' + '  '.join(f'{KIND[k]} {mix[L][k] / n:.3f}' for k in 'PTD'))
fig, ax = plt.subplots(figsize=(5.2, 2.6))
for k in 'PTD':
    ax.plot(Ls, [mix[L][k] / sum(mix[L].values()) for L in Ls], marker='o', ms=3.5, color=COL[k], label=KIND[k])
ax.axhline(1 / 3, color='#8a8984', ls='--', lw=.8)
ax.set_xticks(Ls); ax.set_xlabel('rules in the chain (L)'); ax.set_ylabel('share of rules'); ax.set_ylim(.15, .55)
ax.legend(frameon=False, ncol=3, loc='upper right'); fig.tight_layout(); fig.savefig(out / 'fig_rule_mix.png', dpi=200); plt.close(fig)

# ---- answer distribution
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.3), sharey=True)
for ax, (name, rows), pl in zip(axs, (('Training split', train), ('Test split', test)), 'ab'):
    c = Counter(int(r['answer']) for r in rows); n = len(rows)
    print(f'{name}: n = {n}, distinct answers {len(c)} of 100, most common {c.most_common(1)[0]} ({c.most_common(1)[0][1] / n:.3f})')
    ax.bar(range(100), [c[a] / n * 100 for a in range(100)], width=1, color='#2a78d6')
    ax.axhline(1, color='#0b0b0b', ls='--', lw=.8)
    ax.set_title(f'({pl}) {name} (n = {n:,})', fontsize=8, loc='left'); ax.set_xlabel('final answer')
axs[0].set_ylabel('share of items (%)'); fig.tight_layout(); fig.savefig(out / 'fig_rulechain_answer_distribution.pdf'); plt.close(fig)

# ---- filter rejections on fresh generator samples (the generator's own sampler and filters, seed 0)
rng = random.Random(0); N = 40000
print(f'filters on {N} fresh samples per L (share of chains that contain a rule type and that a filter rejects):')
for L in (1, 2, 3, 6, 12):
    seen, rng_rej, ord_seen, ord_rej = Counter(), Counter(), Counter(), Counter()
    for _ in range(N):
        c = G.RuleChain(rng.randint(1, G.VALUE_MAX), tuple(G.sample_rule(rng) for _ in range(L)))
        kinds = {r.kind for r in c.rules}; walk = G.run_chain(c.x0, c.rules)
        for k in kinds: seen[k] += 1
        if walk is None:
            for k in kinds: rng_rej[k] += 1
            continue
        if walk[-1][3] == c.x0 or L < 2: continue
        rej = any(tuple(p) != c.rules and G._final(c.x0, p) == walk[-1][3]
                  for p in (rng.sample(c.rules, L) for _ in range(G.ORDER_BINDING_PERMS)))
        for k in kinds:
            ord_seen[k] += 1; ord_rej[k] += rej
    print(f'  L {L:2d}: value leaves 0-99 ' + ' '.join(f'{k} {rng_rej[k] / seen[k]:.2f}' for k in 'PTD') +
          ('  | order filter ' + ' '.join(f'{k} {ord_rej[k] / ord_seen[k]:.2f}' for k in 'PTD') if L >= 2 else ''))
print('wrote', out / 'fig_rule_mix.png', 'and', out / 'fig_rulechain_answer_distribution.pdf')
