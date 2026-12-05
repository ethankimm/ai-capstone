"""Recompute the numbers quoted in the paper's text from saved outputs. No model is run.

  python3 scripts/figures/paper_numbers.py            (needs numpy + matplotlib, like paper_figures.py)

One line per claim: where it appears, what the paper says, the value recomputed here, and the file it comes from.
'ok' means the recomputed value rounds to the paper's value; 'CHECK' marks a claim the saved outputs do not support
exactly (docs/evidence.md discusses each one). Numbers that need the generated RuleChain data come from
scripts/shortcut_baselines.py and scripts/rulechain_stats.py; numbers that need the GSM8K test set are marked as such.
Inputs: artifacts/ (artifacts/README.md) and results/<run_id>/manifest.json (results/README.md).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))   # repo root, for latentreasoning
import paper_figures as PF  # noqa: E402  (shared loaders; importing it draws nothing)

ART, RES = PF.ART, PF.RES
load = PF.load
acc = {m: {int(k): v for k, v in PF.test_acc(m).items()} for m in PF.TEST_RECORD}
n_ok = n_check = 0


def show(where, claim, paper, value, ok, src):
    """ok: True / False, or None for a number the paper does not state (printed as 'info')."""
    global n_ok, n_check
    if ok is not None: n_ok += bool(ok); n_check += not ok
    tag = 'info ' if ok is None else 'ok   ' if ok else 'CHECK'
    print(f"{tag}  {where:<10} {claim:<62} paper {paper:<16} here {value:<22} {src}")


def r2(x): return f'{x:.2f}'


def same(paper, x, nd=2): return abs(x - paper) <= .5 * 10 ** -nd + 1e-9   # x rounds (half up) to the paper's value


def pairs(model, files=('t31', 't41')):
    out = []
    for t in files:
        f = ART / t / f'{model}.json'
        if f.exists(): out += load(f)['pairs']
    return [p for p in out if p['qualified']]


def start_hops(model, files=('t31', 't41')):
    by = defaultdict(list)
    for p in pairs(model, files):
        if p['edit'] == 'start': by[int(p['level'])].append(p['hops'])
    return {L: float(np.mean(v)) for L, v in sorted(by.items())}


TR = 'results/<test record>'
print('Section 4: Setup')
n_rules = 25 + 61 * 20 * 20 + sum(range(10, 51))
show('Sec 4', 'distinct rules (P: 25, T: 61 x 20 x 20, D: sum of t)', 'about 25,600', f'{n_rules:,}', abs(n_rules - 25600) < 100,
     'latentreasoning/tasks/synthetic_v2.py sample_rule')

print('\nSection 5.1: the hop count recovers a known number of crossings')
P = [p for p in load(ART / 't26/gated.json')['pairs'] if p['qualified'] and p['edit'] != 'start']
ex = sum(p['hops'] == int(p['s']) - 1 for p in P)
show('Sec 5.1', 'rule-gated rule edits with hop count = s - 1 (correct pairs)', 'all 1,304', f'{ex:,} of {len(P):,}',
     ex == len(P) == 1304, 'artifacts/t26/gated.json')
P = [p for p in pairs('gated', ('t31',)) if p['edit'] != 'start']
ex = sum(p['hops'] == int(p['s']) - 1 for p in P)
show('(all pairs)', 'same on every pair whose answers differ, L = 2-6', '(not stated)', f'{ex:,} of {len(P):,}', ex == len(P),
     'artifacts/t31/gated.json')
P = [p for p in pairs('gated', ('t41',)) if p['edit'] != 'start']
ex = sum(p['hops'] == int(p['s']) - 1 for p in P)
show('(L = 7)', 'same at L = 7 (rule 7 edits exact; the rest one crossing fewer)', '(not stated)', f'{ex:,} of {len(P):,}', None,
     'artifacts/t41/gated.json')
PLK = [k + m for k in ('startlast', 'relay', 'gated', 'sim', 'simcoconut') for m in ('', '_multi')]   # placebo runs (Appendix E)
PL = {k: load(ART / f'placebo/{k}/summary.json')['all'] for k in PLK}
z, n = sum(PL[k]['n'] - PL[k]['nonzero_hops'] for k in PLK), sum(PL[k]['n'] for k in PLK)
show('Sec 5.1', 'placebo pairs with hop count 0, five models x two versions', '2,999 of 3,000', f'{z:,} of {n:,}', (z, n) == (2999, 3000),
     'artifacts/placebo/*/summary.json')

print('\nSection 5.2: accuracy (test records, 500 items per L)')
for m, L, v in (('codi0_sl', 2, .98), ('codi0_sl', 3, .23), ('codi0_sf', 3, .86), ('codi0_sf', 5, .56)):
    show('Sec 5.2', f'{PF.NAME[m]} at L = {L}', f'{v:.2f}', r2(acc[m][L]), same(v, acc[m][L]), TR)
mn = min(min(acc[m][L] for L in range(1, 8)) for m in ('gated', 'sim'))
show('Sec 5.2', 'rule-gated CODI and SIM-CODI, lowest accuracy over L = 1-7', '.98 or more', f'{mn:.3f}', mn >= .975, TR)
v = [acc['codi0_sl'][L] for L in (5, 6)]
show('Sec 5.2', 'CODI-0 (start last) at L = 5-6', '.06-.08', f'{v[1]:.3f}-{v[0]:.3f}', same(.06, v[1]) and same(.08, v[0]), TR)
for L, pv in ((3, .24), (7, .02)):
    d = acc['startlast'][L] - acc['codi0_sl'][L]
    show('Sec 5.2', f'start-last CODI minus its CODI-0 at L = {L}', f'+{pv:.2f}', f'{d:+.3f}', same(pv, d), TR)
for m, pv in (('relay', .14), ('stab', .04)):
    d = max(acc[m][L] - acc['codi0_sf'][L] for L in range(2, 8))
    show('Sec 5.2', f'{PF.NAME[m]} minus CODI-0 (start first), max over L', f'at most {pv:.2f}', f'{d:+.3f}', same(pv, d), TR)
d1, d0 = acc['pause'][3] - acc['codi0_sl'][3], acc['startlast'][3] - acc['codi0_sl'][3]
show('Sec 5.2', 'gain over CODI-0 at L = 3: pause-token vs start-last CODI', '+.26 vs +.24', f'{d1:+.3f} vs {d0:+.3f}',
     same(.26, d1) and same(.24, d0), TR)
d = [acc['startlast'][L] - acc['pause'][L] for L in (4, 5, 6)]
show('Sec 5.2', 'start-last CODI minus pause-token model at L = 4-6', '.05-.14', '/'.join(f'{x:.3f}' for x in d),
     same(.05, min(d)) and same(.14, max(d)), TR)
d = {L: acc['startlast'][L] - acc['pause'][L - 1] for L in range(3, 8)}
show('Sec 5.2', 'start-last CODI at L minus pause-token model at L - 1, max', 'never > .01', f'{max(d.values()):+.3f} (L = {max(d, key=d.get)})',
     round(max(d.values()), 2) <= .01, TR)
for L, pv in ((3, .99), (4, .86)):
    show('Sec 5.2', f'relay at L = {L} vs CODI-0 (start first) at L = {L - 1}', f'{pv:.2f}', f'{acc["relay"][L]:.3f} vs {acc["codi0_sf"][L - 1]:.3f}',
         same(pv, acc['relay'][L]) and same(pv, acc['codi0_sf'][L - 1]), TR)
mx = max(acc['coconut'][L] for L in range(2, 8))
show('Sec 5.2', 'plain Coconut, best accuracy at L = 2-7', 'weak at every length', f'{mx:.3f}', mx < .3, TR)

print('\nSection 5.3: crossings when the start value is edited (every pair whose answers differ; t31 L2-6 + t41 L7)')
H = {m: start_hops(m) for m in ('startlast', 'relay', 'stab', 'gated', 'sim', 'simsf')}
v = [H[m][L] for m in ('startlast', 'relay') for L in range(2, 8)]
show('Sec 5.3', 'start-last and relay CODI, range over L = 2-7', '1.0-2.2', f'{min(v):.2f}-{max(v):.2f}', same(1.0, min(v), 1) and same(2.2, max(v), 1),
     'artifacts/t31, t41')
show('Sec 5.3', 'stabilized CODI, largest mean over L = 2-7', 'near zero', f'{max(H["stab"].values()):.2f}', max(H['stab'].values()) < .5, 'artifacts/t31, t41')
show('Sec 5.3', 'start-last CODI at L = 7: crossings and accuracy', '1.5 and .07', f'{H["startlast"][7]:.2f} and {acc["startlast"][7]:.3f}',
     same(1.5, H['startlast'][7], 1) and same(.07, acc['startlast'][7]), 'artifacts/t41/startlast.json, ' + TR)
g = [L - H['gated'][L] for L in range(2, 7)]
show('Sec 5.3', 'rule-gated CODI: L minus mean crossings, L = 2-6', 'about .2', f'{min(g):.2f}-{max(g):.2f}', all(abs(x - .2) <= .08 for x in g), 'artifacts/t31/gated.json')
g = [L - H['sim'][L] for L in range(2, 7)]
show('Sec 5.3', 'SIM-CODI: L minus mean crossings, L = 2-6', '.1 to 0', f'{min(g):.2f}-{max(g):.2f}', max(g) <= .1 + 1e-9, 'artifacts/t31/sim.json')
for m, target in (('gated', 1), ('sim', 0)):   # every edit position, L = 2-6; the schedule is s - 1 (gate) or s (SIM)
    w = [p for p in pairs(m, ('t31',)) if not (p['R_right'] and p['D_right'])]
    c = [p for p in pairs(m, ('t31',)) if p['R_right'] and p['D_right']]
    gap = lambda ps: np.mean([p['hops'] - int(p['s']) + target for p in ps])
    show('Sec 5.3', f'{PF.NAME[m]}: crossings minus schedule, wrong vs right pairs', 'same on wrong', f'{gap(w):+.2f} (n {len(w)}) vs {gap(c):+.2f}',
         abs(gap(w) - gap(c)) < .35, f'artifacts/t31/{m}.json')
sc = defaultdict(list)
for p in load(ART / 't37/hops.json')['pairs']:
    if p['qualified'] and p['edit'] == 'start': sc[int(p['level'])].append(p['hops'] - int(p['level']))
g = {L: float(np.mean(v)) for L, v in sorted(sc.items())}
show('Sec 5.3', 'SIM-Coconut: mean crossings minus L, L = 2-5 (six latents at L = 6)', 'about +.5', ' '.join(f'{x:+.2f}' for x in g.values()),
     all(.25 <= g[L] <= .75 for L in (2, 3, 4, 5)), 'artifacts/t37/hops.json')

print('\nSection 5.4: readability by refresh (linear probes, t29; first four d, as in Figure fig:readability)')
for m in ('gated', 'sim', 'simsf'):
    S = PF.rc_read_summary(m, 'rule' if m == 'gated' else None)
    ds = [d for d in sorted(S) if S[d]['n_own'] >= 25][:4]
    before = max(S[d]['B'][d - 1] for d in ds); after = min(S[d]['B'][d + 1] for d in ds)
    show('Sec 5.4', f'{PF.NAME[m]}{" (rule edits)" if m == "gated" else ""}: B readable at d-1 (max) / d+1 (min)', '<= .07 / 1.00',
         f'{before:.2f} / {after:.2f}', before <= .075 and after >= .995, f'artifacts/t26/rcread_{m}.json')
    at = [S2[d]['B'][d] for e in (('rule',) if m == 'gated' else ('rule', 'start')) for S2 in [PF.rc_read_summary(m, e)]
          for d in [d for d in sorted(S2) if S2[d]['n_own'] >= 25][:4]]
    show('Sec 5.4', f'{PF.NAME[m]}: share arriving exactly at d (by edit type, first four d)', '1.00' if m == 'gated' else '.64-.75',
         f'{min(at):.2f}-{max(at):.2f}', min(at) >= .995 if m == 'gated' else (same(.64, min(at)) and same(.75, max(at))) if m == 'sim' else None,
         f'artifacts/t26/rcread_{m}.json')
S = PF.rc_read_summary('gated', 'start')
at = [S[d]['B'][d] for d in sorted(S)][:4]
show('Sec 5.4', 'rule-gated CODI, start edits: share at d (most arrive at d+1)', 'most at d+1', f'{min(at):.2f}-{max(at):.2f} at d', max(at) < .5,
     'artifacts/t26/rcread_gated.json')
rows = [json.loads(x) for x in open(RES / '20261107-211610_codi_v2-l1to7w-startlast-gated-decoder-control/predictions.jsonl')]
rows = [r for r in rows if r['model'] == 'gated']
pr = np.mean([p == v for r in rows for p, v in zip(r['probe_z'], r['values'][1:-1])])
ln = np.mean([p == v for r in rows for p, v in zip(r['lens_z'], r['values'][1:-1])])
show('Sec 5.4', 'rule-gated CODI: v_j read from z_j, linear probe / logit lens (valid, L3-6)', '1.00 / 1.00', f'{pr:.3f} / {ln:.3f}',
     pr >= .995 and ln >= .995, 'results/20261107-211610_*/predictions.jsonl')
R = {int(k): v for k, v in load(ART / 't26/rcread_relay.json')['summary'].items()}
first = {d: next((r for r in range(7) if R[d]['B'][r] > .5), None) for d in R if R[d]['n_own'] >= 25}
show('Sec 5.4', 'relay CODI: first refresh with B readable, by d', 'refresh 1 for every d', str(first), set(first.values()) == {1},
     'artifacts/t26/rcread_relay.json')

print('\nSection 5.5: GSM8K (released checkpoints)')
G = load(ART / 'steps_per_pass/gsm8k_steps_per_pass.json')['codi']['start_of_path']
show('Sec 5.5', 'released CODI, correct pairs: crossings at serial depth 2 / 3', '1.07 / 1.94', f'{G["2"]["hops"]:.3f} / {G["3"]["hops"]:.3f}',
     same(1.07, G['2']['hops']) and same(1.94, G['3']['hops']), 'artifacts/steps_per_pass/gsm8k_steps_per_pass.json')
show('Sec 5.5', 'released CODI, depth-4 pairs answered correctly', '36 pairs, 2.4', f'{G["4"]["n"]} pairs, {G["4"]["hops"]:.2f}',
     G['4']['n'] == 36 and same(2.4, G['4']['hops'], 1), 'artifacts/steps_per_pass/gsm8k_steps_per_pass.json')
T42 = PF.manifest('20261114-040437_codi_gsm8k-serial-depth-reanalysis')
ad = T42['strict']['models']['codi']['acc_by_depth']
show('Sec 5.5', 'GSM8K test items with serial depth 4 or more', '201 of 1,319', f'{ad["4+"]["n"]} of {T42["strict"]["n"]:,}',
     ad['4+']['n'] == 201 and T42['strict']['n'] == 1319, 'results/20261114-040437_*/manifest.json')
show('App. D', 'released CODI latent accuracy at depth 2 / 3 / 4+', '.58/.32/.24', '/'.join(f'{ad[b]["mean"]:.3f}' for b in ('2', '3', '4+')),
     all(same(p, ad[b]['mean']) for p, b in ((.58, '2'), (.32, '3'), (.24, '4+'))), 'results/20261114-040437_*/manifest.json')
print('           CoT accuracy by depth (.59/.42/.25) needs the GSM8K test set: see the GSM8K block at the end')

print('\nAppendix D: hop count by distance (Figure fig:hops-by-s) and GSM8K details')
by = defaultdict(lambda: defaultdict(list))
for m in ('sim', 'startlast', 'relay', 'stab'):
    for p in pairs(m, ('t31',)): by[m][int(p['s'])].append(p['hops'])
sim = {s: float(np.mean(v)) for s, v in by['sim'].items()}
d = max(abs(sim[s] - s) for s in sim if s >= 2)
show('App. D', 'SIM-CODI: largest |mean crossings - s| for s >= 2; value at s = 1', 'within .07; 0', f'{d:.3f}; {sim[1]:.3f}', same(.07, min(d, .07)) and sim[1] < .05,
     'artifacts/t31/sim.json')
sc = defaultdict(list)
for p in load(ART / 't37/hops.json')['pairs']:
    if p['qualified']: sc[int(p['s'])].append(p['hops'])
g = [float(np.mean(sc[s])) - s for s in range(1, 6)]
show('App. D', 'SIM-Coconut: mean crossings minus s, s = 1-5', '.3-.6 above s', f'{min(g):+.2f} to {max(g):+.2f}', min(g) >= .25 and max(g) <= .65,
     'artifacts/t37/hops.json')
mx = max(float(np.mean(v)) for m in ('startlast', 'relay', 'stab') for v in by[m].values())
show('App. D', 'standard CODI models: largest mean crossings at any s', 'at or below 2', f'{mx:.2f}', mx <= 2.0, 'artifacts/t31/{startlast,relay,stab}.json')
T54 = PF.manifest('20261124-152808_codi_gsm8k-model-cot-route-depth')
show('App. D', 'within-item slope, any-use distance (correct pairs)', '+.84', f'{T54["anyuse_slope_correct"]["codi"]:+.2f}',
     same(.84, T54['anyuse_slope_correct']['codi']), 'results/20261124-152808_codi_gsm8k-model-cot-route-depth')
W = load(ART / 'steps_per_pass/gsm8k_steps_per_pass.json')['codi']['within_item']['correct']
show('App. D', 'within-item slope, single labeled step (correct pairs)', '+.16', f'{W["slope"]:+.3f}', same(.16, W['slope']),
     'artifacts/steps_per_pass/gsm8k_steps_per_pass.json')
P2 = load(ART / 't54/score.json')['codi']['P2']
show('App. D', "within-item slope, distance from the model's own solution", '+.88 [+.63, +1.18]', f'{P2["slope"]:+.2f} [{P2["ci"][0]:+.2f}, {P2["ci"][1]:+.2f}]',
     same(.88, P2['slope']) and same(.63, P2['ci'][0]) and same(1.18, P2['ci'][1]), 'artifacts/t54/score.json')
M = T42['strict']['models']
paper_t8 = dict(codi=(1.42, 1.75, 1.91, 1.87), coconut=(1.36, 1.55, 1.63, 1.72), sim=(1.60, 1.94, 2.29, 2.29), simcoconut=(2.10, 2.65, 3.01, 3.41))
for m, pv in paper_t8.items():
    v = [M[m]['hops_by_serial_s'][str(s)]['mean'] for s in (2, 3, 4, 5)]
    show('Table 8', f'released {m}: mean crossings at labeled distance 2-5', '/'.join(f'{x:.2f}' for x in pv), '/'.join(f'{x:.3f}' for x in v),
         all(same(a, b) for a, b in zip(pv, v)), 'results/20261114-040437_*/manifest.json')
S = PF.sim_decoder_summary()
show('App. D', 'released SIM-CODI decoder: d = 1, refresh 0 -> 1', '.12 -> .96', f'{S[1]["B"][0]:.2f} -> {S[1]["B"][1]:.2f}',
     same(.12, S[1]['B'][0]) and same(.96, S[1]['B'][1]), 'artifacts/t26/sim_parallel_b.json')
show('App. D', 'released SIM-CODI decoder: d = 2, refresh 1 -> 2', '.20 -> .96', f'{S[2]["B"][1]:.2f} -> {S[2]["B"][2]:.2f}',
     same(.20, S[2]['B'][1]) and same(.96, S[2]['B'][2]), 'artifacts/t26/sim_parallel_b.json')
LZ = {int(k): v for k, v in load(ART / 't26/lens_gsm8k_codi.json')['summary'].items()}
ch = max(max(LZ[d]['chance']) for d in LZ if LZ[d]['n_own'] >= 25)
show('App. D', 'released CODI logit lens: highest chance rate', 'at most .07', f'{ch:.3f}', ch <= .07, 'artifacts/t26/lens_gsm8k_codi.json')
early = [src[d]['B'][r] for src in (S, LZ) for d in (1, 2) for r in range(d)]   # any refresh before d
show('App. D', 'values with d <= 2 readable one refresh early (decoder, lens)', '7-37%', f'{min(early):.2f}-{max(early):.2f}',
     same(.07, min(early)) and same(.37, max(early)), 'artifacts/t26/sim_parallel_b.json, lens_gsm8k_codi.json')
e3 = [src[3]['B'][2] for src in (S, LZ)]
show('App. D', 'values with d = 3 readable one refresh early (decoder, lens)', 'half to two thirds', f'{min(e3):.2f}-{max(e3):.2f}',
     .45 <= min(e3) and max(e3) <= .7, 'artifacts/t26/sim_parallel_b.json, lens_gsm8k_codi.json')

print('\nAppendix D: route split (Figure fig:route-split, L = 4)')
t15 = {m: load(ART / f't15/{m}.json')['4']['res'] for m in ('gated', 'sim', 'startlast', 'relay', 'stab')}
v = [t15[m][f'input_{j}']['follows'] for m in ('gated', 'sim') for j in (1, 2)]
show('App. D', 'rule-gated and SIM-CODI: recurrent-input swap at z2, z3', '1.00', f'{min(v):.2f}-{max(v):.2f}', min(v) >= .995, 'artifacts/t15/{gated,sim}.json')
v = [t15[m][f'kv_{j}']['follows'] for m in ('gated', 'sim') for j in (1, 2)]
show('App. D', 'rule-gated and SIM-CODI: attention-only swap at z2, z3', 'does nothing', f'max {max(v):.2f}', max(v) <= .05, 'artifacts/t15/{gated,sim}.json')
for m, pa, pk in (('startlast', .22, .16), ('relay', .83, .75)):
    show('App. D', f'{PF.NAME[m]}: all six swapped, full / attention-only', f'{pa:.2f} / {pk:.2f}',
         f'{t15[m]["both_all"]["follows"]:.2f} / {t15[m]["kv_all"]["follows"]:.2f}',
         same(pa, t15[m]['both_all']['follows']) and same(pk, t15[m]['kv_all']['follows']), f'artifacts/t15/{m}.json')
    one = max(t15[m][f'both_{j}']['follows'] for j in range(6))
    show('App. D', f'{PF.NAME[m]}: largest single-latent full swap', 'moves nothing', f'{one:.2f}', one <= .05, f'artifacts/t15/{m}.json')
mx = max([t15['stab'][k]['follows'] for k in t15['stab'] if k.startswith(('both', 'kv', 'input'))])
show('App. D', 'stabilized CODI: largest share moved by any swap', 'does not move', f'{mx:.2f}', mx <= .05, 'artifacts/t15/stab.json')
for rec, name, pv in (('20261108-232438_codi_gsm8k-released-codi-route-split-all-sites', 'CODI', .85),
                      ('20261108-232437_codi_gsm8k-released-sim-route-split-all-sites', 'SIM-CODI', .83)):
    r = PF.manifest(rec)['route']['all']; inp = max(r[str(j)]['input'] for j in range(6))
    show('App. D', f'released GSM8K {name}: all latents swapped / largest input-only', f'{pv:.2f} / <= .04', f'{r["both_all"]:.2f} / {inp:.2f}',
         same(pv, r['both_all']) and inp <= .045, f'results/{rec[:15]}*')

print('\nAppendix B.1: rule-type swap (Tables tab:rule-swap-pooled, tab:rule-swap-models)')
AG = load(ART / 'rule_swap/aggregate.json')
for d, pv in (('P->P', .3), ('P->T', -3.9), ('P->D', -5.0), ('T->P', .8), ('T->T', .1), ('T->D', -.5), ('D->P', 1.0), ('D->T', -1.7), ('D->D', -.8)):
    v = AG['pooled'][d]['change_pts']
    show('Tab 5', f'pooled change in accuracy, {d} (points)', f'{pv:+.1f}', f'{v:+.1f}', same(pv, v, 1), 'artifacts/rule_swap/aggregate.json')
inf = [r for r in AG['models'] if r['status'] == 'informative']
neg = sum(r['dirs'][d]['change_pts'] < 0 for r in inf for d in ('P->T', 'P->D'))
show('App. B.1', 'pooled models; parity -> T or D lowers accuracy in each', '7; all seven', f'{len(inf)}; {neg} of {2 * len(inf)} cells < 0',
     len(inf) == 7 and neg == 2 * len(inf), 'artifacts/rule_swap/aggregate.json')

print('\nAppendix E: placebo control (Table tab:placebo; n = 300 per model and version)')
for k in PLK:
    a = PL[k]; pz = 1 if k == 'simcoconut_multi' else 0; pw = round(a['power_drift_rate'] * a['n'])
    show('Tab 9', f'{k}: answer not B\'s / hop count > 0 / n', f'0 / {pz} / 300', f"{a['drift']} / {a['nonzero_hops']} / {a['n']}",
         (a['drift'], a['nonzero_hops'], a['n']) == (0, pz, 300), f'artifacts/placebo/{k}/summary.json')
    show('Tab 9', f'{k}: power check, answer moves with unrelated latents', '300 of 300', f'{pw} of {a["n"]}', pw == a['n'] == 300,
         f'artifacts/placebo/{k}/summary.json')

print('\nNot recomputed here')
print('  Table tab:baselines and Appendix B (rule mix, answer distribution, filter rejections): scripts/shortcut_baselines.py,')
print('      scripts/rulechain_stats.py (need the generated RuleChain data)')
print('  Sec 6 gradient share through the latents (1-6%): results/20261105-074801_codi_v2-l1to7w-codi-null-audit/notes.md (scripts/analysis/b1_grad.py)')

try:   # GSM8K block: the CoT accuracy by serial depth needs the GSM8K-Aug test set (Hugging Face zen-E/GSM8k-Aug)
    sys.argv = [sys.argv[0], '/dev/null']
    G42 = {'__file__': str(HERE.parents[0] / 'analysis/gsm8k_depth.py'), '__name__': 'gsm8k_depth'}   # own namespace: gsm8k_depth.py defines names (same, A, ...) that would shadow this script's
    exec(open(HERE.parents[0] / 'analysis/gsm8k_depth.py').read().split('qtext = lambda')[0], G42)
    te = G42['load_gsm8k_aug'](split='test', n=None, seed=None)
    gold = {' '.join(e.question.split()): G42['depth_of'](e.question, e.rationale, e.answer)['strict']['depth'] for e in te}
    rows = load(ART / 't54/codi.json')['rows']; hit = defaultdict(list)
    num = lambda x: float(str(x).replace(',', '')) if x not in (None, '') else None
    gans = {' '.join(e.question.split()): num(e.answer) for e in te}
    for r in rows:
        q = ' '.join(r['question'].split())
        if q not in gold or gold[q] is None: continue
        b = '4+' if gold[q] >= 4 else str(gold[q])
        try: hit[b].append(num(r['answer']) == gans[q])
        except ValueError: hit[b].append(False)
    v = {b: float(np.mean(hit[b])) for b in ('2', '3', '4+')}
    print('\nGSM8K block')
    show('App. D', "released CODI's own CoT: accuracy at depth 2 / 3 / 4+", '.59/.42/.25', '/'.join(f'{v[b]:.4f}' for b in ('2', '3', '4+')) + ' n ' + '/'.join(str(len(hit[b])) for b in ('2', '3', '4+')),
         all(same(p, v[b]) for p, b in ((.59, '2'), (.42, '3'), (.25, '4+'))), 'artifacts/t54/codi.json + GSM8K-Aug test')
except Exception as e:   # noqa: BLE001
    print(f'\nGSM8K block skipped ({type(e).__name__}: {e}); run with the GSM8K-Aug test set available')

print(f'\n{n_ok} ok, {n_check} to check')
