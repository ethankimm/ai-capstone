"""Decoder control for rule-gated start-last CODI (TRAINING_PROTOCOL section 12.3, reported either way).
Usage: gated_decoder.py scripts/analysis <device> <output dir>  (run from the repo root; record 20261107-211610). SMOKE=1: few items plus equivalence checks. Valid only.

Models: gated CODI (gate on, as in training) and ungated start-last CODI (same probes, same cells, as the comparison).
Sites: t1 (<bot>), h1..h6 (latent pass s = h{s+1}, whose input is z_s), colon (last answer-prompt token). Layers 0, 2, 4, 8, 12.
Targets: every step value v_0 (start) .. v_L (answer) of the item, from the question text.
Probes: ridge to digit one-hots, penalty picked on a held-out 15% of fit items), fit on 8,000 train items of one
level, plus a 4,000 fit (saturation) and a shuffled-label fit (selectivity). Logit lens: final LayerNorm (already applied
at layer 12) then the LM head restricted to the 100 number tokens " 0".." 99", at all 13 layers.

Headline cells, fixed before any read: v_j from the latent z_j itself (h{j+1}, layer 0) and from the output of the pass
that read rule j (h{j}, layer 12), j = 1..L-1. Under the gate, pass s sees only rule s+1, so v_j cannot exist at a site
before h{j}: those cells are a built-in negative control."""
import sys, json, time, os; sys.path.insert(0, sys.argv[1])
from harness import *
import numpy as np
from rc import *
from src.model import RuleGate
from eval_codi import PadInvariant, question_position_ids, encode_and_think, tokenize_questions
DEV = sys.argv[2]; OUT = sys.argv[3]; SMOKE = int(os.environ.get('SMOKE', '0'))
FIT = 300 if SMOKE else 8000; LV = [4] if SMOKE else [3, 4, 5, 6]
DL = BASE + '/synthetic_data_v2_l1to7w_startlast/depth2/'
MODELS = [('gated', BASE + '/codi_runs_l1to7w_startlast_gated/codi/run/checkpoint-17820', True),
          ('ungated', BASE + '/codi_runs_l1to7w_startlast/codi/run/checkpoint-17820', False)]
NL = 6; SITES = ['t1'] + [f'h{s+1}' for s in range(NL)] + ['colon']; LAY = [0, 2, 4, 8, 12]


@torch.no_grad()
def collect(m, tok, rows_, gate_on, dec, num_ids, num):
    """Returns X [n, sites, LAY, 768] f16, LL [n, sites, 13] logit-lens values, A [n] answers, Z [n, NL, 768] latent inputs."""
    body = body_of(m); W_num = m.codi.get_base_model().lm_head.weight[num_ids]  # [100, 768]
    n = len(rows_); X = np.zeros((n, len(SITES), len(LAY), 768), np.float16); LL = np.zeros((n, len(SITES), 13), int)
    A = np.zeros(n, int) - 999; Z = np.zeros((n, NL, 768), np.float32)
    order = sorted(range(n), key=lambda i: len(rows_[i]['question']))
    def lens(hs):  # hs: tuple of 13 [B, 1, 768] -> [B, 13] values
        H = torch.cat(hs, 1)  # [B, 13, 768]
        H = torch.cat((body.ln_f(H[:, :12]), H[:, 12:]), 1)
        return (H @ W_num.T).argmax(-1)
    for i in range(0, n, 32):
        ii = order[i:i + 32]
        b = encode([dict(question=rows_[j]['question'].strip(), steps=['x'], answer='0') for j in ii], tok, m, DEV)
        ids = b['encoder_input_ids']; mask = b['encoder_attention_mask'].long(); W = ids.size(1)
        g = RuleGate(ids, mask) if gate_on else None
        qm = g.question(torch.float32) if g else mask
        o = body(input_ids=ids, use_cache=True, attention_mask=qm, position_ids=question_position_ids(mask), output_hidden_states=True)
        hs = [h[:, -1:] for h in o.hidden_states]; cols = [torch.cat(hs, 1)]; lls = [lens(hs)]
        past = o.past_key_values; pi = PadInvariant(mask); z = m.prj(o.last_hidden_state[:, -1:, :]); zs = []
        for s in range(NL):
            zs.append(z[:, 0])
            if g: pi.mask[:, :W] = g.latent(s)
            o = body(inputs_embeds=z, use_cache=True, past_key_values=past, output_hidden_states=True, **pi.next(1))
            hs = list(o.hidden_states); cols.append(torch.cat(hs, 1)); lls.append(lens(hs))
            past = o.past_key_values; z = m.prj(o.last_hidden_state[:, -1:, :])
        if g: pi.mask[:, :W] = g.answer()
        emb = m.get_embd(m.codi, m.model_name)(dec)[None].expand(ids.size(0), -1, -1)
        o = body(inputs_embeds=emb, use_cache=True, past_key_values=past, output_hidden_states=True, **pi.next(emb.size(1)))
        hs = [h[:, -1:] for h in o.hidden_states]; cols.append(torch.cat(hs, 1)); lls.append(lens(hs))
        C = torch.stack(cols, 1)[:, :, LAY]  # [B, sites, LAY, 768]
        X[ii] = C.to('cpu', torch.float16).numpy(); LL[ii] = torch.stack(lls, 1).cpu().numpy()
        A[ii] = [num.get(t, -999) for t in m.codi.get_base_model().lm_head(o.last_hidden_state[:, -1, :])[:, :50257].argmax(-1).tolist()]
        Z[ii] = torch.stack(zs, 1).cpu().numpy()
        del b, o, cols, C, past
        if DEV == 'mps': torch.mps.empty_cache()
    return X, LL, A, Z


def targets(rows_):
    V = np.array([walk(*parse(r['question']))[0] for r in rows_]); assert V.min() >= 0 and V.max() <= 99
    n, T = V.shape; Y = np.zeros((n, 20 * T), np.float32)
    for j in range(T): Y[np.arange(n), 20 * j + V[:, j] // 10] = 1; Y[np.arange(n), 20 * j + 10 + V[:, j] % 10] = 1
    return V, Y
def dec_(P, T): return np.stack([10 * P[:, 20 * j:20 * j + 10].argmax(1) + P[:, 20 * j + 10:20 * j + 20].argmax(1) for j in range(T)], 1)
def probe(Xa, Ya, Va, Xb):
    Xa = Xa.astype(np.float64); Xb = Xb.astype(np.float64); mu, sd = Xa.mean(0), Xa.std(0) + 1e-6; Xa = (Xa - mu) / sd; Xb = (Xb - mu) / sd
    ym = Ya.mean(0); Yc = (Ya - ym).astype(np.float64); c = int(len(Xa) * .85); T = Va.shape[1]
    def fit(X, Y):
        w, V = np.linalg.eigh(X.T @ X); XY = V.T @ (X.T @ Y); return lambda l: V @ (XY / (np.maximum(w, 0) + l)[:, None])
    f = fit(Xa[:c], Yc[:c]); best = max((1e1, 1e2, 1e3, 1e4, 1e5), key=lambda l: float(np.mean(dec_(Xa[c:] @ f(l) + ym, T) == Va[c:])))
    return dec_(Xb @ fit(Xa, Yc)(best) + ym, T)


def smoke_equivalence(m, tok, ta, ev, gate_on, A):
    """The collector must reproduce the eval path (eval_codi.encode_and_think): same latent inputs, same answers."""
    ta.rule_gate = gate_on; m.rule_gate = gate_on; ta.inf_latent_iterations = NL
    qs = [r['question'].strip() + '\n' for r in ev[:32]]
    b = tokenize_questions(m, tok, qs, 32, ta, DEV)[0]
    with torch.no_grad(): _, _, lat = encode_and_think(m, b, ta)
    sub = ev[:32]; Xs, LLs, As, Zs = collect(m, tok, sub, gate_on, DEC, NUM_IDS, NUM)
    d = max(float((torch.tensor(Zs[:, s]) - lat[s][:, 0].cpu()).abs().max()) for s in range(NL))
    print(f'  equivalence ({"gate on" if gate_on else "gate off"}): max |z diff| vs encode_and_think {d:.2e}; answers equal to full run {bool((As == A[:32]).all())}', flush=True)
    assert d < 1e-3, d


def measure(name, ck, gate_on):
    global DEC, NUM_IDS, NUM
    m, tok, ta = load(ck, NL, DEV); m.eval(); m.rule_gate = gate_on
    DEC = torch.tensor([m.eot_id] + tok.encode('The answer is:'), device=DEV)
    NUM = {tok.encode(f"The answer is: {n}")[-1]: n for n in range(100)}; assert len(NUM) == 100
    NUM_IDS = torch.tensor(sorted(NUM, key=NUM.get), device=DEV)  # row v = token of " v"
    assert all(tok.decode([int(t)]).strip() == str(v) for v, t in enumerate(NUM_IDS.tolist()))
    va = json.load(open(DL + 'valid.json')); out = {}
    for L in LV:
        fit = rows(DL + 'train.json', per_level=FIT, seed=20, levels=[L]); ev = [r for r in va if int(r['level']) == L]; ev = ev[:40] if SMOKE else ev
        Xa, _, _, _ = collect(m, tok, fit, gate_on, DEC, NUM_IDS, NUM); Xb, LLb, Ab, _ = collect(m, tok, ev, gate_on, DEC, NUM_IDS, NUM)
        if SMOKE: smoke_equivalence(m, tok, ta, ev, gate_on, Ab)
        Va, Ya = targets(fit); Vb, _ = targets(ev)
        pm = np.random.default_rng(0).permutation(len(Xa)); h = min(4000, len(Xa))
        o = dict(V=Vb.tolist(), ans=Ab.tolist(), n_fit=len(Xa), lens=LLb.tolist(), cells={})
        for si, s in enumerate(SITES):
            for li, l in enumerate(LAY):
                a = Xa[:, si, li]; b = Xb[:, si, li]
                o['cells'][f'{s}|{l}'] = dict(full=probe(a, Ya, Va, b).tolist(), half=probe(a[:h], Ya[:h], Va[:h], b).tolist(), shuf=probe(a, Ya[pm], Va[pm], b).tolist())
        out[L] = o; del Xa, Xb
        print(time.strftime('%H:%M'), f'{name} L{L} done right={int((Ab == Vb[:, -1]).sum())}/{len(ev)}', flush=True)
    del m
    if DEV == 'mps': torch.mps.empty_cache()
    return out


PATH = OUT + ('/gated_decoder_smoke.json' if SMOKE else '/gated_decoder.json'); RES = json.load(open(PATH)) if os.path.exists(PATH) and not SMOKE else {}
for name, ck, gate_on in MODELS:
    if name in RES: continue
    t0 = time.time(); RES[name] = measure(name, ck, gate_on); json.dump(RES, open(PATH, 'w')); print('##', name, f'{time.time() - t0:.0f}s', flush=True)
print('DONE')
