"""Model adapters for core.run / core.route_split. Run with the CODI venv (torch 2.7, transformers 4.52):

    ../codi/.venv/bin/python scripts/analysis/<script>.py ...

Each adapter: begin(rows) -> (ctx, past, z [B, d]); latent(ctx, past, z, s) -> (past, z_next); pos(ctx, s) -> cache position of latent
pass s; finish(ctx, past, hide) -> answers; n_latents; batch_size.

- RuleChainCODI: our RuleChain CODI checkpoints (gated / sim / simsf / start-last / relay / stab, and the CODI-0 references), batched
  with pad-invariant positions, single-token numeric answer. Line-for-line route_split_rulechain.py's run(), so t15 numbers reproduce.
- GSM8KCODI: released zen-E/CODI-gpt2 (or the released SIM-CODI with ckpt=), batch 1, greedy decode, extract_final_number.
- GridCoconut: Coconut-format GPT-2 checkpoints: the released GSM8K Coconut (connordilgren/gpt2-gsm8k-coconut, Dilgren & Wiegreffe),
  the released SIM-Coconut, and our RuleChain Coconut / SIM-Coconut (path=). Question + <|start-latent|>; latent pass j takes the last
  hidden state (post ln_f, no projection) as input, as Coconut.forward splices it into the <|latent|> position; then <|end-latent|>
  and greedy decode, answer after "###". Incremental KV-cache form of coconut_common.run_passes (same positions, batch 1).
Checkpoint locations: docs/models.md.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
# Workspace: the folder that holds this repo, the patched CODI checkout (codi/), the checkpoints and the generated data
# (docs/reproduce.md, 'Workspace layout'). Defaults to the repo's parent folder; override with LRM_WORKSPACE.
BASE = Path(os.environ.get('LRM_WORKSPACE', HERE.parents[3]))
ART = REPO / 'artifacts'  # analysis outputs (artifacts/README.md)
GRID_CKPT = BASE / 'grid_checkpoints'   # released SIM-CODI / SIM-Coconut checkpoints (docs/models.md)


def gsm8k_coconut_path():
    """Released GSM8K Coconut (connordilgren/gpt2-gsm8k-coconut), from the Hugging Face cache."""
    snap = next((Path.home() / '.cache/huggingface/hub/models--connordilgren--gpt2-gsm8k-coconut/snapshots').iterdir())
    return str(snap / 'checkpoint_33')


def _offline():
    os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


# ---------------------------------------------------------------- RuleChain CODI (t15)
class RuleChainCODI:
    batch_size = 32
    n_latents = 6

    def __init__(self, model_key, device):
        sys.path.insert(0, str(REPO / 'scripts/analysis'))
        import harness  # noqa: chdirs into the CODI checkout and sets up imports
        from src.model import RuleGate
        from eval_codi import PadInvariant, question_position_ids
        self.h, self.RuleGate, self.PadInvariant, self.qpos = harness, RuleGate, PadInvariant, question_position_ids
        ck = dict(gated='codi_runs_l1to7w_startlast_gated/codi/run/checkpoint-17820', sim='codi_runs_l1to7w_startlast_sim/codi/run/checkpoint-16335',
                  simsf='codi_runs_l1to7w_sim/codi/run/checkpoint-17820',
                  startlast='codi_runs_l1to7w_startlast/codi/run/checkpoint-17820', stab='codi_runs_l1to7w_stab/codi/run/checkpoint-17820',
                  # matched no-latent references (selected checkpoints of 20261106-052644 / 20261105-024111): run with 0 latent passes
                  startlast0='codi_runs_l1to7w_startlast/codi0/run/checkpoint-17820', stab0='codi_runs_l1to7w_stab/codi0/run/checkpoint-17820')
        path = harness.CK['lr3'] if model_key == 'relay' else str(BASE / ck[model_key])
        if os.environ.get('CODI_CKPT'): path = os.environ['CODI_CKPT']  # t55: same model family, another checkpoint (epoch sweep)
        if model_key.endswith('0'): self.n_latents = 0
        self.m, self.tok, _ = harness.load(path, self.n_latents, device); self.m.eval()
        self.dev = device; self.gate = model_key == 'gated'; self.body = harness.body_of(self.m)
        self.dec = torch.tensor([self.m.eot_id] + self.tok.encode('The answer is:'), device=device)
        self.num = {self.tok.encode(f"The answer is: {n}")[-1]: n for n in range(100)}; assert len(self.num) == 100

    def begin(self, rows):
        b = self.h.encode([dict(question=r['question'].strip(), steps=['x'], answer='0') for r in rows], self.tok, self.m, self.dev)
        ids = b['encoder_input_ids']; mask = b['encoder_attention_mask'].long(); W = ids.size(1)
        g = self.RuleGate(ids, mask) if self.gate else None
        o = self.body(input_ids=ids, use_cache=True, attention_mask=g.question(torch.float32) if self.gate else mask,
                      position_ids=self.qpos(mask))
        ctx = dict(W=W, g=g, pi=self.PadInvariant(mask), B=ids.size(0))
        return ctx, o.past_key_values, self.m.prj(o.last_hidden_state[:, -1:, :])[:, 0]

    def latent(self, ctx, past, z, s):
        if self.gate: ctx['pi'].mask[:, :ctx['W']] = ctx['g'].latent(s)
        o = self.body(inputs_embeds=z[:, None], use_cache=True, past_key_values=past, **ctx['pi'].next(1))
        return o.past_key_values, self.m.prj(o.last_hidden_state[:, -1:, :])[:, 0]

    def pos(self, ctx, s):
        return ctx['W'] + s

    def finish(self, ctx, past, hide=()):
        pi = ctx['pi']
        if self.gate: pi.mask[:, :ctx['W']] = ctx['g'].answer()
        for s in hide: pi.mask[:, ctx['W'] + s] = 0
        emb = self.m.get_embd(self.m.codi, self.m.model_name)(self.dec)[None].expand(ctx['B'], -1, -1)
        o = self.body(inputs_embeds=emb, use_cache=True, past_key_values=past, **pi.next(emb.size(1)))
        t = self.m.codi.get_base_model().lm_head(o.last_hidden_state[:, -1, :])[:, :50257].argmax(-1).tolist()
        return [self.num.get(x, -999) for x in t]


# ---------------------------------------------------------------- shared batch-1 greedy decoding
def _greedy(body, head, embed, first_emb, past, start_len, hide_pos, vocab, eos, max_new, dev):
    """Greedy decode from first_emb [1, 1, d]; hide_pos = absolute cache positions masked for every answer token."""
    toks = []; nxt = first_emb
    for t in range(max_new):
        kw = {}
        if hide_pos:
            m = torch.ones((1, start_len + t + 1), dtype=torch.long, device=dev)
            for p in hide_pos: m[:, p] = 0
            kw['attention_mask'] = m
        o = body(inputs_embeds=nxt, use_cache=True, past_key_values=past, **kw)
        past = o.past_key_values
        nid = int(head(o.last_hidden_state[0, -1])[:vocab].argmax())
        if nid == eos: break
        toks.append(nid); nxt = embed(torch.tensor([nid], device=dev)).unsqueeze(0)
    return toks


# ---------------------------------------------------------------- released GSM8K CODI (t12)
class GSM8KCODI:
    batch_size = 1
    n_latents = 6

    def __init__(self, device, ckpt=None):
        """ckpt: default released zen-E/CODI-gpt2; BASE/grid_checkpoints/simcot_gpt2_codi = released SIM-CODI (same student, plus a
        training-only step decoder whose weights are ignored here)."""
        _offline()
        sys.path.insert(0, str(REPO / 'scripts/analysis'))
        import harness  # noqa: CODI checkout on the path
        import transformers
        from src.model import DataArguments, ModelArguments, TrainingArguments
        from eval_codi import build_model
        from decode_patch_codi import encode_question
        from latentreasoning.eval.metrics import extract_final_number
        ck = ckpt or str(Path.home() / '.cache/huggingface/hub/models--zen-E--CODI-gpt2/snapshots/fd641b3d3edc59e4f534b55588e906588c9e36bb')
        argv = (f"--output_dir /tmp/u --model_name_or_path gpt2 --seed 11 --model_max_length 512 --lora_r 128 --lora_alpha 32 --lora_init "
                f"--greedy True --num_latent 6 --use_prj True --prj_dim 768 --prj_no_ln False --prj_dropout 0.0 --inf_latent_iterations 6 "
                f"--inf_num_iterations 1 --remove_eos True --use_lora True --ckpt_dir {ck}").split()
        ma, da, ta = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments)).parse_args_into_dataclasses(args=argv)
        ta.print_ref_model_stats = False; ta.print_loss = False
        self.m, self.tok, _ = build_model(ma, ta, device=device, dtype=torch.float32); self.m.eval()
        self.enc, self.xnum, self.dev = encode_question, extract_final_number, device
        self.emb = self.m.get_embd(self.m.codi, self.m.model_name)

    def begin(self, rows):
        (r,) = rows
        ids, attn = self.enc(self.m, self.tok, r['question'].strip().replace('  ', ' '), self.dev); Q = ids.size(1)
        o = self.m.codi(input_ids=ids, use_cache=True, output_hidden_states=True, past_key_values=None, attention_mask=attn)
        return dict(Q=Q), o.past_key_values, self.m.prj(o.hidden_states[-1][:, -1, :].unsqueeze(1))[:, 0]

    def latent(self, ctx, past, z, s):
        m = torch.ones((1, ctx['Q'] + s + 1), dtype=torch.long, device=self.dev)
        o = self.m.codi(inputs_embeds=z[:, None], use_cache=True, output_hidden_states=True, past_key_values=past, attention_mask=m)
        return o.past_key_values, self.m.prj(o.hidden_states[-1][:, -1, :].unsqueeze(1))[:, 0]

    def pos(self, ctx, s):
        return ctx['Q'] + s

    def finish(self, ctx, past, hide=()):
        out = self.emb(torch.tensor([self.m.eot_id], device=self.dev)).unsqueeze(0); toks = []; L0 = ctx['Q'] + self.n_latents
        for t in range(64):
            kw = {}
            if hide:
                m = torch.ones((1, L0 + t + 1), dtype=torch.long, device=self.dev)
                for h in hide: m[:, ctx['Q'] + h] = 0
                kw['attention_mask'] = m
            o = self.m.codi(inputs_embeds=out, use_cache=True, past_key_values=past, **kw)
            past = o.past_key_values; nid = torch.argmax(o.logits[:, -1, :self.m.codi.config.vocab_size - 1], dim=-1)
            if nid.item() == self.tok.eos_token_id: break
            toks.append(nid.item()); out = self.emb(nid).unsqueeze(1)
        return [self.xnum(self.tok.decode(toks, skip_special_tokens=True))]


# ---------------------------------------------------------------- Coconut-format checkpoints (GSM8K and RuleChain)
class GridCoconut:
    """Coconut latent loop (see the module docstring). method is kept for call compatibility; only 'coconut' is supported."""
    batch_size = 1
    n_latents = 6

    def __init__(self, task, device, method='coconut', max_new=48, path=None):
        """path: override the checkpoint (task 'rulechain': our Coconut-stack RuleChain run, answer = integer after '###')."""
        _offline(); sys.path.insert(0, str(REPO / 'scripts'))
        from transformers import AutoModelForCausalLM, AutoTokenizer
        assert method == 'coconut', method
        self.task, self.dev, self.max_new, self.method = task, device, max_new, method
        tok = AutoTokenizer.from_pretrained('openai-community/gpt2'); tok.pad_token = tok.eos_token
        for t in ('<|start-latent|>', '<|end-latent|>', '<|latent|>'): tok.add_tokens(t)
        lm = AutoModelForCausalLM.from_pretrained('openai-community/gpt2')
        state = torch.load(path or gsm8k_coconut_path(), map_location='cpu')
        sd = {k.removeprefix('base_causallm.'): v for k, v in state.items() if k.startswith('base_causallm.')} or state
        lm.resize_token_embeddings(sd['transformer.wte.weight'].size(0))
        missing, unexpected = lm.load_state_dict(sd, strict=False)
        assert not [k for k in missing if 'attn.bias' not in k and 'masked_bias' not in k and k != 'lm_head.weight'], missing[:5]
        self.lm = lm.to(device).eval().float(); self.tok = tok; self.body, self.head = lm.transformer, lm.lm_head
        self.embed = lm.transformer.wte; self.vocab = sd['transformer.wte.weight'].size(0)
        self.sl, self.el = tok.convert_tokens_to_ids('<|start-latent|>'), tok.convert_tokens_to_ids('<|end-latent|>')

    def qids(self, q):
        q = q if q.endswith('\n') else q + '\n'
        return self.tok.encode(q, add_special_tokens=True)

    def extract(self, raw):
        if '###' not in raw: return ''
        a = raw.split('###')[-1].strip()
        if self.task == 'rulechain':
            m = re.match(r'-?\d+', a.replace(',', ''))
            return int(m.group(0)) if m else -999
        return a.replace(',', '')

    def begin(self, rows):
        (r,) = rows
        ids = torch.tensor([self.qids(r['question']) + [self.sl]], device=self.dev)
        o = self.body(input_ids=ids, use_cache=True)
        return dict(Q=ids.size(1)), o.past_key_values, o.last_hidden_state[:, -1, :]

    def latent(self, ctx, past, z, s):
        o = self.body(inputs_embeds=z[:, None], use_cache=True, past_key_values=past)
        return o.past_key_values, o.last_hidden_state[:, -1, :]

    def pos(self, ctx, s):
        return ctx['Q'] + s

    def finish(self, ctx, past, hide=()):
        first = self.embed(torch.tensor([self.el], device=self.dev)).unsqueeze(0)
        toks = _greedy(self.body, self.head, self.embed, first, past, ctx['Q'] + self.n_latents, [ctx['Q'] + h for h in hide],
                       self.vocab, self.tok.eos_token_id, self.max_new, self.dev)
        return [self.extract(self.tok.decode(toks, skip_special_tokens=True))]
