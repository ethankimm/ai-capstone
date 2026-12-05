#!/usr/bin/env python3
"""Answer a RuleChain question file with one CODI checkpoint, using the exact generation path of eval_synthetic_codi.py
(build_model + generate_batches + last_number), and write {id: predicted answer}. Run from the patched CODI checkout:

  cd <workspace>/codi && .venv/bin/python <repo>/scripts/analysis/rule_swap_codi_predict.py \
      --in_json <questions.json> --out_json <preds.json> [--device mps] <the model's eval flags from eval_command.txt>

Eval flags: everything after --output_dir in eval_command.txt, with --ckpt_dir pointing at the local checkpoint, and without --bf16.
"""
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.getcwd())  # CODI checkout: src.model
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO))
import torch  # noqa: E402
import transformers  # noqa: E402
from src.model import DataArguments, ModelArguments, TrainingArguments  # noqa: E402
from eval_codi import build_model, generate_batches  # noqa: E402
from eval_synthetic_codi import check_flags, last_number  # noqa: E402


@dataclass
class IO:
    in_json: str = field(default="")
    out_json: str = field(default="")
    device: str = field(default="mps")
    limit: int = field(default=0)


def main():
    p = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments, IO))
    ma, da, ta, io = p.parse_args_into_dataclasses()
    check_flags(ma.ckpt_dir, ta)  # eval flags must match training_args.bin, as in eval_synthetic_codi
    model, tok, lr = build_model(ma, ta, device=io.device, dtype=torch.float32)
    bad = [k for k in lr.missing_keys if not k.startswith("codi.base_model.model.lm_head")]
    assert not bad, bad[:5]
    model.eval()
    rows = json.loads(Path(io.in_json).read_text())
    if io.limit:
        rows = rows[:io.limit]
    t0 = time.time()
    outs = generate_batches(model, tok, [r["question"].strip() + "\n" for r in rows], da, ta)
    preds = {r["id"]: last_number(o) for r, o in zip(rows, outs)}
    Path(io.out_json).write_text(json.dumps(preds))
    print(f"{len(rows)} questions in {time.time() - t0:.0f}s on {io.device}", flush=True)


if __name__ == "__main__":
    main()
