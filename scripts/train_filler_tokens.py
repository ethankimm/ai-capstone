#!/usr/bin/env python3
"""Filler-tokens (Pfau, Merrill & Bowman 2024, arXiv:2404.15758) fine-tune + eval on
GPT-2 / GSM8K-Aug. See `latentreasoning/mechanisms/filler_tokens.py` for the mechanism
definition (compute_steps splicing, gotchas) -- this script is just the training loop
and CLI around it, written independently of the other mechanisms' scripts.

Needs the `train` extra (`uv sync --extra train`) and a GPU in practice -- run on RunPod.

Usage:
  uv run python scripts/train_filler_tokens.py --compute-steps 32 --train-n 20000
  uv run python scripts/train_filler_tokens.py --compute-steps 0  --train-n 20000  # control

  # Paper-faithful mode: 50/50 CoT/filler training mixture + unmasked filler-span loss,
  # matching Pfau et al.'s own released training code rather than the simplified default
  # above -- see latentreasoning/mechanisms/filler_tokens.py's "Paper-faithful mode" note.
  uv run python scripts/train_filler_tokens.py --compute-steps 32 --train-n 20000 --faithful
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from latentreasoning.data.gsm8k_aug import Example, load_gsm8k_aug
from latentreasoning.eval.harness import score_outputs
from latentreasoning.mechanisms.explicit_cot import build_example_ids as build_cot_example_ids
from latentreasoning.mechanisms.filler_tokens import build_eval_prompt_ids, build_example_ids
from latentreasoning.mechanisms.filler_tokens import name as mechanism_name
from latentreasoning.runlog.manifest import DatasetInfo, ModelInfo, RunRecord, new_run_id
from latentreasoning.utils import set_seed

MODEL_ID = "gpt2"
FAITHFUL_COT_RATE = 0.5  # matches the reference repo's `cot_rate=0.5` default


class FillerDataset(Dataset):
    def __init__(self, examples: list[Example], tokenizer, compute_steps: int, filler_token: str):
        self.rows = [
            build_example_ids(tokenizer, ex.question, ex.answer, compute_steps, filler_token)
            for ex in examples
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        input_ids, labels = self.rows[i]
        return {"input_ids": input_ids, "labels": labels}


class MixedFillerCotDataset(Dataset):
    """Paper-faithful training set: a fixed 50/50 (per `--seed`) mixture of
    CoT-formatted and filler-formatted examples, filler-span loss unmasked --
    see `latentreasoning/mechanisms/filler_tokens.py`'s "Paper-faithful mode" note."""

    def __init__(
        self, examples: list[Example], tokenizer, compute_steps: int, filler_token: str, seed: int
    ):
        rng = random.Random(seed)
        self.rows = []
        self.is_cot = []
        for ex in examples:
            if rng.random() < FAITHFUL_COT_RATE:
                self.rows.append(build_cot_example_ids(tokenizer, ex.question, ex.rationale, ex.answer))
                self.is_cot.append(True)
            else:
                self.rows.append(
                    build_example_ids(
                        tokenizer, ex.question, ex.answer, compute_steps, filler_token, mask_filler_loss=False
                    )
                )
                self.is_cot.append(False)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        input_ids, labels = self.rows[i]
        return {"input_ids": input_ids, "labels": labels}


def collate(batch: list[dict], pad_id: int) -> dict:
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        pad = max_len - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        attn.append([1] * len(b["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attn),
    }


@torch.no_grad()
def generate(model, tokenizer, question: str, compute_steps: int, filler_token: str, max_new_tokens: int, device: str) -> str:
    ids = build_eval_prompt_ids(tokenizer, question, compute_steps, filler_token)
    input_ids = torch.tensor([ids], device=device)
    out = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compute-steps", type=int, required=True)
    parser.add_argument("--filler-token", default=".")
    parser.add_argument("--train-n", type=int, default=20000, help="pilot subset of train split; omit flag's default, pass -1 for full")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--eval-n", type=int, default=200)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage", default="pilot", choices=["smoke_test", "pilot", "full_run"])
    parser.add_argument("--hardware", default="RunPod GPU")
    parser.add_argument("--slug", default=None, help="run_id slug suffix; default derived from compute_steps")
    parser.add_argument(
        "--faithful", action="store_true",
        help="50/50 CoT/filler training mixture + unmasked filler-span loss, matching "
             "Pfau et al.'s own reference training code instead of the simplified default",
    )
    args = parser.parse_args()
    train_n = None if args.train_n < 0 else args.train_n

    seed = set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device)

    train_examples = load_gsm8k_aug(split="train", n=train_n, seed=args.seed)
    if args.faithful:
        train_ds = MixedFillerCotDataset(train_examples, tokenizer, args.compute_steps, args.filler_token, args.seed)
    else:
        train_ds = FillerDataset(train_examples, tokenizer, args.compute_steps, args.filler_token)

    slug = args.slug or f"budget-{args.compute_steps}{'-faithful' if args.faithful else ''}"
    run_id = new_run_id(mechanism_name, slug)
    out_dir = Path("results") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out_dir / "trainer_tmp"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            learning_rate=args.lr,
            logging_steps=50,
            save_strategy="no",
            report_to=[],
            bf16=torch.cuda.is_available(),
        ),
        train_dataset=train_ds,
        data_collator=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    train_result = trainer.train()

    ckpt_dir = out_dir / "ckpt"
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)

    eval_examples = load_gsm8k_aug(split="test", n=args.eval_n, seed=args.eval_seed)
    model.eval()
    start = time.perf_counter()
    raw_outputs = [
        generate(model, tokenizer, ex.question, args.compute_steps, args.filler_token, args.max_new_tokens, device)
        for ex in eval_examples
    ]
    elapsed = time.perf_counter() - start
    result = score_outputs(eval_examples, raw_outputs)
    result.sec_per_example = elapsed / len(eval_examples) if eval_examples else 0.0

    record = RunRecord(
        run_id=run_id,
        mechanism=mechanism_name,
        stage=args.stage,
        model=ModelInfo(
            backbone=MODEL_ID,
            checkpoint=str(ckpt_dir),
            n_params=sum(p.numel() for p in model.parameters()),
        ),
        dataset=DatasetInfo(name="gsm8k-aug", split="test", n_examples=result.n, seed=args.eval_seed),
        metrics={
            "final_answer_accuracy": result.final_answer_accuracy,
            "unparseable_rate": result.unparseable_rate,
            "compute_steps": args.compute_steps,
            "train_loss": train_result.training_loss,
            "sec_per_example": result.sec_per_example,
        },
        hyperparams={
            "lr": args.lr,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "filler_token": args.filler_token,
            "train_n": train_n if train_n is not None else len(train_examples),
            "faithful": args.faithful,
            **({"cot_rate": FAITHFUL_COT_RATE, "mask_filler_loss": False} if args.faithful else {}),
        },
        seed=seed,
        hardware=args.hardware,
        notes=(
            f"filler_tokens compute_steps={args.compute_steps} "
            f"{'paper-faithful (50/50 CoT/filler mix, unmasked filler loss) ' if args.faithful else ''}"
            f"fine-tune on {len(train_examples)} train examples"
        ),
    )
    record.save(predictions=result.records)
    (out_dir / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=2))

    print(
        f"run_id={run_id} final_answer_accuracy={result.final_answer_accuracy:.3f} "
        f"unparseable_rate={result.unparseable_rate:.3f} train_loss={train_result.training_loss:.4f}"
    )
    print(f"wrote results/{run_id}/ -> fill in notes.md, then: uv run python scripts/rebuild_index.py")


if __name__ == "__main__":
    main()
