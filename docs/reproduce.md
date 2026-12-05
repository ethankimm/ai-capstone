# Reproducing the paper

There are four levels, each needing more than the one before:

| Level | What you can redo | Needs | Time |
|---|---|---|---|
| 0 | Check every quoted number, redraw the figures, build the PDF | this repository, `uv` | seconds |
| 1 | Regenerate the RuleChain data, the shortcut baselines and the RuleChain statistics | level 0 | a few minutes |
| 2 | Rerun the analyses (hop counts, probes, latent swaps, GSM8K re-analyses) | level 1, the patched CODI code, the checkpoints | minutes to hours per model on a laptop |
| 3 | Retrain the models | level 2, a 24-48 GB GPU | about 10 GPU-hours per CODI model |

## 0. Check the paper without a GPU

```bash
uv sync --extra viz --extra dev
uv run python scripts/figures/paper_numbers.py    # one line per quoted number: ok / CHECK, paper value, recomputed value, source
uv run python scripts/figures/paper_figures.py    # writes the figures to paper/figures/ (or pass another folder)
uv run pytest
cd paper && tectonic paper.tex                    # or latexmk -pdf paper.tex
```

`paper_figures.py` with `ONLY=fig_readability` (any function name) redraws one figure. The redrawn PDFs match the ones in
`paper/figures/` pixel for pixel, apart from one pixel of bootstrap noise in a confidence band.

## Workspace layout

The analysis and training scripts expect the repository to sit inside a workspace folder next to the data, the CODI
code and the checkpoints. The workspace defaults to the folder that contains the repository; set `LRM_WORKSPACE` to use
another.

```
<workspace>/                              LRM_WORKSPACE
├── ai-capstone/                          this repository
│   └── rulechain-checkpoints/            Coconut-stack and 40-epoch CODI checkpoints (not in git; RULECHAIN_CKPTS moves it)
├── codi/                                 zen-E/CODI at 2c23146 with scripts/*.patch applied, and its own .venv
├── synthetic_data_v2/depth2/             RuleChain, start first, L1-12 (Coconut models, CoT, shortcut baselines)
├── synthetic_data_v2/depth2_k8/          L <= 8, 25,000 training items (SIM-Coconut)
├── synthetic_data_v2_l1to7w/depth2/      start first, L1-7 (CODI models)
├── synthetic_data_v2_l1to7w_startlast/   the same items with the start value last (start-last CODI models)
├── synthetic_data_v2_startlast/depth2/   the canonical L1-12 test items, start last
├── codi_runs_l1to7w_*/                   trained CODI checkpoints (docs/models.md)
└── grid_checkpoints/                     released SIM-CODI and SIM-Coconut checkpoints
```

The released CODI (`zen-E/CODI-gpt2`) and Coconut (`connordilgren/gpt2-gsm8k-coconut`) checkpoints and the GSM8K-Aug
data (`zen-E/GSM8k-Aug`) load from the Hugging Face cache.

## 1. Data

The RuleChain generator is `latentreasoning/tasks/synthetic_v2.py` (version 2.0.0, seed 5980). Every file below is
registered by SHA-256 in `configs/synthetic/`, and these commands reproduce all 13 registered files byte for byte
(checked on 2026-12-05).

```bash
W=${LRM_WORKSPACE:-..}

# RuleChain, start first, L1-12: 100,000 train and 2,000 valid items in total, 500 test items per length
uv run python -m latentreasoning.tasks.synthetic_v2 --task depth2 --out $W/synthetic_data_v2
python3 scripts/check_data_hashes.py $W/synthetic_data_v2 depth2

# L1-7 for the CODI models: 10,000 train items at L1-3 and 40,000 at L4-7; test = the canonical L1-7 test items
uv run python scripts/make_rulechain_levels.py --levels 1-7 \
    --train-per-level "1:10000,2:10000,3:10000,4:40000,5:40000,6:40000,7:40000" \
    --out $W/synthetic_data_v2_l1to7w --canonical $W/synthetic_data_v2
HASH_FILE=configs/synthetic/v2_l1to7w_data_sha256.json python3 scripts/check_data_hashes.py $W/synthetic_data_v2_l1to7w

# Start value last: same items, only the question text changes
python3 scripts/make_rulechain_startlast.py $W/synthetic_data_v2_l1to7w $W/synthetic_data_v2_l1to7w_startlast \
    depth2/train.json depth2/valid.json depth2/valid_monitor.json depth2/test.json
python3 scripts/make_rulechain_startlast.py $W/synthetic_data_v2 $W/synthetic_data_v2_startlast depth2/test.json
HASH_FILE=configs/synthetic/v2_l1to7w_startlast_data_sha256.json python3 scripts/check_data_hashes.py $W/synthetic_data_v2_l1to7w_startlast
HASH_FILE=configs/synthetic/v2_startlast_data_sha256.json python3 scripts/check_data_hashes.py $W/synthetic_data_v2_startlast

# SIM-Coconut's data: L <= 8, 25,000 training items (deterministic; test = the canonical L1-8 test items)
python3 scripts/make_pilot_k8.py $W/synthetic_data_v2
```

Then the two scripts that need the data:

```bash
uv run python scripts/shortcut_baselines.py     # Table 4 (best constant, last six rules, sensitivity)
uv run python scripts/rulechain_stats.py        # Figures 5-6, rule mix, distinct answers, filter rejection rates (Appendices A-B)
```

## 2. Analyses

**Setup.** The analyses run in the CODI environment (torch 2.7, transformers 4.52), not in the repository's `uv`
environment. `bash scripts/codi_setup.sh <workspace>/codi` clones zen-E/CODI at the pinned commit, applies
`codi_streaming.patch`, and builds its venv; then apply the remaining patches from `scripts/` (`codi_synthetic.patch`,
`codi_model_fixes.patch`, `codi_rule_gate.patch`, `codi_step_decoder.patch`, `codi_pause.patch`,
`codi_zero_loss_log.patch`) with `git apply`. Put the checkpoints where [`models.md`](models.md) says. On a Mac, prefix
long jobs with `scripts/analysis/run_guarded.sh <log>`, which caps MPS memory and stops the job if swap grows.

Run from the repository root; `P=../codi/.venv/bin/python`. Each analysis writes one JSON; the copies the paper uses are in
`artifacts/<t-number>/`. `SMOKE=1` runs a few items and the equivalence checks first.

| t-number | What | Command | Output in `artifacts/` |
|---|---|---|---|
| t15 | Route split on RuleChain (Figure 10) | `MODEL=<gated\|sim\|simsf\|startlast\|relay\|stab> $P scripts/analysis/route_split_rulechain.py scripts/analysis mps <dir>` | `t15/<model>.json` |
| t27a | Longer GSM8K minimal pairs (edit at least four steps before the answer; no model needed) | `uv run python scripts/analysis/gsm8k_long_twins.py <out>` (reproduces the stored file byte for byte) | `t26/gsm8k_long_twins.json` |
| t26 | Hop count, correct pairs (Section 5.1) | `$P scripts/analysis/hops.py <model> mps <out>` | `t26/<model>.json` |
| t28b | GSM8K readability, SIM-CODI decoder | `$P scripts/analysis/sim_parallel.py mps <out>` | `t26/sim_parallel_b.json` |
| t29 | RuleChain readability, linear probes | `$P scripts/analysis/rc_readability.py <model> mps <out>` | `t26/rcread_<model>.json` |
| t30 | GSM8K readability, logit lens | `$P scripts/analysis/gsm8k_lens.py gsm8k_codi mps <out>` | `t26/lens_gsm8k_codi.json` |
| t31 | Hop count, every pair whose answers differ (Figures 2, 4, 7-9) | `QUAL=own $P scripts/analysis/hops.py <model> mps <out>`; GSM8K models add `FIRST=1`, and a second run with `CANDS=artifacts/t26/gsm8k_long_twins.json` for the long twins | `t31/<model>.json`, `t31/gsm8k_<m>.json`, `t31/long_gsm8k_<m>.json` |
| t33 | Hop count, plain Coconut on RuleChain | `QUAL=own $P scripts/analysis/hops.py coconut_rc mps <out>` | `t31/coconut_rc.json` |
| t36 | Hop count, released SIM-Coconut | `QUAL=own FIRST=1 $P scripts/analysis/hops.py gsm8k_simcoconut mps <out>` | `t36/` |
| t37 | Hop count, SIM-Coconut on RuleChain | `QUAL=own $P scripts/analysis/hops.py simcoconut_rc mps <out>` | `t37/hops.json` |
| t39 | Per-item answers of the released GSM8K models | `$P scripts/analysis/gsm8k_hidden.py <gsm8k model> mps <out>` | `t39/` |
| t41 | Hop count at L = 7 | `QUAL=own LEVELS=7 $P scripts/analysis/hops.py <model> mps <out>` | `t41/<model>.json` |
| t42 | GSM8K serial depth (Table 8, latent accuracy by depth) | `MODE=strict $P scripts/analysis/gsm8k_depth.py <out>` (reads `t31`, `t36`, `t39`) | record 20261114-040437 |
| t53 | Prefix substitution (where the edit enters the loop) | `$P scripts/analysis/prefix_sub.py gsm8k_codi mps <out>`, then `prefix_sub_score.py <out>` | `t53/` |
| t54 | Edit distance from the model's own CoT | `$P scripts/analysis/cot_route.py codi cpu <out>`, then `cot_route_score.py <out>` | `t54/` |
| t55 | Hop count of the 40-epoch CODI | `CODI_CKPT=<rulechain-checkpoints>/gpt2_depth2_codi_bs64/checkpoint-31280 QUAL=own $P scripts/analysis/hops.py stab mps <out>`, then `epoch_hops_score.py <out>` | `t55/r1.json` |
| none | Steps per pass on GSM8K (Figure 4, Section 5.5) | `$P scripts/analysis/gsm8k_steps_per_pass.py <out>` (reads `t31`, `t36`) | `steps_per_pass/` |
| none | Within-item slopes from any step that uses the edited number | `$P -I scripts/analysis/gsm8k_anyuse_distance.py` | printed; record 20261124-152808 |
| none | Rule-gated CODI decoder control (Section 5.4) | `$P scripts/analysis/gated_decoder.py scripts/analysis mps <dir>`, then `gated_decoder_tables.py <dir>/gated_decoder.json` | record 20261107-211610 |
| none | Gradient share through the latents (Section 6) | `$P scripts/analysis/b1_grad.py scripts/analysis` | record 20261105-074801 |
| none | Released GSM8K route split (Appendix D) | `$P scripts/analysis/sim_gsm8k.py . route <codi\|sim> mps <dir>` | records 20261108-232437/8 |
| none | Rule-type swap, Coconut stack (Appendix B.1, Tables 5-6) | `python scripts/analysis/rule_swap.py --out artifacts/rule_swap/simcoconut` (SIM-Coconut); add `--ckpt <rulechain-checkpoints>/gpt2_depth2_coconut_c1m6/checkpoint_10 --out artifacts/rule_swap/coconut` for plain Coconut. Builds the 11,950 swap pairs every model answers | `rule_swap/simcoconut/`, `rule_swap/coconut/` |
| none | Rule-type swap, CODI models | after the row above has written `artifacts/rule_swap/simcoconut/pairs.json`: `uv run python scripts/analysis/rule_swap_inputs.py artifacts/rule_swap/simcoconut/pairs.json <inputs>`, then per model `bash scripts/analysis/rule_swap_codi.sh <run folder of the checkpoint archive> <inputs> artifacts/rule_swap/simcoconut/pairs.json artifacts/rule_swap/<model>`, then `uv run python scripts/analysis/rule_swap_aggregate.py` | `rule_swap/<model>/`, `rule_swap/aggregate.{json,md}` |
| none | Placebo control, SIM-Coconut (Section 5.1, Appendix E, Table 9) | `python scripts/analysis/placebo_donor.py --out <dir> [--multi]` | `placebo/simcoconut[_multi]/` |
| none | Placebo control, CODI models | `$P scripts/analysis/placebo_donor_codi.py --key <gated\|sim\|startlast\|relay> --ckpt <checkpoint> --data <workspace>/synthetic_data_v2_l1to7w[_startlast] --out <dir> --device <cuda\|mps> [--multi]` | `placebo/<model>[_multi]/` |

The hop count needs one minimal pair per row: RuleChain pairs are drawn inside `hops.py` (80 per length and edit
position, seed fixed); GSM8K pairs are the 1,471 twin candidates in `artifacts/t22/gsm8k_twin_candidates.json` (built with
`latentreasoning.data.minimal_pairs.generate_minimal_pair` in record 20260927-004340, on the archive branch) plus the 1,305
long twins of t27a, 2,776 in all.

**Validity tests.** The rule-type swap and the placebo control have no t-number; their record notes give the dates, hardware
and results, and `preregistration.md` ("Validity tests") the placebo pass rule. `rule_swap.py` and `placebo_donor.py` run the
Coconut-stack models and use the environment of `scripts/eval_synthetic_coconut.py` (`--smoke` runs a few items first); their
defaults are the SIM-Coconut checkpoint and `<workspace>/synthetic_data_v2/depth2_k8/test.json`. Checkpoint paths for the
CODI models must not contain spaces, because `harness.load` passes them through an argument string. Rerunning
`rule_swap_score.py` on the predictions and `rule_swap_aggregate.py` on the summaries reproduced the stored files byte
for byte. The per-pair outputs (`pairs.json`, `preds.json`; about 46 MB) are not in git: the commands above write them,
and `rule_swap_aggregate.py` needs only the committed summaries. The CODI placebo runs used a CUDA GPU, and on MPS a smoke
run gives the same answers with number-token logits within 1e-4. Rerunning the offline scorers (`gsm8k_depth.py`, `gsm8k_steps_per_pass.py`, `cot_route_score.py`) on this
branch reproduces the stored outputs exactly; `prefix_sub_score.py` and `epoch_hops_score.py` reproduce every point
estimate, with bootstrap intervals that move slightly because the inputs for models the paper does not use are on the
archive branch.

## 3. Training

[`models.md`](models.md) lists each model's run record, whose `notes.md` holds the exact launch command and
`eval_command.txt` the evaluation. In outline:

- **CODI models** (RunPod A40, about 10 hours each): `scripts/pod/launch_stab_arm.sh` creates the pod, checks the data
  hashes, runs a smoke test and starts `scripts/pod/codi_stab_arm.sh`, which trains for 12 epochs, evaluates every
  checkpoint on validation, selects one and evaluates it once on test. `scripts/pod/pair_watcher.py` on the laptop pulls
  the results and deletes the pod. Variants are flags: `ARM_EXTRA="--rule_gate True"` (rule-gated),
  `"--step_decoder True"` (SIM-CODI), `"--pause_latents True"` (pause token); `SRC_DATA`/`HASH_CFG` choose the start-last
  data. Leak checks before launch: `scripts/check_rule_gate.py`, `scripts/check_pause.py`, `scripts/check_step_decoder.py`,
  `scripts/check_codi_padding.py`. [`TRAINING_PROTOCOL.md`](TRAINING_PROTOCOL.md) fixed the recipe, selection rule and
  analyses before each run (sections 10-15).
- **Coconut models** (H100): `scripts/pod/coconut_v2.sh <cot|coconut> <config name> <seed>` with the configs in
  `configs/synthetic/`, then `coconut_v2.sh select` and `coconut_v2.sh test`. SIM-Coconut uses the InternLM/SIM-CoT fork
  (`COCONUT_DIR`) and `configs/synthetic/pilot_k8_simcot_c1m6.yaml`.
- **CoT reference**: `scripts/train_synthetic.py --method explicit_cot` (command in record 20261013-052904).
- **Evaluation** of a CODI checkpoint: `scripts/eval_synthetic_codi.py --ckpt_dir <checkpoint> --num_latent 6
  --fix_attn_mask True --pad_invariant True --include_last_cot False` (`--num_latent 0` for CODI-0); Coconut:
  `scripts/eval_synthetic_coconut.py`. Both write a run record with `RunRecord.save`, and `scripts/rebuild_index.py`
  regenerates `results/INDEX.md` and `results/EXPERIMENTS.md`.

## Old paths

Run records and the pre-registration log were written before the repository was tidied, so they name scripts by their
original paths. The scripts are unchanged apart from paths and the removal of code for analyses the paper does not use.

| Path in older notes | Current path |
|---|---|
| `scripts/necessity/<name>.py` | `scripts/analysis/<name>.py` |
| `scripts/necessity/paper_figures.py` | `scripts/figures/paper_figures.py` |
| `scripts/codi_null_audit/{harness,rc,b1_grad}.py` | `scripts/analysis/` |
| `scripts/codi_null_audit/prereg/t15_rc_route_split.py`, `codi_audit_artifacts/t15_rc_route_split.py` | `scripts/analysis/route_split_rulechain.py` |
| `scripts/codi_null_audit/prereg/run_guarded.sh` | `scripts/analysis/run_guarded.sh` |
| `scripts/codi_null_audit/prereg/t_predictions.md` | `docs/preregistration.md` |
| `codi_audit_artifacts/b27_gated_decoder.py`, `a29_gated_decoder.py` | `scripts/analysis/gated_decoder.py`, `gated_decoder_tables.py` |
| `codi_audit_artifacts/<t-number>/` (outputs) | `artifacts/<t-number>/` (the files the paper uses) |
| `TRAINING_PROTOCOL.md`, `SIMCOT_PILOT.md` | `docs/` |
| `EXPERIMENTS.md` | `results/EXPERIMENTS.md` |

Scripts and outputs for analyses the paper does not use (for example t1-t25, t34, t35, t38, t40, t43-t52, t56-t58) are on
the [`archive/full-research-log`](https://github.com/ethankimm/ai-capstone/tree/archive/full-research-log) branch.
