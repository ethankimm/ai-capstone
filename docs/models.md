# Models

All models are GPT-2 small (124M parameters, 12 layers). Each was trained once, or is a released checkpoint, and each
RuleChain model was evaluated once on the test split with the checkpoint selected on validation. The names match Table 7
of the paper; the key is the name the scripts use (`hops.py <key>`, `paper_figures.py`).

## RuleChain models trained for the paper

Test accuracy is on 500 test items per chain length; the full per-length numbers, the selection sweep and the exact
evaluation command are in each run record (`manifest.json`, `notes.md`, `eval_command.txt` where it was saved).

| Paper name | Key | Recipe | Data | Run record (training + test) | Checkpoint | Test accuracy, L = 1-7 |
|---|---|---|---|---|---|---|
| CODI (start last) | `startlast` | standard CODI, 6 latents, stabilized recipe | start last, L1-7 | [20261106-083843](../results/20261106-083843_codi_v2-l1to7w-startlast-depth2-codi/notes.md) | `codi_runs_l1to7w_startlast/codi/run/checkpoint-17820` | 1.00 1.00 .48 .31 .16 .12 .07 |
| CODI (stabilized) | `stab` | standard CODI, lr 2e-3, Adam beta2 .98, eps 1e-6, grad clip 1.0 | start first, L1-7 | [20261105-044444](../results/20261105-044444_codi_v2-l1to7w-stab-depth2-codi/notes.md) | `codi_runs_l1to7w_stab/codi/run/checkpoint-17820` | 1.00 .99 .85 .73 .60 .41 .23 |
| CODI (relay) | `relay` | standard CODI, lr 3e-3 (round-1 recipe) | start first, L1-7 | [20261103-193425](../results/20261103-193425_codi_v2-l1to7w-depth2-codi/notes.md) | `codi_runs_l1to7w_codi/checkpoint-17820` | 1.00 1.00 .99 .86 .65 .43 .26 |
| Coconut | `coconut_rc` | Coconut, c = 1, M = 6, from the CoT model below | start first, L1-12 | [20261102-022150](../results/20261102-022150_coconut_v2-depth2-gpt2_depth2_coconut_c1m6/notes.md) | `rulechain-checkpoints/gpt2_depth2_coconut_c1m6/checkpoint_10` | .98 .28 .12 .06 .05 .03 .05 |
| Rule-gated CODI | `gated` | start-last CODI plus `--rule_gate True` (each latent pass attends only to its own rule) | start last, L1-7 | [20261107-204814](../results/20261107-204814_codi_v2-l1to7w-startlast-gated-depth2-codi/notes.md) | `codi_runs_l1to7w_startlast_gated/codi/run/checkpoint-17820` | 1.00 1.00 1.00 1.00 1.00 1.00 .98 |
| SIM-CODI | `sim` | start-last CODI plus `--step_decoder True` (SIM-CoT step loss) | start last, L1-7 | [20261107-225603](../results/20261107-225603_codi_v2-l1to7w-startlast-sim-depth2-codi/notes.md) | `codi_runs_l1to7w_startlast_sim/codi/run/checkpoint-16335` | 1.00 1.00 1.00 1.00 1.00 1.00 1.00 |
| SIM-CODI (start first) | `simsf` | as SIM-CODI | start first, L1-7 | [20261108-130905](../results/20261108-130905_codi_v2-l1to7w-sim-depth2-codi/notes.md) | `codi_runs_l1to7w_sim/codi/run/checkpoint-17820` | 1.00 .99 1.00 .99 1.00 .97 .95 |
| SIM-Coconut | `simcoconut_rc` | Coconut plus SIM-CoT step loss, c = 1, M = 6 (InternLM/SIM-CoT code) | start first, L <= 8, 25,000 items (`depth2_k8`) | [20261104-144235](../results/20261104-144235_coconut_v2-depth2-pilot_k8_simcot_c1m6/notes.md), [write-up](SIMCOT_PILOT.md) | `rulechain-checkpoints/pilot_k8_simcot_c1m6/checkpoint_26` | .99 .98 .94 .87 .79 .68 .01 |
| CODI-0 (start last) | `startlast0` | CODI recipe with zero latent passes | start last, L1-7 | [20261106-052644](../results/20261106-052644_codi_v2-l1to7w-startlast-depth2-codi0/notes.md) | `codi_runs_l1to7w_startlast/codi0/run/checkpoint-17820` | 1.00 .98 .23 .14 .08 .06 .05 |
| CODI-0 (start first) | `stab0` | as above, stabilized recipe | start first, L1-7 | [20261105-024111](../results/20261105-024111_codi_v2-l1to7w-stab-depth2-codi0/notes.md) | `codi_runs_l1to7w_stab/codi0/run/checkpoint-17820` | 1.00 .99 .86 .72 .56 .38 .24 |
| Pause-token CODI | `pause` | start-last CODI plus `--pause_latents True` (learned constant inputs, no loop) | start last, L1-7 | [20261108-182654](../results/20261108-182654_codi_v2-l1to7w-startlast-pause-depth2-codi/notes.md) | `codi_runs_l1to7w_startlast_pause/codi/run/checkpoint-17820` | 1.00 .99 .49 .17 .11 .06 .04 |

The relay model's own CODI-0 diverged during training
([20261103-174232](../results/20261103-174232_codi_v2-l1to7w-depth2-codi0-diverged/notes.md)), so the paper compares the
relay model with CODI-0 (start first), which was trained on the same data.

**Other models drawn in the figures.**

| Model | Role | Run record | Checkpoint | Test accuracy, L = 1-7 |
|---|---|---|---|---|
| CoT reference (start first) | writes every step; upper reference line | [20261013-052904](../results/20261013-052904_explicit_cot_v2-depth2-cot/notes.md) | not in the archives below | 1.00 at every L (L1-12) |
| CoT (Coconut stack) | initialization of plain Coconut and SIM-Coconut | [20261101-154307](../results/20261101-154307_explicit_cot_v2-depth2-coconutstack-cot-r2/notes.md) | `rulechain-checkpoints/gpt2_depth2_cot/checkpoint_3` | 1.00 |
| CODI, 40 epochs (round 1) | standard CODI trained longer, lr 3e-3; hop counts in t55 | [20261102-000204](../results/20261102-000204_codi_v2-depth2-gpt2_depth2_codi_bs64-sel/notes.md) | `rulechain-checkpoints/gpt2_depth2_codi_bs64/checkpoint-31280` | 1.00 1.00 .99 .76 .43 .23 .11 |
| CODI-0, 40 epochs (round 1) | its no-loop reference | [20261102-060537](../results/20261102-060537_codi_v2-depth2-gpt2_depth2_codi0/notes.md) | `rulechain-checkpoints/gpt2_depth2_codi0/checkpoint-29716` | 1.00 .99 .96 .76 .49 .24 .12 |

## Training recipes

- **CODI** models use zen-E/CODI at commit 2c23146 with the patches in `scripts/*.patch` (applied by
  `scripts/codi_setup.sh`): LoRA r 128 / alpha 32, projection 768, 6 latents, batch 64 x 2, bf16, seed 11, 12 epochs,
  cosine schedule, `--fix_attn_mask True --pad_invariant True --include_last_cot False`. The stabilized recipe (lr 2e-3,
  Adam beta2 .98, epsilon 1e-6, gradient clipping 1.0) is section 10 of [`TRAINING_PROTOCOL.md`](TRAINING_PROTOCOL.md);
  the rule gate (section 12), step decoder (section 13) and pause latents (section 15) are single flags on top of it.
  Launch: `scripts/pod/launch_stab_arm.sh` and `scripts/pod/codi_stab_arm.sh` (train, watchdog, validation sweep,
  selection, one test evaluation) on a RunPod A40.
- **Coconut** models use facebookresearch/coconut at commit 27273cb with the configs in `configs/synthetic/`, launched
  by `scripts/pod/coconut_v2.sh` on an H100 cluster. SIM-Coconut uses the InternLM/SIM-CoT Coconut fork at cd3291d with
  `scripts/simcot_explain_loss.patch`, without which the fork's `run.py` never computes the step loss.
- **Checkpoint selection** is by validation accuracy; [`TRAINING_PROTOCOL.md`](TRAINING_PROTOCOL.md) gives the rule.

## Released GSM8K checkpoints (audited, not trained)

| Paper name | Key | Source | Latents |
|---|---|---|---|
| CODI | `gsm8k_codi` | Hugging Face `zen-E/CODI-gpt2` | 6 |
| SIM-CODI | `gsm8k_sim` | Hugging Face `internlm/SIM_COT-GPT2-CODI`, saved as `grid_checkpoints/simcot_gpt2_codi` | 6 |
| Coconut | `gsm8k_coconut` | Hugging Face `connordilgren/gpt2-gsm8k-coconut` (Dilgren and Wiegreffe), `checkpoint_33` | 6 |
| SIM-Coconut | `gsm8k_simcoconut` | Hugging Face `internlm/SIM_COT-GPT2-Coconut`, saved as `grid_checkpoints/simcot_gpt2_coconut/checkpoint_28` | 10 |

## Where the weights are

Checkpoint paths above are relative to the workspace folder (see [`reproduce.md`](reproduce.md#workspace-layout)),
except `rulechain-checkpoints/`, which sits inside the repository folder and is not committed (set `RULECHAIN_CKPTS` to
move it). The trained weights are not in git: the nine CODI checkpoints are about 4 GB (`codi_checkpoints_weights.zip`,
one folder per run record, with each run's `manifest.json` and `eval_command.txt`), and the Coconut-stack and 40-epoch
checkpoints are in `rulechain-checkpoints/` with a `SHA256SUMS` file. Ask the authors for either archive. The released
GSM8K checkpoints download from Hugging Face.
