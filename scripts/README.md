# Scripts

Grouped by stage. Commands for each are in [`docs/reproduce.md`](../docs/reproduce.md). Scripts marked *CODI venv* run in
the patched CODI checkout's environment (torch 2.7, transformers 4.52); the rest run with `uv run python`.

## Figures and numbers (`figures/`)

| Script | Does |
|---|---|
| `figures/paper_figures.py` | Draws Figures 1-4 and 7-10 of the paper from `artifacts/` and `results/`; its docstring maps each figure to its inputs |
| `figures/paper_numbers.py` | Recomputes the numbers quoted in the paper and prints them next to the paper's values |

## Data

| Script | Does |
|---|---|
| `../latentreasoning/tasks/synthetic_v2.py` | The RuleChain generator (`python -m latentreasoning.tasks.synthetic_v2 --task depth2 --out ...`) |
| `make_rulechain_levels.py` | RuleChain restricted to L1-7 with per-length training counts (the CODI models' data) |
| `make_rulechain_startlast.py` | The same items with the start value after the rules |
| `make_pilot_k8.py` | L <= 8, 25,000 training items (SIM-Coconut's data) |
| `check_data_hashes.py` | Verifies generated files against `configs/synthetic/*_sha256.json` |
| `rulechain_stats.py` | Rule mix, answer distribution and filter rejection rates (Figures 5-6, Appendices A-B) |
| `shortcut_baselines.py` | Shortcut solvers that skip rules (Table 4) |

## Training and evaluation

| Script | Does |
|---|---|
| `codi_setup.sh` | Clones zen-E/CODI at the pinned commit into its own venv |
| `codi_*.patch`, `simcot_explain_loss.patch` | Our changes to CODI: RuleChain data (`codi_synthetic`), dataset streaming, model fixes, the rule gate, the SIM-CoT step decoder, pause latents, zero-loss logging. `simcot_explain_loss.patch` wires SIM-CoT's step loss into training in the InternLM/SIM-CoT Coconut fork (@ cd3291d), whose released `run.py` never computes it |
| `check_codi_padding.py`, `check_rule_gate.py`, `check_step_decoder.py`, `check_pause.py` | Pre-launch checks of padding, the rule gate, the step decoder and the pause control on real checkpoints (*CODI venv*) |
| `eval_synthetic_codi.py` | Per-length test evaluation of a RuleChain CODI checkpoint; writes a run record (*CODI venv*) |
| `eval_synthetic_coconut.py`, `coconut_common.py`, `swap_random_coconut.py`, `parse_levels.py` | The same for Coconut-stack checkpoints, with shared loading code |
| `eval_codi.py`, `diagnose_codi_latents.py`, `decode_patch_codi.py` | CODI inference helpers imported by the analyses (pad-invariant positions, question encoding) (*CODI venv*) |
| `train_synthetic.py`, `synthetic_common.py`, `train_explicit_cot.py`, `train_filler_tokens.py` | Trainer for the CoT reference model on RuleChain, and the GSM8K-Aug trainers it builds on |
| `depth_curve.py` | Accuracy-by-length curves and paired McNemar tests, used by the evaluation scripts |
| `coconut_timing.py` | Projects a Coconut run's time and cost from a short timing run |
| `pod/launch_stab_arm.sh`, `pod/codi_stab_arm.sh`, `pod/codi_arm_smoke.sh`, `pod/codi_l4to7.sh` | Launch and run one CODI model on a RunPod pod: smoke test, training, validation sweep, selection, one test evaluation |
| `pod/pair_watcher.py`, `pod/divergence_watchdog.py`, `pod/sync_loop.sh`, `pod/pull_artifacts.sh` | Laptop- and pod-side safeguards: pull results, stop diverging runs, verify checksums, delete finished pods |
| `pod/coconut_v2.sh`, `pod/coconut_watch.py` | Coconut-stack training, selection and test on a GPU machine, with early stopping |

## Analyses (`analysis/`, *CODI venv* unless noted)

| Script | t-number | Does |
|---|---|---|
| `adapters.py` | | One interface to every audited model: the RuleChain CODI checkpoints, released GSM8K CODI and SIM-CODI, and Coconut-format checkpoints |
| `harness.py`, `rc.py` | | CODI loading and RuleChain parsing shared by the analyses |
| `hops.py` | t26, t31, t33, t36, t37, t41, t55 | **The hop count**: runs M_0 ... M_K on minimal pairs and records the first refresh from which the answer is B's |
| `rc_readability.py` | t29 | RuleChain readability by refresh with linear probes |
| `sim_parallel.py` | t28b | GSM8K readability by refresh with the released SIM-CODI's step decoder |
| `gsm8k_lens.py` | t30 | GSM8K readability by refresh with the logit lens |
| `route_split_rulechain.py` | t15 | Latent swaps on RuleChain: full, recurrent input only, attention only (Figure 10) |
| `sim_gsm8k.py` | t22 | The same on released GSM8K CODI and SIM-CODI |
| `gated_decoder.py`, `gated_decoder_tables.py` | | Probe and logit-lens reads of rule-gated CODI's latents (Section 5.4) |
| `b1_grad.py` | | Share of the training gradient that flows through the latents (Section 6) |
| `gsm8k_long_twins.py` | t27a | Builds GSM8K minimal pairs with the edit far from the answer (no model; `uv run`) |
| `gsm8k_hidden.py` | t39 | Per-item answers of the released GSM8K models |
| `gsm8k_depth.py`, `gsm8k_depth_within.py` | t42 | Serial depth of each GSM8K item from its gold solution; crossings and accuracy by depth (offline) |
| `gsm8k_steps_per_pass.py` | | Crossings by serial distance on GSM8K (Figure 4; offline) |
| `gsm8k_anyuse_distance.py` | t54 | Within-item slopes from any step that uses the edited number (offline) |
| `placebo_donor.py`, `placebo_donor_codi.py` | | Placebo control for the hop count (Section 5.1, Appendix E): SIM-Coconut (Coconut-stack environment) and the CODI models |
| `rule_swap.py`, `rule_swap_inputs.py`, `rule_swap_codi.sh`, `rule_swap_codi_predict.py`, `rule_swap_score.py`, `rule_swap_aggregate.py` | | Rule-type swap (Appendix B.1): build the pairs and answer them with the Coconut stack (Coconut-stack environment), answer them with each CODI model, score, and pool (`rule_swap_inputs.py` and `rule_swap_aggregate.py` are offline; `uv run`) |
| `cot_route.py`, `cot_route_score.py` | t54 | Edit distances read from the model's own written CoT |
| `prefix_sub.py`, `prefix_sub_score.py` | t53 | Installs B's latents up to a refresh to find where the edit enters the loop |
| `epoch_hops_score.py` | t55 | Scores the hop count of the 40-epoch CODI (offline) |
| `run_guarded.sh` | | Runs one job with MPS memory capped and stops it if swap grows (macOS) |

## Records

| Script | Does |
|---|---|
| `rebuild_index.py` | Regenerates `results/INDEX.md` and `results/EXPERIMENTS.md` from the run records |
