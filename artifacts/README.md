# Analysis outputs

The JSON files the paper's figures and numbers are computed from, one folder per pre-registered analysis (t-number, see
[`docs/preregistration.md`](../docs/preregistration.md)). `scripts/figures/paper_figures.py` and
`scripts/figures/paper_numbers.py` read only these files and the run records in [`results/`](../results/), so the whole
paper can be checked without a model. [`docs/reproduce.md`](../docs/reproduce.md#2-analyses) gives the command that writes
each file, and [`docs/evidence.md`](../docs/evidence.md) says which figure or number uses it.

Model keys: `gated` rule-gated CODI, `sim` SIM-CODI, `simsf` SIM-CODI (start first), `startlast` CODI (start last),
`relay` CODI (relay), `stab` CODI (stabilized), `coconut_rc` plain Coconut on RuleChain, `gsm8k_<m>` released GSM8K
checkpoints ([`docs/models.md`](../docs/models.md)). The two validity-test folders, `placebo/` and `rule_swap/`, have no
t-number and also use `simcoconut` (SIM-Coconut), `coconut` (plain Coconut), `startlast0` and `stab0` (the two CODI-0
models) and `pause` (pause-token CODI).

| Folder | Files | Contents | Written by | Run record |
|---|---|---|---|---|
| `t15/` | `<model>.json` | Route split on RuleChain: for L = 3-5 and each latent, the share of answers that follow a donor when its latent is swapped in fully, through the recurrent input only, or through attention only (`res.both_<j>`, `input_<j>`, `kv_<j>`, `both_all`, `kv_all`) | `scripts/analysis/route_split_rulechain.py` | 20261108-073431, 20261108-190213 |
| `t22/` | `gsm8k_twin_candidates.json` | 1,471 GSM8K minimal pairs (one number changed, gold answer recomputed) | `latentreasoning.data.minimal_pairs`, record 20260927-004340 (archive branch) | none on this branch |
| `t26/` | `<model>.json` | Hop count on RuleChain, pairs the model answers correctly (L = 2-6); one entry per pair with `level`, `edit`, `s` (rules between the edit and the answer), the answer after each refresh `A`, whether it is B's (`follows`) and `hops` | `scripts/analysis/hops.py` (`QUAL=gold`) | 20261112-060438 hop-count-six-models |
| | `gsm8k_{codi,sim}.json`, `long_gsm8k_{codi,sim}.json` | The same on GSM8K; the GSM8K readability runs take their pairs from these files | `hops.py` | 20261112-060438 gsm8k hop-count |
| | `gsm8k_long_twins.json` | 1,305 more GSM8K pairs with the edit at least four steps before the answer (t27a) | `scripts/analysis/gsm8k_long_twins.py` | none (deterministic, no model) |
| | `rcread_<model>.json` | RuleChain readability by refresh with linear probes (t29): per depth `d`, the share of B's values readable at each refresh (`B`), A's old values (`A`), and the chance rate | `scripts/analysis/rc_readability.py` | 20261112-060438 probe-readability-by-refresh |
| | `sim_parallel_b.json` | GSM8K readability with the released SIM-CODI's step decoder (t28b) | `scripts/analysis/sim_parallel.py` | 20261112-060438 sim-readability-by-refresh |
| | `lens_gsm8k_codi.json` | GSM8K readability with the logit lens on released CODI (t30) | `scripts/analysis/gsm8k_lens.py` | 20261112-060438 lens-readability-by-refresh |
| `t31/` | `<model>.json`, `coconut_rc.json` | Hop count on RuleChain over every pair whose answers differ, right or wrong (`R_right`, `D_right` per pair), L = 2-6; `coconut_rc` is t33 | `hops.py` (`QUAL=own`) | 20261112-120347 hop-count-own-answers, rulechain-coconut-hop-count |
| | `gsm8k_<m>.json`, `long_gsm8k_<m>.json` | The same on GSM8K for released CODI, SIM-CODI and Coconut, with first-token scoring (t32) | `hops.py` (`QUAL=own FIRST=1`) | 20261112-120347 GSM8K own answers (CODI, Coconut) |
| `t36/` | `gsm8k_simcoconut.json`, `long_...` | The same for the released SIM-Coconut (10 latents) | `hops.py` | 20261112-211705 simcot-coconut-hop-count |
| `t37/` | `hops.json` | Hop count of our RuleChain SIM-Coconut | `hops.py simcoconut_rc` | 20261112-211705 rulechain-simcot-coconut |
| `t39/` | `gsm8k_<m>.json` | Per-item outputs of the four released GSM8K models on all 1,319 test items; the paper uses only answer correctness (latent accuracy by serial depth) | `scripts/analysis/gsm8k_hidden.py` | 20261114-040437 (via t42) |
| `t41/` | `<model>.json` | Hop count at L = 7 | `hops.py` (`QUAL=own LEVELS=7`) | 20261113-101920 |
| `t53/` | `gsm8k_codi.json`, `score.json` | Prefix substitution on released CODI: where an edit enters the loop | `prefix_sub.py`, `prefix_sub_score.py` | 20261124-152808 prefix-substitution |
| `t54/` | `codi.json`, `sim.json`, `score.json` | The released models' own written CoT on GSM8K test, and hop slopes on distances read from it | `cot_route.py`, `cot_route_score.py` | 20261124-152808 model-cot-route |
| `t55/` | `r1.json`, `score.json` | Hop count of the 40-epoch CODI | `hops.py` with `CODI_CKPT`, `epoch_hops_score.py` | 20261124-152808 epoch-sweep |
| `placebo/` | `<model>[_multi]/summary.json`, `tables.md` | Placebo control (Section 5.1, Appendix E, Table 9) on `simcoconut`, `gated`, `sim`, `startlast`, `relay`: `summary.json` holds the pair counts, drift with its Wilson interval, placebo hop counts and the power check, overall (`all`) and by level, plus the answers after each refresh for every pair with a nonzero hop count (`nonzero_pairs`), as one-line JSON for scripts; `tables.md` is the readable view of the same numbers; `_multi` = every untaken constant edited. Not in git: the per-pair `pairs.json` (the two questions, the edited constants, the answer after each refresh; the CODI runs also keep the logits of the 100 number tokens), which the scripts write. The scripts call the paper's A and B "B" and "C" | `scripts/analysis/placebo_donor.py`, `placebo_donor_codi.py` | 20261202-163100 placebo-control |
| `rule_swap/` | `<model>/summary.json`; `aggregate.json`, `aggregate.md` | Rule-type swap (Appendix B.1, Tables 5-6): `summary.json` the change in accuracy per direction (one-line JSON for scripts); `aggregate.md` is the readable view, with the per-model table (Table 6) and the pooled table with 95% CIs (Table 5), and `aggregate.json` holds the same numbers for scripts. Not in git, written by the scripts: `simcoconut/pairs.json`, the 11,950 swap pairs every model answers (with SIM-Coconut's answers, from `rule_swap.py`), `coconut/pairs.json`, and each CODI model's answers (`preds.json`) | `rule_swap.py`, `rule_swap_inputs.py`, `rule_swap_codi.sh`, `rule_swap_score.py`, `rule_swap_aggregate.py` | 20261129-165234 rule-type-swap |
| `steps_per_pass/` | `gsm8k_steps_per_pass.json` | GSM8K crossings by serial distance and within-item slopes, from the t31 and t36 files | `scripts/analysis/gsm8k_steps_per_pass.py` | none (offline re-analysis) |

**Notes.**
- Files are copied unchanged from the analysis output folder (`codi_audit_artifacts/`) except that t15 files were renamed
  from `t15_<model>.json` to `<model>.json`.
- `t53/score.json` and `t55/score.json` also score models whose inputs are not on this branch (start-last and rule-gated
  CODI in t53, the epoch sweep in t55; the paper uses neither). Rerunning the scorer here reproduces every point estimate
  for the models the paper uses; bootstrap intervals move slightly because the scorer draws one random stream across all
  models.
- Outputs of analyses the paper does not use are on the archive branch.
- `placebo/` and `rule_swap/` are also copied unchanged, except that local folder prefixes were removed from the
  checkpoint and data paths in the `model`, `data` and `test` fields of the Coconut-stack `summary.json` files.
