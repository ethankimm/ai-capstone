# Evidence map

This page lists each figure, table and quoted result in [the paper](../paper/paper.pdf), with what it rests on: the saved
output file in [`artifacts/`](../artifacts/) or [`results/`](../results/), the script that produced it, the run record that
logs the run, and the pre-registered prediction in [`preregistration.md`](preregistration.md). To check a number, run
`uv run python scripts/figures/paper_numbers.py`, which recomputes the quoted numbers from these files (95 checks) and prints each one
next to the paper's value.

**How to read the tables.** `A/` stands for `artifacts/`. A run record is named by its id; its `notes.md` holds the exact
command, the inputs and the results as they were logged at the time. Analysis ids such as t26 are pre-registration
numbers: search for them in [`preregistration.md`](preregistration.md). Older notes name scripts by their original paths;
[`reproduce.md`](reproduce.md#old-paths) maps them to the current layout.

## Figures

| Figure | Shows | Data | Script | Run record | Prereg |
|---|---|---|---|---|---|
| 1 `fig:schematic` | How the hop count works | none (a drawing) | `scripts/figures/paper_figures.py` `fig_schematic` | none | none |
| 2 `fig:accuracy` | (a) Test accuracy by chain length; (b) crossings when the start value is edited | (a) test records of each model ([`models.md`](models.md)); (b) `A/t31/<model>.json` (L2-6), `A/t41/<model>.json` (L7) | `paper_figures.py` `fig_depth_failure`; data from `scripts/analysis/hops.py` with `QUAL=own` (t31) and `LEVELS=7` (t41) | [20261112-120347 hop-count-own-answers](../results/20261112-120347_codi_v2-l1to7w-hop-count-own-answers/notes.md), [20261113-101920 deep-chain-hops](../results/20261113-101920_codi_v2-l1to7w-deep-chain-hops-crossing-split/notes.md) | t31, t41 |
| 3 `fig:readability` | Share of intermediate values readable at each refresh | RuleChain: `A/t26/rcread_<model>.json` (linear probes); GSM8K: `A/t26/sim_parallel_b.json` (SIM-CODI decoder), `A/t26/lens_gsm8k_codi.json` (logit lens) | `paper_figures.py` `fig_readability`; data from `scripts/analysis/rc_readability.py` (t29), `sim_parallel.py` (t28b), `gsm8k_lens.py` (t30) | [probe-readability-by-refresh](../results/20261112-060438_codi_v2-l1to7w-probe-readability-by-refresh/notes.md), [sim-readability-by-refresh](../results/20261112-060438_codi_gsm8k-released-sim-readability-by-refresh/notes.md), [lens-readability-by-refresh](../results/20261112-060438_codi_gsm8k-released-lens-readability-by-refresh/notes.md) | t28b, t29, t30 |
| 4 `fig:gsm8k-vs-rulechain` | Crossings by serial distance, GSM8K against RuleChain | `A/steps_per_pass/gsm8k_steps_per_pass.json`, `A/t31/{sim,startlast}.json` | `paper_figures.py` `fig_gsm8k_vs_rulechain`; data from `scripts/analysis/gsm8k_steps_per_pass.py` (re-analysis of the t31 GSM8K outputs, no separate record) | [20261112-120347 GSM8K own answers](../results/20261112-120347_codi_gsm8k-released-hop-count-own-answers-first-token/notes.md) | t31 |
| 5 `fig:rulechain-answer-distribution` | Answers are spread over 0-99 | the generated RuleChain data | `scripts/rulechain_stats.py` | none | none |
| 6 `fig:rule-mix` | Rule-type share by chain length | the generated RuleChain data | `scripts/rulechain_stats.py` | none | none |
| 7 `fig:all-models` | Figure 2 for every model | as Figure 2, plus `A/t37/hops.json` (SIM-Coconut), `A/t31/coconut_rc.json` (Coconut), `A/t55/r1.json` (40-epoch CODI) | `paper_figures.py` `fig_depth_failure_all` | as Figure 2, plus [t37](../results/20261112-211705_coconut_v2-rulechain-simcot-coconut-hops-hidden-path/notes.md), [t33](../results/20261112-120347_coconut_v2-rulechain-coconut-hop-count/notes.md), [t55](../results/20261124-152808_codi_rulechain-epoch-sweep-hop-count/notes.md) | t31, t33, t37, t41, t55 |
| 8 `fig:hops-by-s` | Crossings by the number of rules after the edit | `A/t31/<model>.json`, `A/t37/hops.json`, `A/t31/coconut_rc.json` | `paper_figures.py` `fig_hops_by_s` | as Figure 7 | t31, t33, t37 |
| 9 `fig:hops-vs-accuracy` | Crossings against accuracy at each chain length | as Figure 7 | `paper_figures.py` `fig_hops_vs_accuracy` | as Figure 7 | as Figure 7 |
| 10 `fig:route-split` | Which route an intermediate value takes to the answer (latent swaps) | `A/t15/<model>.json` | `paper_figures.py` `fig_route_split`; data from `scripts/analysis/route_split_rulechain.py` | [20261108-073431 route split, five models](../results/20261108-073431_codi_v2-l1to7w-route-split-five-models/notes.md), [20261108-190213 SIM-CODI start first](../results/20261108-190213_codi_v2-l1to7w-sim-route-split/notes.md) | t15, t21a |

The figure files are in [`paper/figures/`](../paper/figures/). The docstring of `paper_figures.py` repeats this mapping.
Figures 2, 7 and 9 also draw a CoT reference (record 20261013-052904) and the 40-epoch CODI and CODI-0 models (records
20261102-000204 and 20261102-060537); the 40-epoch hop counts come from t55.

## Tables

| Table | Shows | Source |
|---|---|---|
| 1 `tab:benchmarks` | RuleChain compared with GSM8K, ProntoQA, ProsQA and nocot-bench | The cited papers ([`bibliography.md`](bibliography.md)); RuleChain's properties come from `latentreasoning/tasks/synthetic_v2.py` |
| 2 `tab:rules` | The three rule types | `latentreasoning/tasks/synthetic_v2.py` (`sample_rule`); counts of distinct rules recomputed in `paper_numbers.py` |
| 3 `tab:filters` | Identity, attractor and order filters | `latentreasoning/tasks/synthetic_v2.py`; rejection rates from `scripts/rulechain_stats.py` |
| 4 `tab:baselines` | Shortcut solvers score near chance | `scripts/shortcut_baselines.py` (reproduces every cell) |
| 5 `tab:rule-swap-pooled`, 6 `tab:rule-swap-models` | Accuracy change when one rule is replaced by another type | `A/rule_swap/aggregate.json` (`pooled`: Table 5; `models`: Table 6), pooled from `A/rule_swap/<model>/summary.json` by `scripts/analysis/rule_swap_aggregate.py`; pairs and Coconut-stack answers from `rule_swap.py`, CODI answers from `rule_swap_inputs.py` and `rule_swap_codi.sh`; record [20261129-165234 rule-type swap](../results/20261129-165234_codi_v2-rulechain-rule-type-swap/notes.md) |
| 7 `tab:models` | The models | [`models.md`](models.md) (run records, checkpoints, flags) |
| 8 `tab:gsm8k-hops` | Mean crossings of the four released GSM8K checkpoints by labeled distance | `results/20261114-040437_codi_gsm8k-serial-depth-reanalysis/manifest.json` (`metrics.extra.strict.models.<m>.hops_by_serial_s`), from `scripts/analysis/gsm8k_depth.py` (t42) over the t31 and t36 hop counts |
| 9 `tab:placebo` | Placebo pairs leave the answer unchanged | `A/placebo/<model>[_multi]/summary.json` (`all.drift`, `all.nonzero_hops`, `all.power_drift_rate`), from `scripts/analysis/placebo_donor.py` (SIM-Coconut) and `placebo_donor_codi.py` (CODI models); record [20261202-163100 placebo control](../results/20261202-163100_codi_v2-rulechain-placebo-control/notes.md). **The saved outputs do not match the table for start-last CODI and the relay model** (open item 8) |

## Results quoted in the text

`paper_numbers.py` covers each of these; the list says where the number comes from.

**Section 5.1, the hop count recovers a known number of crossings.** Rule-gated CODI's hop count equals the number of
rules after the edit minus one on all 1,304 rule-edit pairs: `A/t26/gated.json` (t26, correct pairs, L2-6), record
[hop-count-six-models](../results/20261112-060438_codi_v2-l1to7w-hop-count-six-models/notes.md). The placebo check ("0 on
2,999 of 3,000 pairs across five models") is from `A/placebo/` (record [20261202-163100 placebo control](../results/20261202-163100_codi_v2-rulechain-placebo-control/notes.md)); the saved
outputs give 2,794 of 2,813 (open item 8).

**Section 5.2, accuracy.** All accuracies are from the test records listed in [`models.md`](models.md), 500 items per
chain length, each evaluated once on the checkpoint selected on validation.

**Section 5.3, crossings.** Start-value edits from `A/t31/<model>.json` (L2-6, t31) and `A/t41/<model>.json` (L7, t41);
plain Coconut from `A/t31/coconut_rc.json` (t33); SIM-Coconut from `A/t37/hops.json` (t37). Wrong-answer pairs are in the
same files (fields `R_right`, `D_right`).

**Section 5.4, readability.** Linear probes `A/t26/rcread_<model>.json` (t29). The claim that rule-gated CODI's values also
read at 1.00 by the untrained logit lens is from
[20261107-211610 gated decoder control](../results/20261107-211610_codi_v2-l1to7w-startlast-gated-decoder-control/notes.md)
(`predictions.jsonl` holds the probe and lens reads per item; script `scripts/analysis/gated_decoder.py`). The relay model's
values: `A/t26/rcread_relay.json`.

**Section 5.5 and Appendix D, GSM8K.** Crossings at serial depth 2, 3 and 4: `A/steps_per_pass/gsm8k_steps_per_pass.json`.
The 201 items of serial depth 4 or more and the latent accuracy by depth (.58, .32, .24): record
[20261114-040437](../results/20261114-040437_codi_gsm8k-serial-depth-reanalysis/notes.md) (t42, `gsm8k_depth.py`, which
takes each item's correctness from `A/t39/` and its crossings from `A/t31/` and `A/t36/`). The within-item slopes:
+.84 [+.59, +1.26] from any step using the edited number, record
[20261124-152808 model CoT route](../results/20261124-152808_codi_gsm8k-model-cot-route-depth/notes.md)
(`scripts/analysis/gsm8k_anyuse_distance.py`); +.16 from a single labeled step, `A/steps_per_pass/gsm8k_steps_per_pass.json`;
+.88 [+.63, +1.18] from the model's own written solution, `A/t54/score.json` (t54, `cot_route.py` then
`cot_route_score.py`). Later edits entering the loop later: `A/t53/score.json` (t53, `prefix_sub.py` then
`prefix_sub_score.py`), record [prefix substitution](../results/20261124-152808_codi_prefix-substitution-entry-point/notes.md).
The CoT accuracy by depth (.59, .42, .25) is recomputed from `A/t54/codi.json` and the GSM8K test set. Decoder and lens
readability: `A/t26/sim_parallel_b.json` and `A/t26/lens_gsm8k_codi.json`.

**Appendix D, route split.** RuleChain: `A/t15/<model>.json` at L = 4 (t15). Released GSM8K CODI and SIM-CODI (.85 and
.83 with all latents swapped): records
[20261108-232438](../results/20261108-232438_codi_gsm8k-released-codi-route-split-all-sites/notes.md) and
[20261108-232437](../results/20261108-232437_codi_gsm8k-released-sim-route-split-all-sites/notes.md)
(`scripts/analysis/sim_gsm8k.py route`).

**Section 6, gradient through the latents.** "Only 1-6% passes through them until the learning rate has decayed": record
[20261105-074801 CODI null audit](../results/20261105-074801_codi_v2-l1to7w-codi-null-audit/notes.md), script
`scripts/analysis/b1_grad.py`.

**Section 4 and Appendices A-B, RuleChain itself.** The generator is `latentreasoning/tasks/synthetic_v2.py` (version
2.0.0, seed 5980); the data hashes are in `configs/synthetic/`. Shortcut baselines: `scripts/shortcut_baselines.py`. Rule
mix, answer distribution and filter rejection rates: `scripts/rulechain_stats.py`.

## Open items: paper text that the saved outputs do not support exactly

Checked on 2026-12-05 against the Milestone 5 draft (`paper/paper.tex`). Each item gives the paper's wording and what
the data say.

1. **Data counts (Section 4).** The paper says "100,000 training items, 2,000 validation items and 500 test items per
   chain length" (Related Work also says "100,000 items per chain length"). The generated `synthetic_data_v2/depth2` set
   has 100,000 training and 2,000 validation items **in total** over L = 1-12, and 500 test items per length. The CODI
   models were trained on `synthetic_data_v2_l1to7w` (190,000 training items: 10,000 each at L = 1-3 and 40,000 each at
   L = 4-7) with 2,000 validation items.
2. **Start value range (Section 4).** The paper says start values lie in 0-99; the generator draws them from 1-99
   (`rng.randint(1, VALUE_MAX)` in `synthetic_v2.py`). Intermediate values can be 0.
3. **"Never more than .01 above" (Section 5.2).** Start-last CODI at length L minus the pause-token model at L - 1 is +.012
   at L = 6 and +.016 at L = 7 (test records).
4. **Order filter (Appendix B.2).** The text says longer chains almost always change their answer when shuffled. The order
   filter rejects .44 of candidate chains at L = 2, .64 at L = 3, .49 at L = 5, .37 at L = 6, .20 at L = 8 and .13 at L = 12
   (`scripts/rulechain_stats.py`), so the statement holds from about L = 8.
5. **Rule-gated CODI at L = 7.** "All 1,304 rule-edit pairs" is the t26 set (correct pairs, L = 2-6). Over every pair whose
   answers differ, L = 2-6 still gives 1,578 of 1,578, but at L = 7 only 80 of 551 rule edits have exactly s - 1
   crossings; the rest have one fewer (`A/t41/gated.json`). The paper does not claim L = 7, but it does not restrict the
   statement either.
6. **Readability "<= .07 at d - 1" (Section 5.4)** holds for d = 1-4, the depths Figure 3 plots; SIM-CODI at d = 5 reads .11
   (small n).
7. **Figures 2, 7 and 9** draw a CoT reference line and the 40-epoch CODI and CODI-0 models, which the text does not
   mention.
8. **Placebo control (Section 5.1, Appendix E, Table 9).** The paper says the hop count is 0 on "2,999 of 3,000 pairs
   across five models", that the answer with A's latents is B's on all 300 pairs of every model, and that B's answer
   changes on all 300 pairs of every model when it gets an unrelated question's latents. The saved outputs
   (`A/placebo/`, record 20261202-163100) match the drift and hop-count columns for SIM-Coconut, rule-gated CODI and
   SIM-CODI, but not for plain CODI. Start-last CODI has 213 and 200 qualified pairs (it is weak at L = 4-6), its answer
   moves on 3 and 5 pairs, and its hop count is above 0 on 4 and 8. The relay model's answer moves on 1 and 1 pairs,
   with hop counts above 0 on 2 and 4. The power check is .955-.983 for every CODI model, rule-gated CODI and SIM-CODI
   included (1.00 for SIM-Coconut). Over the ten runs the hop count is 0 on 2,794 of 2,813 pairs, and the answer moves
   on 10 of them. Start-last CODI with every untaken constant edited also misses the pass rule set before the CODI runs
   (upper 95% bound on drift .0572, rule: below .05; `preregistration.md`, "Validity tests").
