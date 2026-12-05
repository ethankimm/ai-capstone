# Do Latent Reasoning Models Chain Serial Computation?

Research package for the CIS 5980 capstone paper by Henning Lindig, Kevin Nguyen and Ethan Kim (University of Pennsylvania,
Fall 2026). This repository contains the paper, the code that trained and audited the models, the saved analysis outputs
behind every figure and table, and the run records that log each training run and analysis.

**Paper:** [`paper/paper.pdf`](paper/paper.pdf) (source: [`paper/paper.tex`](paper/paper.tex))

## The question

A transformer can do only a limited number of dependent steps in one forward pass, so long computations normally have to
be written out as a chain of thought, where a monitor can read them. Latent reasoning models such as Coconut and CODI
instead feed each pass's final hidden state back in as the next input (a *latent*), so serial computation could in
principle continue without any text. We ask how far current latent reasoning models actually chain serial computation
through their latents.

## Method in one picture

<img src="docs/img/hop_count_schematic.png" width="560" alt="The hop count: question B is run with question A's latents, then refreshed with the latents each run produced, until the answer becomes B's.">

The **hop count** changes one number in a question (A to B) and counts how many latents the change must pass through, one
after another, before the model's answer changes. Each step through a latent (a *loop crossing*) adds at most one forward
pass of serial computation. **RuleChain** is a synthetic task whose serial depth equals its number of rules (a start value
and *L* conditional rules applied in order), so the right number of crossings is known in advance.

## Main result

![Accuracy and crossings by chain length](docs/img/depth_failure.png)

- On eight GPT-2 small models trained on RuleChain, the **standard Coconut and CODI recipes use zero to two crossings
  whatever the chain length** (panel b, dashed), and they lose accuracy on longer chains instead of crossing more (panel a).
  They extend the single-pass reach of matched no-loop models (dotted) by at most about one rule.
- **Models with per-step structure** (a per-step attention mask, *rule-gated CODI*, or SIM-CoT's step loss, *SIM-CODI*)
  **use one crossing per rule** up to their six latents and stay accurate (solid). Each intermediate value becomes readable
  from the latents only once its crossings exist ([`docs/img/readability.png`](docs/img/readability.png)).
- Released GSM8K checkpoints of CODI and Coconut use about two crossings; SIM-CoT checkpoints produce longer chains. GSM8K
  is too shallow (201 of 1,319 test items need four or more dependent steps) to show whether chaining continues.

## What is where

| Folder | Contents |
|---|---|
| [`paper/`](paper/) | The paper (LaTeX source, bibliography, PDF) and all ten figures |
| [`docs/evidence.md`](docs/evidence.md) | **Start here to check a claim:** each figure, table and quoted number, with the output file, the script and the run record behind it |
| [`docs/bibliography.md`](docs/bibliography.md) | The 39 cited works, grouped by the role they play in the paper, with one-line notes and links |
| [`docs/models.md`](docs/models.md) | Every model: training recipe, run record, checkpoint, evaluation flags and test accuracy |
| [`docs/reproduce.md`](docs/reproduce.md) | How to regenerate the data, train the models, rerun each analysis and rebuild the figures |
| [`docs/preregistration.md`](docs/preregistration.md) | Predictions written down before each analysis was run (the "t-numbers", e.g. t26, t31) |
| [`docs/TRAINING_PROTOCOL.md`](docs/TRAINING_PROTOCOL.md), [`docs/SIMCOT_PILOT.md`](docs/SIMCOT_PILOT.md) | The training runbook, fixed before each run, and the write-up of the SIM-Coconut run |
| [`artifacts/`](artifacts/) | Saved analysis outputs (JSON) that the figures and numbers are computed from |
| [`results/`](results/) | One run record per training run or analysis: `manifest.json`, `notes.md`, per-item `predictions.jsonl` |
| [`scripts/`](scripts/) | Data generation, training and evaluation, analyses (`scripts/analysis/`) and figures (`scripts/figures/`) |
| [`latentreasoning/`](latentreasoning/) | Small Python package: the RuleChain generator, GSM8K-Aug loader, scoring and the run-record schema |
| [`configs/`](configs/) | Training configs and the SHA-256 hashes of the generated data |
| [`tests/`](tests/) | Unit tests (no GPU needed), including the data-hash check |

## Check the paper without a GPU

Everything below runs on a laptop in a few seconds from the saved outputs in this repository.

```bash
uv sync --extra viz --extra dev                 # Python 3.12, installs numpy, matplotlib, pytest
uv run python scripts/figures/paper_numbers.py  # recompute every number quoted in the paper, next to the paper's value
uv run python scripts/figures/paper_figures.py  # redraw the figures into paper/figures/
uv run pytest                                   # unit tests
cd paper && tectonic paper.tex                  # rebuild the PDF (any LaTeX distribution with biber/bibtex works)
```

`paper_numbers.py` prints one line per claim with `ok` or `CHECK`; [`docs/evidence.md`](docs/evidence.md) explains the
claims that do not match the saved outputs exactly. Two scripts regenerate the RuleChain statistics and the shortcut
baselines; they need the generated data (one command, see [`docs/reproduce.md`](docs/reproduce.md#1-data)).

Rerunning the analyses themselves (hop counts, probes, latent swaps) needs the model checkpoints and the patched CODI
code; [`docs/reproduce.md`](docs/reproduce.md) walks through it. The analyses ran on an Apple-silicon laptop (MPS);
training ran on single RunPod A40s and on an H100 cluster.

## How the evidence trail works

Every training run and every analysis has a **run record** in [`results/<run_id>/`](results/): `manifest.json` holds the
numbers, `notes.md` says what was run, why, with which command, and what came out (including failed and null runs), and
`predictions.jsonl` holds one line per item. Analyses carry a **t-number** (t15, t26, t31, ...) that links the
pre-registered prediction in [`docs/preregistration.md`](docs/preregistration.md), the script, the output folder in
[`artifacts/`](artifacts/) and the run record. [`docs/evidence.md`](docs/evidence.md) follows that chain for each element of
the paper.

## Project history

The project began as "Do Different Latent Scratchpads Think Alike?", a comparison of filler tokens, CODI, recurrent depth
and explicit chain of thought on GSM8K-Aug. Early results showed that CODI's latents on our tasks carried little serial
computation, which turned the question into the one this paper answers. `main` holds only what the final paper uses. The
complete history, with every exploratory run, abandoned direction, working note and the original proposal, is on the
branch [`archive/full-research-log`](https://github.com/ethankimm/ai-capstone/tree/archive/full-research-log).

## Citation

```bibtex
@misc{lindig2026latentserial,
  title  = {Do Latent Reasoning Models Chain Serial Computation?},
  author = {Lindig, Henning and Nguyen, Kevin and Kim, Ethan},
  year   = {2026},
  note   = {CIS 5980 capstone, University of Pennsylvania},
  url    = {https://github.com/ethankimm/ai-capstone}
}
```
