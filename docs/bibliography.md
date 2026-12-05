# Bibliography

The 39 works the paper cites, grouped by the role they play in it, each with a note on what we take from it. The BibTeX
source is [`paper/sources.bib`](../paper/sources.bib) (it also holds entries the current draft does not cite). Every
arXiv link was checked against the arXiv listing on 2026-12-05.

## Why serial depth matters: chain-of-thought monitoring

| Work | What the paper uses it for |
|---|---|
| Baker et al. (2025), *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation*. [arXiv:2503.11926](https://arxiv.org/abs/2503.11926) | A CoT monitor catches reward hacking far more often than one that sees only actions: the motivation for keeping reasoning readable. |
| Emmons et al. (2025), *When Chain of Thought is Necessary, Language Models Struggle to Evade Monitors*. [arXiv:2507.05246](https://arxiv.org/abs/2507.05246) | When a task needs CoT, models struggle to hide their reasoning from a monitor; our argument rests on the same necessity. |
| Korbak et al. (2025), *Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety*. [arXiv:2507.11473](https://arxiv.org/abs/2507.11473) | Names latent reasoning as a threat to CoT monitorability; we measure how much serial computation that threat involves. |
| Ferreira et al. (2026), *Does Out-of-Sight Equal Out-of-Mind in CoT Monitorability?* [arXiv:2608.04928](https://arxiv.org/abs/2608.04928) | Finds monitorability depends more on task and access to internals than on whether reasoning is latent; does not account for the serial computation a task needs. |
| Turpin et al. (2023), *Language Models Don't Always Say What They Think*. NeurIPS. [arXiv:2305.04388](https://arxiv.org/abs/2305.04388) | CoT is often unfaithful; our argument needs only that deep computation appear in the text in some form. |
| Lanham et al. (2023), *Measuring Faithfulness in Chain-of-Thought Reasoning*. [arXiv:2307.13702](https://arxiv.org/abs/2307.13702) | As above. |
| Shah and Dragan (2026), *The Case for Reasoning Transparency*. Google DeepMind Institute essay. [link](https://institute.deepmind.com/essays/the-case-for-reasoning-transparency/) | The hop count and causally checked readouts supply part of the reasoning transparency they ask of developers (Discussion). |

## Limits on serial computation in one forward pass

| Work | What the paper uses it for |
|---|---|
| Li et al. (2024), *Chain of Thought Empowers Transformers to Solve Inherently Serial Problems*. ICLR. [arXiv:2402.12875](https://arxiv.org/abs/2402.12875) | Theory: a fixed-depth transformer can do only a bounded number of dependent steps; CoT lifts the bound. |
| Merrill and Sabharwal (2024), *The Expressive Power of Transformers with Chain of Thought*. ICLR. [arXiv:2310.07923](https://arxiv.org/abs/2310.07923) | The same limit, and how intermediate steps extend it. |
| Brown-Cohen et al. (2026), *Quantifying the Necessity of Chain of Thought through Opaque Serial Depth*. [arXiv:2603.09786](https://arxiv.org/abs/2603.09786) | Defines opaque serial depth; our single-pass reach is an empirical, task-specific version of it. |
| Yao et al. (2025), *Language Models Can Learn Implicit Multi-Hop Reasoning, but Only If They Have Lots of Training Data*. EMNLP. [arXiv:2505.17923](https://arxiv.org/abs/2505.17923) | Accuracy without CoT falls as dependent steps grow; layers needed grow with the number of hops. |
| Petty et al. (2024), *The Impact of Depth on Compositional Generalization in Transformer Language Models*. NAACL. [arXiv:2310.19956](https://arxiv.org/abs/2310.19956) | Deeper models combine learned operations better. |
| Saunshi et al. (2025), *Reasoning with Latent Thoughts: On the Power of Looped Transformers*. ICLR. [arXiv:2502.17416](https://arxiv.org/abs/2502.17416) | A model looped *n* times can simulate *n* steps of CoT: the capacity that latents provide in principle. |

## Latent reasoning methods we train and audit

| Work | What the paper uses it for |
|---|---|
| Hao et al. (2024), *Training Large Language Models to Reason in a Continuous Latent Space* (Coconut). [arXiv:2412.06769](https://arxiv.org/abs/2412.06769) | One of the two latent recipes; we train plain Coconut and SIM-Coconut and audit a released Coconut checkpoint. |
| Shen et al. (2025), *CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation*. EMNLP. [arXiv:2502.21074](https://arxiv.org/abs/2502.21074) | The other latent recipe; all our CODI models build on its code (zen-E/CODI). |
| Wei et al. (2025), *SIM-CoT: Supervised Implicit Chain-of-Thought*. [arXiv:2509.20317](https://arxiv.org/abs/2509.20317) | The per-step decoder loss behind SIM-CODI and SIM-Coconut, and two released checkpoints. |
| Geiping et al. (2025), *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. NeurIPS. [arXiv:2502.05171](https://arxiv.org/abs/2502.05171) | Recurrent-depth models, which add depth by reusing layers (related, not studied). |
| Goyal et al. (2024), *Think Before You Speak: Training Language Models With Pause Tokens*. ICLR. [arXiv:2310.02226](https://arxiv.org/abs/2310.02226) | Extra positions without a feedback loop; our pause-token control follows it. |
| Pfau et al. (2024), *Let's Think Dot by Dot: Hidden Computation in Transformer Language Models*. COLM. [arXiv:2404.15758](https://arxiv.org/abs/2404.15758) | Filler tokens, another way to add computation without feeding hidden states back. |

## Do latents carry computation? Interpretability of latent reasoning

| Work | What the paper uses it for |
|---|---|
| Dilgren and Wiegreffe (2026), *Are Latent Reasoning Models Easily Interpretable?* [arXiv:2604.04902](https://arxiv.org/abs/2604.04902) | Latents are often bypassed on logic tasks but used on GSM8K, where values decode; source of the released Coconut checkpoint and the top-10 readout. |
| Liang and Pan (2026), *Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks*. [arXiv:2602.00449](https://arxiv.org/abs/2602.00449) | Closest work: small CODI models stop holding a full rollout after two to three steps; we test 12-layer models, add per-step structure and count crossings causally. |
| Cui et al. (2026), *How Do Latent Reasoning Methods Perform Under Weak and Strong Supervision?* [arXiv:2602.22441](https://arxiv.org/abs/2602.22441) | GSM8K accuracy can survive cutting latent steps to zero. |
| Zhang et al. (2025), *Do Latent Tokens Think? A Causal and Adversarial Analysis of Chain-of-Continuous-Thought*. [arXiv:2512.21711](https://arxiv.org/abs/2512.21711) | Steering latents barely changes outputs. |
| Rizvi-Martel et al. (2026), *The Illusion of Superposition? A Principled Analysis of Latent Thinking in Language Models*. [arXiv:2604.06374](https://arxiv.org/abs/2604.06374) | Fine-tuned latent models often read answers off the question. |
| Cywiński et al. (2025), *Can We Interpret Latent Reasoning Using Current Mechanistic Interpretability Tools?* LessWrong. [link](https://www.lesswrong.com/posts/YGAimivLxycZcqRFR/can-we-interpret-latent-reasoning-using-current-mechanistic) | Intermediate values can be decoded from latents (related work only). |
| Aswal et al. (2026), *Observable Patterns Are Not Explanations: A Causal-Geometric Analysis of Latent Reasoning Models*. [arXiv:2606.12689](https://arxiv.org/abs/2606.12689) | Decoded patterns also appear in matched models without latents: why we pair readouts with causal tests and controls. |
| Merin (2026), *Copied, Mixed or Computed? Testing Latent Intermediate Values with Minimal Pairs*. [arXiv:2610.28498](https://arxiv.org/abs/2610.28498) | A value can be readable yet change nothing when patched. |
| Chen et al. (2026), *What Makes Effective Supervision in Latent Chain-of-Thought: An Information-Theoretic Analysis*. [arXiv:2606.20075](https://arxiv.org/abs/2606.20075) | Answer-only supervision gives a weak, decaying signal across latent steps, consistent with the small gradient share we measure. |

## Interpretability methods and their failure modes

| Work | What the paper uses it for |
|---|---|
| nostalgebraist (2020), *interpreting GPT: the logit lens*. LessWrong. [link](https://www.lesswrong.com/posts/AcKRB8wDpdaN6vDj4/interpreting-gpt-the-logit-lens) | The logit lens, one of our three readouts. |
| Meng et al. (2022), *Locating and Editing Factual Associations in GPT*. NeurIPS. [arXiv:2202.05262](https://arxiv.org/abs/2202.05262) | Activation patching; readable is not the same as used. |
| Hewitt and Liang (2019), *Designing and Interpreting Probes with Control Tasks*. EMNLP. [arXiv:1909.03368](https://arxiv.org/abs/1909.03368) | Probes can find information a model does not use; motivates our chance controls. |
| Zhang and Nanda (2024), *Towards Best Practices of Activation Patching in Language Models*. ICLR. [arXiv:2309.16042](https://arxiv.org/abs/2309.16042) | Known pitfalls of patching. |
| McGrath et al. (2023), *The Hydra Effect: Emergent Self-repair in Language Model Computations*. [arXiv:2307.15771](https://arxiv.org/abs/2307.15771) | Self-repair can mask the effect of an intervention. |

## Benchmarks and task design

| Work | What the paper uses it for |
|---|---|
| Nanda (2026), *NCRI: a no-chain-of-thought reasoning index* (nocot-bench). [GitHub](https://github.com/neelnanda-io/nocot-bench) | RuleChain adapts its *chain* task and its shortcut filters (identity, attractor, order). |
| Saparov and He (2023), *Language Models Are Greedy Reasoners* (ProntoQA). ICLR. [arXiv:2210.01240](https://arxiv.org/abs/2210.01240) | ProntoQA has two answers and states intermediates in the prompt, so it cannot measure serial depth (Table 1). |
| Yu (2024), *Do LLMs Really Think Step-by-step in Implicit Reasoning?* [arXiv:2411.15862](https://arxiv.org/abs/2411.15862) | Additive chains can be computed in any order. |
| Cabannes et al. (2024), *Iteration Head: A Mechanistic Study of Chain-of-Thought*. NeurIPS. [arXiv:2406.02128](https://arxiv.org/abs/2406.02128) | Parity tasks can be computed in any order. |
| Liu et al. (2023), *Transformers Learn Shortcuts to Automata*. ICLR. [arXiv:2210.10749](https://arxiv.org/abs/2210.10749) | Solvable-group tasks admit constant-depth shortcuts. |
| Zhang et al. (2023), *On the Paradox of Learning to Reason from Data*. IJCAI. [arXiv:2205.11502](https://arxiv.org/abs/2205.11502) | Synthetic generators create shortcuts of their own: why RuleChain filters items and reports shortcut baselines. |
