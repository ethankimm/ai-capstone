# Rule-type swap test: all models

| Model | Group | Acc. on originals | P->P | P->T | P->D | T->P | T->T | T->D | D->P | D->T | D->D |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CODI (start last) | latent | 0.25 | -1.1 | -5.1** | -3.8* | +0.9 | -1.7 | -0.1 | +2.6 | -0.1 | -1.2 |
| CODI (stabilized) | latent | 0.63 | -1.2 | -4.3* | -3.8* | -1.0 | +0.1 | +1.1 | -1.9 | -4.8** | -1.9 |
| CODI (relay) | latent | 0.70 | +0.8 | -1.4 | -2.5 | -0.8 | +0.5 | +0.6 | -3.0 | -4.6** | +0.6 |
| Coconut | latent | 0.06 (floor) | +0.1 | +0.6 | +0.2 | +1.1 | +0.5 | +0.4 | +1.8 | +0.7 | +1.3 |
| Rule-gated CODI | per-step | 1.00 (ceiling) | +0.0 | -0.1 | -0.2 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| SIM-CODI (start last) | per-step | 1.00 (ceiling) | +0.0 | +0.0 | -0.1 | +0.0 | +0.0 | +0.0 | +0.0 | -0.1 | +0.0 |
| SIM-CODI (start first) | per-step | 0.99 (ceiling) | +0.3 | -0.1 | +0.0 | -0.3 | -0.1 | +0.4 | -1.0* | -0.1 | +0.1 |
| SIM-Coconut | per-step | 0.81 | +0.2 | -9.1** | -14.0** | +4.0** | -0.8 | -3.0* | +5.7** | +1.4 | -1.1 |
| CODI-0 (start last) | no-loop | 0.12 | +1.0 | -2.3 | -4.4** | +0.7 | +1.2 | -0.6 | +1.6 | -1.2 | -0.1 |
| CODI-0 (start first) | no-loop | 0.60 | +0.9 | -3.3 | -0.9 | -2.5 | +1.2 | +2.3 | -3.9* | -5.9** | -0.6 |
| Pause-token CODI | no-loop | 0.19 | +0.8 | -2.2 | -3.9** | +1.3 | +0.2 | -2.2 | +3.4* | +0.1 | -1.2 |
| **Pooled** (7 informative models) | | | **+0.3** | **-3.9**** | **-5.0**** | **+0.8** | **+0.1** | **-0.5** | **+1.0** | **-1.7**** | **-0.8** |

Change in accuracy, in points, when one rule of the first type is replaced by a fresh rule of the second type (L3–6, same items for every model). `*` p < 0.05, `**` p < 0.0056 (Bonferroni over 9 directions). Pooled = inverse-variance mean over models whose originals score between 0.10 and 0.95.

## Pooled over the 7 informative models, with 95% CI (paper Table tab:rule-swap-pooled)

| Original rule | to Parity | to Threshold | to Double |
|---|---|---|---|
| Parity | +0.3 (-0.5 to +1.0) | -3.9 (-5.0 to -2.9)** | -5.0 (-6.0 to -3.9)** |
| Threshold | +0.8 (-0.4 to +1.9) | +0.1 (-0.8 to +1.0) | -0.5 (-1.5 to +0.5) |
| Double | +1.0 (-0.1 to +2.2) | -1.7 (-2.7 to -0.7)** | -0.8 (-1.7 to +0.1) |
