# RAIT2027 camera-ready: results of the full runs

Run on 2026-12-19 on one Colab L4 (A100 and G4 returned 503; H100 is not entitled on this account). The two job scripts on
the runtime matched the hashes in `PREREGISTRATION.md`. R1 ran as one process over seeds 0-9 and R4.4 ran beside it; both
exited 0 with no tracebacks. Launch to last unit took under an hour and 2.1 compute units. Every unit records `NVIDIA L4`.

`results/` holds one JSON per unit, the jobs' stderr, and `analysis.json` from `uv run analyze.py results/ --out
results/analysis.json`. That run also read the stdout logs, which `.gitignore` keeps out of the repo; their `RESULT` lines
agree with the JSONs for all 45 units, and rerunning on the committed JSONs alone gives an identical analysis. No unit was
off protocol.

## R1: Table II at equal compute (192 rollouts, 10 seeds, 200 held-out items)

| Arm | Held-out gain, mean (SD) | Paired diff vs GRPO [95% CI] | Holm p | ZVF after resampling | Rollouts used |
|---|---|---|---|---|---|
| GRPO | 0.491 (0.090) | | | 0.638 | 192 |
| Dr. GRPO | 0.480 (0.084) | -0.011 [-0.106, 0.085] | 1.0 | 0.638 | 192 |
| DAPO | 0.415 (0.228) | -0.076 [-0.247, 0.095] | 1.0 | 0.271 (0.569 sampled) | 192 |
| Adaptive G | 0.452 (0.202) | -0.039 [-0.204, 0.126] | 1.0 | 0.458 | 188.2 (184-192) |

Pre-registered decision: no arm differs from GRPO at equal rollouts. Gains are on a 0-1 accuracy scale; held-out
accuracy before training was 0.4475 on average.

Two features of the data limit what this can show. Training saturates the task: 22 of 40 units end at 0.95 or higher,
from a start of 0.39-0.50. This is consistent with the format caveat in the pre-registration (most of the gain is the
model learning to answer inside 40 tokens), though these runs do not isolate that. And the two high-variance arms each
have one collapsed seed (DAPO seed 5 ends at 0.215, Adaptive G seed 9 at 0.345), which sets their SDs.

## R4.4: does real gradient magnitude track p(1-p)?

5 seeds x 40 steps x 16 groups = 3,200 groups, 1,106 with non-zero reward variance. Every zero-variance group has an
exactly zero gradient.

Pre-registered primary: Spearman of the within-step normalised centred-gradient norm against p(1-p) over non-zero-variance
groups is 0.437, 95% cluster-bootstrap CI [0.385, 0.488]. The lower bound is above 0, so the decision rule supports T3.

Secondary (pre-registered):

- Log-log slope of the normalised norm on p(1-p): 1.08 [0.93, 1.25]. Coherent per-sample gradients predict 1.0 and
  orthogonal noise 0.5.
- Including zero-variance groups raises the Spearman to 0.962. Excluding them, the pooled raw-norm Spearman is 0.313,
  and the whitened norm's is 0.096 (whitening divides out most of the p(1-p) dependence, as expected).
- Step level, seed-clustered CIs: Pearson of the summed centred norm with the useful-group fraction is 0.500 [0.425,
  0.565], and with mean p(1-p) 0.520 [0.456, 0.573].
- Within-task Spearman is positive in all five tasks (0.17 for mul12 to 0.50 for mul2).

Exploratory, not pre-registered: the slope is not symmetric in k. Comparing geometric means of the normalised norm
against the k=4 groups, the k=7 groups (one wrong of eight) give a slope of 1.18 and the k=1 groups (one right of eight)
give 0.60, near the orthogonal-noise value. k=7 is the largest bin (327 of 1,106 groups), so it pulls the pooled slope
toward 1. The arithmetic-mean contrast ratios in `analysis.json` (`by_k`) show the same asymmetry.
