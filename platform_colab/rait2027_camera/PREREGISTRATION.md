# Pre-registration: RAIT2027 camera-ready Colab runs (written 2026-12-19, before any full run)

Two jobs answer reviewer requests R1 (Table II at equal compute) and R4.4 (ZVF/PCD against real gradients) for RAIT 2027
paper 96. Smoke runs on a Colab L4 checked the code and are not data. `smoke/` holds the first smoke (all four arms at a
24-rollout budget, 3 R4.4 steps), run before an independent code review. The review's fixes changed R1 to call backward
once per sequence (same gradient, bounded memory) and fixed the R4.4 primary statistic below. A second smoke of the frozen
code (grpo and dapo, 2 R4.4 steps) reproduced the first smoke's R1 ZVF trajectory and its R4.4 step values exactly.

## R1: four arms at an equal rollout budget (`matched_arms_job.py`)

Design. Same open trainer as `zvf-program/colab-experiments/e3_open_audit.py`, which produced Table II:
Qwen2.5-0.5B-Instruct, full fine-tune, AdamW lr 2e-6, 3 prompts per step, G0 = 4, 2 inner epochs with ratio clipping,
a + b with a, b in [11, 60], answer after '####', T = 1.0, top_p = 0.95, 40 new tokens. The model's own
`generation_config.json` also applies top_k 20 and repetition_penalty 1.1 to every generation, greedy evaluation
included. E3 inherited the same settings, so they are kept and recorded per unit. Three changes:
1. Every arm has a budget of 192 rollouts and stops when its next group would exceed it, so a run can end up to G - 1
   rollouts short; actual totals are recorded and reported. E3 stopped at 10 steps, so arms used 120, 120, 174 and 186.
2. fp32 weights. E3 stepped bf16 weights. On Colab (2026-12-19, L4) one AdamW step at lr 2e-6 changed 4.16% of the bf16
   weight elements of this model and 99.9975% of the fp32 ones.
3. 200 held-out items per seed, the same for all arms of a seed, with their operand pairs (either order) excluded from
   training draws. Per-item correctness is kept.

Arms: `grpo`; `drgrpo` (advantage r - mean, no division by std); `dapo` (clip 0.2 / 0.28, a zero-variance group is
resampled up to 2 times and every resample counts toward the budget); `adaptive_g` (G rises by 2, capped at 10, when the
mean ZVF of the previous 2 steps exceeds 0.4). Seeds 0-9. 40 runs. All arms of a seed share the training prompt
sequence and the held-out set, and run on the same GPU type.

Outcomes. Gain = greedy held-out accuracy after training minus before. ZVF = per step, the fraction of prompt slots
still zero-variance after any resampling, averaged over steps; this is Table II's definition. `zvf_sampled` = the
fraction of all sampled groups with zero variance.

Known property of this harness, measured before any run: base greedy accuracy on 40 held-out items is 22/40, and 21/40
completions hit the 40-token cap. Gain therefore largely measures adoption of the answer format within 40 tokens. The
camera-ready text will say so.

Primary analysis. For each of `drgrpo`, `dapo` and `adaptive_g`, the paired per-seed difference in gain against `grpo`:
mean, 95% t interval, exact two-sided sign-flip p over all 2^10 sign patterns, Holm adjustment across the three
comparisons, alpha 0.05.

Decision. Table II is replaced by the equal-budget table (per arm: gain mean and SD, mean ZVF, rollouts, updates). A
difference is reported as a difference only if its Holm-adjusted p < 0.05. Otherwise the text says no difference was
detected at 192 rollouts and gives the interval; no equivalence claim is made.

Secondary, descriptive: gain per 100 rollouts, optimizer updates, generated tokens, `zvf_sampled`, final G.

## R4.4: per-group gradient norms in real training (`group_grad_job.py`)

Design. Training is the Table I harness (`platform_colab/p3_isocompute_groupsize.py`): Qwen2.5-0.5B, LoRA r 16 /
alpha 32 on q_proj and v_proj, Adam 1e-4, T = 1.0, top_p = 1.0, 12 new tokens, sequence-mean log-prob, whitened
advantages, loss divided by 128, no KL or ratio clip, grad-norm clip 1.0, one update per step. Per step 16 prompts x
G = 8. Each prompt's task is drawn uniformly from add1, add2, add3, mul12 and mul2 so that group success rates span
[0, 1]. 40 steps. Seeds 2001-2005.

Measurement. For each group with non-zero reward variance, the L2 norm over the LoRA parameters of the gradient of
-sum_i (r_i - mean r) seqlogp_i / 128. The step's update is the sum of these group gradients, each divided by its
reward std + 1e-6, so the measured gradients are the ones trained on. Zero-variance groups contribute an exact zero,
which is an identity and is reported as one, not as evidence.

For binary rewards, sum_i (r_i - p_hat) grad_i = G p_hat (1 - p_hat) (gbar_correct - gbar_wrong). T3 says the norm
tracks p_hat (1 - p_hat), which holds when the contrast norm ||gbar_correct - gbar_wrong|| does not vary with k, the
number correct. The analysis reports that factor for each k.

Gradient norms drift over training (LoRA growth, rising reward) while the mix of p_hat shifts, so pooled ranks could
correlate for reasons unrelated to T3. Each norm is therefore divided by the mean norm of the non-degenerate groups in
its (seed, step), which keeps only within-step comparisons.

Primary analysis. Spearman rho between the within-step normalised centred-gradient norm and p_hat (1 - p_hat) over
non-degenerate groups, with a 95% interval from a cluster bootstrap over (seed, step), 10,000 resamples, rng seed
20261219. T3 is supported at the group level if the interval's lower bound is above 0, and is reported as not
supported otherwise.

Secondary, descriptive and not claimed:
- The log-log slope of the normalised norm on p_hat (1 - p_hat), with the same bootstrap. Coherent per-sample
  gradients, the reading under which T3's proportionality holds, give 1. Orthogonal per-sample gradients of equal norm
  give ||sum_i a_i g_i|| = sigma sqrt(G p_hat (1 - p_hat)) and so 0.5. Both readings order groups the same way, so the
  primary test cannot separate them and the slope is the only quantity that can.
- For each k, the contrast norm relative to k = G/2 within step, next to the orthogonal-noise reference
  sqrt((1/k + 1/(G - k)) / (4/G)), which is 1.51 at k = 1 and 1 at k = 4.
- Spearman rho within each task; rho on the pooled raw norms; rho over all groups including zero-variance ones, the kind
  of quantity behind the paper's retained +0.71; rho for the whitened norm.
- Step-level Pearson r of the summed centred-gradient norm and of the pre-clip training norm against GU and mean PCD,
  with a bootstrap clustered by seed.

## Rules for both jobs

Only units that match this protocol enter the analysis (R1: budget 192 and 200 held-out items; R4.4: 40 steps);
`analyze.py` excludes others and reports how many. No run is dropped or rerun because of its result. A crashed unit is rerun once (both jobs skip finished units), and
otherwise reported missing. The first complete record per unit is used. GPU type is recorded per unit. Any change to
this plan after the first full run starts is written below as a dated amendment, before analysis.

Frozen code (sha256):
- `matched_arms_job.py` ad519d172519df5dff261e1f06b38a5ac3542215b57e3974b8b226d10f203a56
- `group_grad_job.py` 325df9d1e05099dbc33859c8d47fa754a71dffc24c8ffe0e411ab041942dec4e
- `analyze.py` 453c9749e020ccd7c127a586d4c96d4d0c3dd83f45b225e4153af0a4988307fe
