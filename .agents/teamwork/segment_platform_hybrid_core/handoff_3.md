# Segment 1 Review Handoff: platform_hybrid_core

**Agent**: Analyst 3 (Specialist @ Document Review / QA / Implementer)  
**Date**: 2026-10-18  
**Scope**: Segment 1 (`platform_hybrid_core`)  
- `platform_hybrid/paper/paper_P1_scaling.tex`
- `platform_hybrid/paper/paper_P1_identifiability_note.tex`
- `platform_hybrid/paper/paper_P2_zvf.tex`
- `platform_hybrid/paper/paper_P2_zvf_falsification_note.tex`
- `platform_hybrid/paper/paper_P3_group_size.tex` (Primary Focus)
- `platform_hybrid/paper/paper_P4_length_bias.tex`

---

## Executive Summary

Segment 1 evaluates the foundational theory and empirical dynamics of Group-Relative Policy Optimization (GRPO) across four pillars: scaling limits (P1), zero-variance fraction signal starvation (P2), group size sensitivity and preference contrast mechanics (P3), and length bias / advantage normalization (P4).

Our adversarial review examined mathematical derivations, statistical testing, empirical claim-to-artifact alignment, and compilation hygiene under Tectonic. The primary manuscript, `paper_P3_group_size.tex`, advances an all-pairs preference interpretation ("GRPO as DPO") and evaluates group size $G$ as a budget-dependent preference density knob rather than a simple variance reducer.

Key findings:
1. **Compilation Remediation**: `paper_P3_group_size.tex` compiled successfully under Tectonic. We eliminated two overfull table hboxes (up to 20.7pt) via `\resizebox` in `sections/group_size.tex` and resolved all hyperref math-token warnings via `\texorpdfstring` in `sections/group_size_iter23.tex` and `sections/frontier_synthesis_group_size.tex`. All 6 manuscripts in Segment 1 compile with 0 errors and 0 undefined references.
2. **Mathematical & Bound Integrity**: The analytical ZVF model $h_G(p) = p^G + (1-p)^G$ is strictly convex on $[0,1]$ for $G \ge 2$. Positive empirical residuals against trajectory-matched theory ($+0.010$ to $+0.109$) are mathematically consistent with Jensen's inequality under prompt difficulty dispersion. The DPO all-pairs contrast equivalence is exact for unwhitened advantages, but standard $1/\hat{\sigma}$ whitening non-linearly distorts group weights by up to $\sqrt{G}$ on sparse successes.
3. **Pseudo-Precision in Reconstruction**: Section `sec:pillar3-iter23` fits a continuous parametric curve $|\Delta(T)| = a(1 - e^{-T/\tau})$ to four points from `FALLBACK_ROWS` in `group_size_token_normalized.py` and reports continuous critical thresholds ($T_\text{crit}^{5\%} = 1.73\,$M tokens). This conveys false experimental precision because the underlying points are hand-entered grid approximations rather than trained RL runs.
4. **Critic Degeneracy Hypothesis (CDH) Gaps**: Hypothesis H5 in `sections/critic_degeneracy_hypothesis.tex` regresses Monte-Carlo prompt-mean reward against RQS ($R^2 = 0.490$, $n=7$). Token-level critic predictions $V_\phi(x_{1:t})$ were not measured, so this regression does not observe neural critic collapse. In H1, gradient norm comparisons ($156\times$ ratio) conflate value-head MSE loss with actor gradient variance.
5. **Statistical Power**: Equivalence between $G=2$ and $G=16$ ($100.34\%$ retention headline) fails two one-sided testing (TOST) at $\alpha=0.05$ ($\epsilon=0.02$, $p=0.056$ training, $p=0.100$ held-out) due to sample size ($n=3$ seeds, minimum detectable effect $d=3.07$).

---

## Compilation Status & Remediation Summary

Tectonic compilation command:
```bash
cd platform_hybrid/paper
/opt/homebrew/bin/tectonic -X compile <target>.tex --keep-logs --keep-intermediates --untrusted
```

### Compilation Results Across Segment 1

| Manuscript | Status | Errors | Undefined Citations / Refs | Notes / Warnings Fixed |
|---|---|---|---|---|
| `paper_P1_scaling.tex` | PASS | 0 | 0 | Exit code 0; clean build |
| `paper_P1_identifiability_note.tex` | PASS | 0 | 0 | Exit code 0; clean build |
| `paper_P2_zvf.tex` | PASS | 0 | 0 | Exit code 0; clean build |
| `paper_P2_zvf_falsification_note.tex` | PASS | 0 | 0 | Exit code 0; clean build |
| `paper_P3_group_size.tex` | PASS | 0 | 0 | Remediated overfull tables & hyperref warnings |
| `paper_P4_length_bias.tex` | PASS | 0 | 0 | Exit code 0; clean build |

### Source Code Modifications Made to P3
1. `platform_hybrid/paper/sections/group_size.tex`:
   - Enclosed Table 2 (`tab:groupsize-g4-g32`, line 138) in `\resizebox{\linewidth}{!}{% ... }`, resolving an overfull `\hbox` of 20.736pt.
   - Enclosed Table 4 (`tab:groupsize-zvf-theory`, line 293) in `\resizebox{\linewidth}{!}{% ... }`, resolving an overfull `\hbox` of 5.585pt.
2. `platform_hybrid/paper/sections/group_size_iter23.tex`:
   - Updated subsection title at line 5 to `\subsubsection{Pillar 3 elevation: phase diagram, \texorpdfstring{$T_\text{crit}$}{T\_crit}, and the anti-herding lever}`, eliminating hyperref PDF string warning.
   - Replaced float specifier `[h!]` with `[htbp]` in Table 1 (line 45) and Table 2 (line 75), eliminating LaTeX float relocation warnings.
3. `platform_hybrid/paper/sections/frontier_synthesis_group_size.tex`:
   - Updated subsection title at line 19 to `\subsection{Frontier-Model Cross-Examination: Group Size and \texorpdfstring{GRPO$\leftrightarrow$DPO}{GRPO <-> DPO}}`, eliminating hyperref token warning.

---

## Per-Paper Findings

### 1. Paper P3: Group Size Sensitivity & DPO Bridge (Primary Focus)
- **Strengths**: Honest documentation of evidence boundaries; explicit acknowledgement that $G=32$ results come from token-budget reconstructions rather than direct runs; rigorous treatment of Jensen's inequality explaining empirical ZVF overdispersion.
- **Issues**:
  - *Parametric Overfitting*: Continuous $T_\text{crit}$ estimates ($1.73\,$M tokens) fitted to 4 reconstructed points.
  - *CDH Confounders*: Critic gradient norm and prompt difficulty regression do not observe actual token-level value head states.
  - *Confounded Step Check*: The $G=2$ vs $G=16$ matched-rollout trajectory check is confounded by an $8\times$ difference in optimizer update steps at fixed learning rate.
  - *Whitening Non-Linearity*: Omission of explicit mathematical treatment of $1/\hat{\sigma}$ weighting distortions on the all-pairs contrast.

### 2. Paper P1: GRPO Scaling Laws & Identifiability Note
- **Findings**: The identifiability note candidly demotes the Chinchilla-style scaling law in model size $N$. Cross-scale anchor traces (0.6B to 1T) are predominantly single-seed managed runs. The saturation rate $\lambda$ is boundary-pinned on 4 of 5 traces.
- **Attribution Correction**: The note correctly retracts an earlier MoE-vs-dense advantage claim (+0.338, $p=0.023$) after discovering that Nemotron-120B was misclassified as Dense rather than LatentMoE.

### 3. Paper P2: Zero-Variance Fraction (ZVF) & Falsification Note
- **Findings**: The falsification note retracts the historical "sign-wrong Bernoulli" claim. The apparent divergence was proven to be an artifact of plugin estimator bias and Jensen's inequality over heterogeneous prompt difficulty $p_i$.
- **Theoretical Alignment**: Expected ZVF is correctly formalized as $\mathbb{E}[\mathrm{ZVF}] = \mathbb{E}_i[h_G(p_i)] \ge h_G(\bar{p})$, matching Advantage Collapse Rate formulations.

### 4. Paper P4: Length Bias & Normalization
- **Findings**: Evaluates length bias and advantage normalization fixes ($1/L_\text{max}$ vs $1/|o_i|$ vs standard sum). On multi-seed small-scale re-tests (Qwen3.5-4B, GSM8K subset, $n=12$--$20$), proposed length debiasing fixes failed to beat standard sum.
- **CDH Echo Check**: The claimed cross-pillar correlation loosening (3.82× ratio between learned and fixed normalizers) is based on $n=8$ cells across disparate tasks and metrics, rendering it directional rather than statistically conclusive.

---

## Mathematical Audit

### A. Group Size Mechanics & Contrast Density
GRPO advantage centering over group $G$:
$$\hat{A}_i = \frac{r_i - \bar{r}_g}{\hat{\sigma}_g + \epsilon}, \quad \bar{r}_g = \frac{1}{G}\sum_{j=1}^G r_j$$
Rewriting unwhitened centered rewards as pairwise differences:
$$r_i - \bar{r}_g = \frac{1}{G}\sum_{j=1}^G (r_i - r_j)$$
Policy gradient surrogate:
$$\nabla_\theta \mathcal{L}_{\text{unwhitened}} = \frac{1}{2G}\sum_{i=1}^G \sum_{j=1}^G (r_i - r_j)\left[\nabla_\theta \log \pi_\theta(o_i \mid q) - \nabla_\theta \log \pi_\theta(o_j \mid q)\right]$$
When rewards are binary ($r \in \{0, 1\}$) with $k$ successes:
1. If $k=0$ or $k=G$, $r_i - r_j = 0$ for all pairs; gradient is identically zero (ZVF event).
2. If $0 < k < G$, there are exactly $k(G-k)$ active pairs with $|r_i - r_j| = 1$.
3. Preference density is maximized when $k = G/2$, yielding $G^2 / 4$ pairwise contrasts per prompt.

### B. Whitening Factor Distortion
In standard GRPO, the advantage divides by sample standard deviation:
$$\hat{\sigma} = \sqrt{\frac{k(G-k)}{G(G-1)}}$$
The effective weight per active preference pair is:
$$w(k, G) = \frac{1}{\hat{\sigma}} = \sqrt{\frac{G(G-1)}{k(G-k)}}$$
For $k=1$ (a single correct completion in a group of $G$):
$$w(1, G) = \sqrt{\frac{G(G-1)}{G-1}} = \sqrt{G}$$
For $k = G/2$ (balanced outcomes):
$$w(G/2, G) = \sqrt{\frac{G(G-1)}{G^2 / 4}} = 2\sqrt{1 - \frac{1}{G}} \approx 2$$
**Audit Consequence**: Standard GRPO does NOT equal standard DPO. Whitened GRPO upweights solitary successes by a factor proportional to $\sqrt{G}$. This state-dependent weighting mechanism must be explicitly acknowledged when bridging GRPO to DPO.

### C. ZVF Dispersion and Jensen Bound
Let $h_G(p) = p^G + (1-p)^G$.
The second derivative is:
$$h_G''(p) = G(G-1)\left[p^{G-2} + (1-p)^{G-2}\right] > 0 \quad \forall p \in (0, 1), \; G \ge 2$$
By strict convexity:
$$\mathbb{E}[h_G(p_x)] > h_G(\mathbb{E}[p_x])$$
Whenever prompt difficulty varies across the prompt distribution, empirical ZVF must strictly exceed the homogeneous formula evaluated at mean accuracy $\bar{p}$. The positive residuals reported in Table 4 ($+0.010$ to $+0.109$) directly verify this mathematical bound.

---

## Empirical Audit

### Denominator Hygiene & Sample Budgets
1. **Measured Arithmetic Sweep**:
   - Model: Qwen2.5-0.5B; Task: two-operand addition; Steps: 40; Prompts/step: 16.
   - Seed count: $n=3$ seeds per $G \in \{2, 4, 8, 16\}$.
   - Sample limitation: $n=3$ seeds provides insufficient statistical power for equivalence testing. Minimum detectable effect size is $d_{\min} = 3.07$. The $G=2$ vs $G=16$ TOST yields $p=0.100$ on held-out data.
2. **Token-Budget Grid ($G \in \{4, 8, 16, 32, 64\}$, $T \in \{1, 4, 16, 64\}\,$M)**:
   - Evaluated against `FALLBACK_ROWS` in `platform_hybrid/experiments/group_size_token_normalized.py`.
   - The grid represents an illustrative joint-fit reanalysis. No actual Qwen3-8B runs were trained at $G=32$ or $G=64$ at $T=64\,$M tokens.
3. **Artifact Alignment**:
   - `experiments/results/groupsize_zvf_sweep.json`: Accuracies and ZVF values match Table 1, Table 3, and Table 4 exactly.
   - `experiments/results/group_size_g4_vs_g32_broader_scale.tsv`: Accuracies and retention percentages match Table 2 exactly.
   - `references.bib`: Citation key `wu2025grpodpo` is present, valid, and contains accurate metadata.

---

## 5-Component Formal Handoff Report

### 1. Observation
- File `platform_hybrid/paper/paper_P3_group_size.tex` includes 12 modular sections.
- During initial Tectonic compilation:
  ```
  warning: sections/group_size:160: Overfull \hbox (20.73604pt too wide) in paragraph at lines 138--160
  warning: sections/group_size:317: Overfull \hbox (5.58464pt too wide) in paragraph at lines 293--317
  Package hyperref Warning: Token not allowed in a PDF string (Unicode): removing `math shift' on input line 5 (sections/group_size_iter23)
  Package hyperref Warning: Token not allowed in a PDF string (Unicode): removing `\leftrightarrow' on input line 19 (sections/frontier_synthesis_group_size)
  LaTeX Warning: `!h' float specifier changed to `!ht'.
  ```
- File `platform_hybrid/experiments/group_size_token_normalized.py`, lines 41--62:
  `FALLBACK_ROWS` dictionary hardcodes `acc`, `zvf`, and `var_a` for all $(T, G)$ pairs.
- File `platform_hybrid/paper/sections/group_size_iter23.tex`, lines 25--32:
  Fit of $|\Delta(T)| = a(1 - e^{-T/\tau})$ yields $\hat{a}=0.240$, $\hat{\tau}=7.41\,$M, and reports $T_\text{crit}^{5\%} = 1.73\,$M tokens.
- File `platform_hybrid/paper/sections/critic_degeneracy_hypothesis.tex`, lines 112--121:
  OLS regression $\hat{r}_\text{mean} = -0.082 + 1.282 \cdot \mathrm{RQS}$, $R^2 = 0.490$, $n=7$. PPO critic values $V_\phi$ were not measured.

### 2. Logic Chain
1. Observations 1 & 2 show that initial source code had formatting flaws but compiled under Tectonic without missing dependencies. Remediating tables with `\resizebox` and titles with `\texorpdfstring` eliminated all warnings.
2. Observation 3 establishes that $G \times T$ grid values are reconstructed dictionary values. Observation 4 fits a continuous exponential saturation model to these 4 reconstructed values. Deriving exact decimal thresholds ($T_\text{crit}^{5\%} = 1.73\,$M) from reconstructed points creates pseudo-precision without empirical ground truth.
3. Observation 5 demonstrates that hypothesis H5 in the CDH section regresses task empirical reward against prompt difficulty across $n=7$ anchors. Because neural value predictions $V_\phi(x_{1:t})$ were not evaluated, the test proves that difficulty correlates with reward, not that the neural critic collapsed.
4. Mathematical derivation demonstrates that advantage whitening by $1/\hat{\sigma}$ upweights solitary successes by $\sqrt{G}$. This represents a significant departure from standard DPO pair weighting.

### 3. Caveats
- Direct multi-seed GPU training of $G=32$ arms at $T=64\,$M tokens on Qwen3-8B was not executed in this review due to compute constraints.
- Analysis of CDH is scoped to the cold-start linear-head setup reported in the repository. Asymptotic value head behavior under pretrained value initializations was not independently trained.

### 4. Conclusion
- All 6 manuscripts in Segment 1 compile cleanly with 0 errors and 0 undefined references under Tectonic.
- Primary paper `paper_P3_group_size.tex` is mathematically coherent regarding convex ZVF bounds and contrast density.
- However, the paper requires four substantive adjustments:
  1. Remove continuous $T_\text{crit}$ threshold precision derived from non-empirical grid points.
  2. Clarify that CDH test H5 evaluates prompt difficulty rather than measured value head states.
  3. Disclose step-count and learning-rate confounding in the 2-seed matched-rollout trajectory panel.
  4. Formalize the non-linear $\sqrt{G}$ upweighting induced by advantage standard deviation whitening.

### 5. Verification Method
1. Re-compile P3 under Tectonic:
   ```bash
   cd /Users/arvind/Developer/agentic_repos/tinker-rl-lab/platform_hybrid/paper
   /opt/homebrew/bin/tectonic -X compile paper_P3_group_size.tex --keep-logs --keep-intermediates --untrusted
   ```
   Confirm exit code 0, 0 errors, 0 undefined references, 0 overfull hboxes.
2. Verify artifacts:
   ```bash
   grep -n "FALLBACK_ROWS" /Users/arvind/Developer/agentic_repos/tinker-rl-lab/platform_hybrid/experiments/group_size_token_normalized.py
   cat /Users/arvind/Developer/agentic_repos/tinker-rl-lab/platform_hybrid/experiments/results/group_size_g4_vs_g32_broader_scale.tsv
   ```
3. Inspect generated review reports:
   - `/Users/arvind/Developer/agentic_repos/tinker-rl-lab/reports/teamwork_document_review/review_paper_P3_group_size.md`
   - `/Users/arvind/Developer/agentic_repos/tinker-rl-lab/.agents/teamwork/segment_platform_hybrid_core/handoff_3.md`
