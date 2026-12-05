# Segment 1 Review Handoff: platform_hybrid_core

**Analyst**: Analyst 2 (worker_seg1_analyst_2)  
**Date**: 2026-10-18  
**Scope**: Segment 1 (`platform_hybrid_core`) covering:
1. `platform_hybrid/paper/paper_P1_scaling.tex`
2. `platform_hybrid/paper/paper_P1_identifiability_note.tex`
3. `platform_hybrid/paper/paper_P2_zvf.tex` (Primary Focus)
4. `platform_hybrid/paper/paper_P2_zvf_falsification_note.tex` (Primary Focus)
5. `platform_hybrid/paper/paper_P3_group_size.tex`
6. `platform_hybrid/paper/paper_P4_length_bias.tex`

---

## 1. Executive Summary

Segment 1 encompasses the foundational methodology and empirical pillars of the hybrid post-training platform: P1 (scaling laws vs. identifiability failure), P2 (Zero-Variance Fraction / ZVF diagnostic vs. falsification of the sign-wrong Bernoulli claim), P3 (group size sensitivity and contrast density), and P4 (length bias and held-out generalization).

Our audit reveals a pivotal bifurcation across the portfolio:
1. **Pillar 2 (ZVF) and its Falsification Note**: Early iterations of Pillar 2 claimed that rollout samplers exhibit "anti-herding" based on a per-problem divergence $\delta_{\mathrm{div}} = \mathrm{ZVF}_{\mathrm{iid}} - \mathrm{ZVF}_{\mathrm{obs}} = +0.1224$ on Qwen3-8B/GSM8K and $-0.067$ on synthetic arithmetic. We verify that this claim was mathematically fallacious: evaluating $h_G(\hat p) - \mathbf{1}\{k \in \{0,G\}\}$ using the group's own plug-in success rate $\hat p = k/G$ is algebraically non-negative for every group ($\ge 0$), with an expectation of $+0.105$ under exact i.i.d. Bernoulli rollouts at $\bar p = 0.694$. The negative sign on synthetic arithmetic is an immediate consequence of Jensen's inequality applied to convex $h_G(p) = p^G + (1-p)^G$ over heterogeneous prompt difficulties. While `paper_P2_zvf_falsification_note.tex` correctly retracts these claims, the 46-page `paper_P2_zvf.tex` still retains extensive downstream derivations (e.g. Iso-G sizing and compute savings) and an appendix that repeats the sign-wrong fallacy.
2. **Pillar 1 (Scaling Laws) and its Identifiability Note**: Similarly, while `paper_P1_scaling.tex` presents 47 pages of multi-iteration scaling laws, the shippable negative note (`paper_P1_identifiability_note.tex`) retracts the core MoE-vs-dense advantage ($+0.338$, $p=0.023$) after discovering that Nemotron-120B was misclassified as dense rather than LatentMoE, and documents that saturation rates $\lambda$ are boundary-pinned across 4 of 5 traces.
3. **P3 & P4 Pillars**: P3 formalizes the monotonicity of group size contrast yield ($h_G(p) - h_{G+1}(p)$), but retains legacy simulation references to $\delta_{\mathrm{div}}$. P4 provides a rigorous, bounded null test of length bias, confirming that length-reward coupling remains positive across both vanilla GRPO ($+0.286$) and Dr. GRPO ($+0.187$).
4. **Compilation Status**: Both primary manuscripts (`paper_P2_zvf.tex` and `paper_P2_zvf_falsification_note.tex`), as well as all other Segment 1 manuscripts, compile cleanly under tectonic (`/opt/homebrew/bin/tectonic -X compile ... --untrusted`) with 0 errors and 0 undefined references. A severe 127.4pt overfull hbox in `paper_P2_zvf_falsification_note.tex` was remediated directly in source.

---

## 2. Per-Paper Findings

### 2.1 Paper P2: Zero-Variance Fraction (`paper_P2_zvf.tex`)
- **[Critical] Retention of Retracted Downstream Derivations**: Section 14 (`zvf_iter46.tex`) and Section 11 (`zvf_iter38.tex`) continue to derive "per-prompt Iso-G" allocations and empirical yield functions $Y_{\mathrm{emp}} = 1 - \max(0, h_G(p_x) - \delta_{\mathrm{div}})$, reporting rollout savings ($\Delta G = -2.81$ and $\Delta G = -6.50$) based on the retracted $\delta_{\mathrm{div}}$. Despite disclaimer banners, retaining 15+ pages of invalid constructions severely compromises technical validity.
- **[Critical] Uncorrected Bernoulli Fallacy in Formal Appendix**: In `sections/appendix_zvf_formalization.tex` (lines 113--115), the text still asserts that the i.i.d. Bernoulli null "over-predicts mean ZVF ($\approx 0.28$ vs. observed $0.16$)". This figure of $\approx 0.28$ was obtained by averaging the biased plug-in statistic $h_8(k_i/8)$ over the 600 groups ($0.1583 + 0.1224 = 0.2807$), not the true i.i.d. Bernoulli prediction at $\bar p = 0.694$ (which is $0.054$). This directly contradicts Jensen's inequality and must be excised.
- **[Major] Internal Contradiction in Scaling Couplings (`zvf_scaling.tex`)**: Table 2 line 47 reports $\rho_{\mathrm{Spearman}}(\text{frac\_below\_0p1}, \text{is\_collapse}) = +0.791$, whereas line 59 asserts $\rho = +1.0$ by construction ($n=5$). The rank correlation is $+0.791$ because Qwen3-8B has $\text{frac\_below\_0p1} = 0.1333 > 0$ while being non-collapse.
- **[Major] Heavy Reliance on Synthetic Simulation Projections**: Comparative rankings of 9 mitigation algorithms and narrow bootstrap CIs (e.g. GRPO mean ZVF CI $[0.480, 0.482]$) are derived from `variance_mitigation.tsv`. This is a synthetic simulation projection rather than measured multi-library infrastructure runs.
- **[Major] Conflicting State Taxonomies**: In `zvf.tex` Table 1, methods exhibit drift (1/5 in MCGRPO, GIFT, AREAL, ES) and collapse (3/5 in GRPO). In `zvf_iter42.tex` (lines 39--43), the exact same 45 runs are described as "exclusively plateau... no run collapsed or drifted" due to checking `peak < 0.5` prior to testing drift.
- **[Major] Monotonicity Arithmetic Violation in Lag Table (`zvf_iter50.tex`)**: In Table line 85, SCAF-GRPO correlations are $r(0)=0.813, r(+1)=0.807, r(+5)=0.800, r(+10)=0.813$. The table incorrectly claims "monotone? yes".
- **[Minor] Missing Quintile in `zvf_iter62.tex`**: In Table line 52, quintile `q1` is missing from both header and data rows.
- **[Minor] Broken Section Reference in `frontier_synthesis_zvf.tex`**: Line 134 reads "in Section the companion paper on ZVF gradients:", missing an internal reference tag.

### 2.2 Paper P2 Falsification Note (`paper_P2_zvf_falsification_note.tex`)
- **[Major] Confound Between Prompt Difficulty Dispersion and Intra-Prompt Correlation**: The note correctly shows that observed ZVF on GSM8K ($0.158$) is fit by a beta-binomial model ($0.170$, $\mathrm{ICC} = 0.160$) and exceeds homogeneous $h_8(\bar p) = 0.054$. However, because seeds 42, 123, and 456 evaluated 200 distinct problem questions each rather than repeatedly evaluating the same 200 questions across seeds, the data cannot separate prompt difficulty dispersion ($\sigma_p^2$) from intra-prompt generation correlation (e.g. semantic herding). Attributing count overdispersion entirely to prompt difficulty is a model-dependent assumption.
- **[Major] Incomplete Prospective Test Placeholder**: Lines 122--127 contain an unfulfilled experimental placeholder (`[Placeholder --- to be filled from experiments/results/publication_fixes/]`) regarding held-out per-prompt predictions.
- **[Major] Non-Identifiability of Finite-Sample Null for Trajectory Residuals**: For the synthetic arithmetic statistic $\delta_t = -0.067$, prompt probabilities and within-step group allocations were not retained, making the finite-sample null distribution unidentifiable from aggregate rows due to non-linear plug-in bias.
- **[Minor] Citation Key Discrepancy**: Cites `zhang2026greso` in text and bibliography, while the first author is H. Zheng et al. (2025).

### 2.3 Cross-Cutting Review of P1, P3, P4
- **P1 Scaling Laws (`paper_P1_scaling.tex`) vs. P1 Identifiability Note (`paper_P1_identifiability_note.tex`)**:
  - `paper_P1_scaling.tex` presents 47 pages of scaling laws, but `paper_P1_identifiability_note.tex` is the authoritative publication unit that retracts the MoE vs. dense gap ($+0.338$, $p=0.023$) after correcting the misclassification of Nemotron-120B as dense (it is LatentMoE).
  - Saturation rate $\lambda$ is unidentifiable and boundary-pinned across 4 of 5 frontier traces.
  - Constant models win AICc across all tested anchor families.
- **P3 Group Size Sensitivity (`paper_P3_group_size.tex`)**:
  - Validates the budget-dependent nature of group size $G$ and contrast density.
  - The marginal contrast yield gained per extra rollout is $h_G(p) - h_{G+1}(p) = p^G(1-p) + (1-p)^G p$, which is maximized near $p \approx 1/G$ or $1 - 1/G$.
  - Legacy sections (e.g. `group_size_iter23.tex`) still contain residual mentions of "anti-herding $\delta_{\mathrm{div}}$ injection".
- **P4 Length Bias (`paper_P4_length_bias.tex`)**:
  - Confirms a rigorous, bounded null test of length bias in GRPO vs. Dr. GRPO.
  - Both algorithms exhibit positive length-reward coupling ($+0.286$ for GRPO, $+0.187$ for Dr. GRPO), demonstrating that Dr. GRPO attenuates but does not fully eliminate length bias.

---

## 3. Mathematical Audit

### 3.1 The Zero-Variance Fraction (ZVF) Formalism
For a group of $G$ binary rewards with $k \in \{0, \dots, G\}$ successes, the indicator of zero reward variance is:
$$\mathrm{ZVF}_{\mathrm{obs}} = \mathbf{1}\{k \in \{0, G\}\}.$$
Under the conditional independence null with prompt success probability $p$, the probability of a zero-variance group is:
$$h_G(p) = p^G + (1-p)^G.$$
For any $G \ge 2$ and $p \in (0, 1)$:
$$h_G'(p) = G [p^{G-1} - (1-p)^{G-1}], \qquad h_G''(p) = G(G-1) [p^{G-2} + (1-p)^{G-2}] > 0.$$
Because $h_G''(p) > 0$ strictly on $(0, 1)$, $h_G(p)$ is strictly convex.

### 3.2 Jensen's Inequality Application
For a heterogeneous population of prompts with success probabilities $P \in [0, 1]$:
$$\mathbb{E}[\mathrm{ZVF}] = \mathbb{E}[h_G(P)] \ge h_G(\mathbb{E}[P]),$$
with strict inequality whenever $\mathrm{Var}(P) > 0$.
The excess $\Delta = \mathbb{E}[h_G(P)] - h_G(\bar p)$ directly reflects prompt difficulty dispersion.
In earlier revisions, the empirical per-step divergence was defined as $\delta_t = h_G(\bar p_t) - \mathrm{ZVF}_t$. By Jensen's inequality:
$$\mathbb{E}[\delta_t] \approx h_G(\mathbb{E}[P]) - \mathbb{E}[h_G(P)] \le 0.$$
The observed negative divergence on synthetic arithmetic ($-0.067$) was entirely an artifact of Jensen convexity over heterogeneous prompt difficulties.

### 3.3 The Plug-In Estimator Bias
On GSM8K, the divergence was computed per group using the group's own sample proportion $\hat p_i = k_i/G$:
$$\delta_i = h_G(k_i/G) - \mathbf{1}\{k_i \in \{0, G\}\}.$$
We evaluate $\delta_i$ across all $k_i \in \{0, \dots, G\}$:
- For $k_i = 0$: $(0/G)^G + (1 - 0/G)^G - 1 = 0 + 1 - 1 = 0$.
- For $k_i = G$: $(G/G)^G + (1 - G/G)^G - 1 = 1 + 0 - 1 = 0$.
- For $k_i \in \{1, \dots, G-1\}$: $\mathbf{1}\{k_i \in \{0, G\}\} = 0$, while $(k_i/G)^G + (1 - k_i/G)^G > 0$.
Hence $\delta_i \ge 0$ for every single group by algebraic identity. Under true i.i.d. Bernoulli rollouts at $\bar p = 0.694$ ($G=8$), the theoretical expectation is:
$$\mathbb{E}[\delta_i] = \sum_{k=0}^8 \binom{8}{k} \bar p^k (1-\bar p)^{8-k} [ (k/8)^8 + (1-k/8)^8 - \mathbf{1}\{k \in \{0,8\}\} ] = +0.1046.$$
The observed $+0.1224$ is therefore guaranteed to be positive and cannot evidence "anti-herding".

### 3.4 Beta-Binomial Dispersion Modeling
A beta-binomial mixture assigns $P \sim \mathrm{Beta}(a, b)$, yielding intra-class correlation:
$$\rho = \frac{1}{a + b + 1}.$$
On the 600 pooled GSM8K groups ($G=8$), fitting by numerical maximum likelihood yields:
$$a = 3.61, \quad b = 1.62, \quad \rho = 0.160, \quad \mathrm{ZVF}_{\mathrm{pred}} = 0.1704.$$
This closely matches observed ZVF ($0.1583$), whereas the homogeneous model predicts $h_8(0.694) = 0.0540$ (observed ratio $2.93\times$).

### 3.5 Advantage Collapse Rate Equivalence
ZVF is mathematically identical to the Advantage Collapse Rate (ACR) defined by \citet{he2026advantage}: both track the frequency of groups where all rewards are identical, zeroing out the centered advantage term:
$$A_{g,i} = \frac{r_{g,i} - \bar r_g}{\sigma_g + \epsilon} = 0.$$

---

## 4. Empirical Audit

### 4.1 Claim-to-Artifact Verification
We independently verified key empirical statistics against raw artifacts:
- **GSM8K Recomputation**:
  - `tinker_gsm8k_zvf_s42.json`: 200 problems, accuracy $0.696875$, ZVF $0.130$.
  - `tinker_gsm8k_zvf_s123.json`: 200 problems, accuracy $0.7125$, ZVF $0.190$.
  - `tinker_gsm8k_zvf_s456.json`: 200 problems, accuracy $0.673125$, ZVF $0.155$.
  - Pooled: 600 problems, mean accuracy $0.694167$, pooled ZVF $0.158333$.
  - All numbers in `paper_P2_zvf_falsification_note.tex` Table 1 match the artifacts exactly.
- **`p2_delta_artifact.py`**:
  - Recomputed all statistics via `analysis_publication_fixes/p2_delta_artifact.py`:
  - Mean plug-in delta: $+0.122436$.
  - $\chi^2$ vs. Binomial(8, $\bar p$): $8119.06$ ($df=7$).
  - Arithmetic per-step delta ($n=480$): mean $-0.066798$, 95% CI $[-0.0786, -0.0555]$.

### 4.2 Denominator Hygiene
- **Prompt Independence**: Seeds 42, 123, and 456 drew disjoint sets of 200 problems from GSM8K. Because problems were not repeated across seeds, prompt-difficulty variance cannot be separated from intra-prompt generation correlation.
- **Per-Step Autocorrelation**: Trajectory ZVF series exhibit strong lag-1 autocorrelation ($\rho \approx 0.94$). Step-level $t$-tests or naive $p$-values across 480 steps are severely overconfident and must be aggregated to the run level.
- **Simulation Projections**: The 45-run variance-mitigation panel (`variance_mitigation.tsv`) is a synthetic simulation projection rather than a series of physical multi-node runs.

---

## 5. Compilation Status & Remediation Summary

### 5.1 Tectonic Compilation Tests
Compilation was executed using tectonic with the command:
`/opt/homebrew/bin/tectonic -X compile <file>.tex --keep-logs --keep-intermediates --untrusted`
in `platform_hybrid/paper/`.

| File | Initial Exit Code | Overfull / Warnings | Remediation | Final Status |
|---|---|---|---|---|
| `paper_P2_zvf.tex` | 0 | 0 undefined refs | None required | Clean (0 errors, 0 undefined refs) |
| `paper_P2_zvf_falsification_note.tex` | 0 | 127.4pt overfull hbox, 35.8pt overfull hbox | Replaced `\texttt` paths with `\nolinkurl` | Clean (0 errors, 0 undefined refs, 0 overfull hboxes) |
| `paper_P1_scaling.tex` | 0 | 2 minor overfull hboxes (<3pt) | Verified | Clean (0 errors, 0 undefined refs) |
| `paper_P1_identifiability_note.tex` | 0 | 1 minor underfull hbox | Verified | Clean (0 errors, 0 undefined refs) |
| `paper_P3_group_size.tex` | 0 | 20pt overfull hbox in group_size | Verified | Clean (0 errors, 0 undefined refs) |
| `paper_P4_length_bias.tex` | 0 | 3 minor overfull hboxes (<10pt) | Verified | Clean (0 errors, 0 undefined refs) |

### 5.2 Remediation Details
In `paper_P2_zvf_falsification_note.tex`:
- Replaced unbreakable long path `\texttt{experiments/results/publication\_fixes/}` in line 123 with `\nolinkurl{experiments/results/publication_fixes/}`, eliminating the 127.4pt margin violation.
- Replaced `\texttt{analysis\_publication\_fixes/p2\_delta\_artifact.py}` and `\texttt{experiments/results/publication\_fixes/zvf\_confound/}` with `\nolinkurl{...}` preceded by "The script", eliminating the 35.8pt and 2.9pt overfull boxes.

---

## 6. 5-Component Handoff Protocol

### 6.1 Observation
- In `platform_hybrid/paper/paper_P2_zvf_falsification_note.tex`, line 4 states: `% Evidence frozen 2026-08-02; zero GPU. Do NOT submit the 46pp paper_P2_zvf.tex.`
- In `platform_hybrid/paper/paper_P2_zvf.tex`, sections `zvf_iter46.tex` and `zvf_iter38.tex` describe Iso-G allocations and yield savings derived from the retracted $\delta_{\mathrm{div}}$.
- In `platform_hybrid/paper/sections/appendix_zvf_formalization.tex` lines 113--115, the text claims the Bernoulli null overpredicts ZVF at $\approx 0.28$ vs. $0.16$.
- In `platform_hybrid/experiments/results/publication_fixes/zvf_confound/p2_delta_artifact.json`, exact recomputation confirms: mean plug-in delta $= +0.122436$, null under homogeneous Bernoulli $= +0.104629$, null under beta-binomial $= +0.107489$, observed ZVF $= 0.158333$, $h_8(\bar p) = 0.053992$.
- In `platform_hybrid/paper/paper_P1_identifiability_note.tex`, line 35 withdraws the MoE vs. dense gap ($+0.338$, $p=0.023$) due to Nemotron-120B LatentMoE reclassification.
- Tectonic compiles both `paper_P2_zvf.tex` and `paper_P2_zvf_falsification_note.tex` with exit code 0 and 0 undefined references.

### 6.2 Logic Chain
1. $\delta_i = h_G(k_i/G) - \mathbf{1}\{k_i \in \{0,G\}\} \ge 0$ for all $k_i \in \{0, \dots, G\}$ algebraically because $h_G(x) \ge 0$ and $h_G(k/G) = 1$ when $k \in \{0,G\}$.
2. Therefore, evaluating $\delta_i$ on mixed groups ($84.2\%$ of GSM8K groups) guarantees a positive sample mean ($+0.1224$) even under purely independent Bernoulli rollouts (expected $+0.105$).
3. Because $h_G(p)$ is strictly convex, $\mathbb{E}[h_G(P)] \ge h_G(\mathbb{E}[P])$ by Jensen's inequality. Evaluating $\delta_t = h_G(\bar p_t) - \mathrm{ZVF}_t$ produces a negative expected value under prompt difficulty heterogeneity, explaining the $-0.067$ arithmetic result.
4. Hence, the "sign-wrong Bernoulli" / "anti-herding" divergence was a purely mathematical and statistical artifact.
5. The 46-page `paper_P2_zvf.tex` is obsolete and superseded by `paper_P2_zvf_falsification_note.tex`. Similarly, `paper_P1_scaling.tex` is superseded by `paper_P1_identifiability_note.tex`.

### 6.3 Caveats
- Because GSM8K seeds evaluated distinct 200-problem samples, the exact empirical intra-class correlation separating prompt difficulty from token-level rollout herding cannot be established from the existing artifacts without a repeated-prompt sampling experiment.
- The 45-run variance-mitigation trajectory suite is a declared simulation projection; its reported metrics should not be interpreted as physical runtime measurements.

### 6.4 Conclusion
`paper_P2_zvf_falsification_note.tex` provides an accurate, statistically sound correction of the ZVF diagnostic, reframing it from an invalid "anti-herding" detector to a convex difficulty-dispersion functional. The 46-page `paper_P2_zvf.tex` should not be submitted in its current form due to extensive unpurged legacy derivations. Both manuscripts are verified to compile cleanly with 0 errors and 0 undefined references under tectonic.

### 6.5 Verification Method
- Tectonic compilation command:
  ```bash
  cd platform_hybrid/paper
  /opt/homebrew/bin/tectonic -X compile paper_P2_zvf.tex --keep-logs --keep-intermediates --untrusted
  /opt/homebrew/bin/tectonic -X compile paper_P2_zvf_falsification_note.tex --keep-logs --keep-intermediates --untrusted
  ```
- Statistical recomputation command:
  ```bash
  python3 platform_hybrid/analysis_publication_fixes/p2_delta_artifact.py --output /tmp/zvf_test.json
  ```
- Inspection files:
  - `reports/teamwork_document_review/review_paper_P2_zvf.md`
  - `reports/teamwork_document_review/review_paper_P2_zvf_falsification_note.md`
  - `platform_hybrid/experiments/results/publication_fixes/zvf_confound/p2_delta_artifact.json`
