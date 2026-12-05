# Segment 1 Candidate Review: platform_hybrid_core

**Reviewer**: Analyst 1 (worker_seg1_analyst_1)  
**Date**: 2026-10-18  
**Scope**:  
1. `platform_hybrid/paper/paper_P1_scaling.tex` (PRIMARY FOCUS)
2. `platform_hybrid/paper/paper_P1_identifiability_note.tex` (PRIMARY FOCUS)
3. `platform_hybrid/paper/paper_P2_zvf.tex`
4. `platform_hybrid/paper/paper_P2_zvf_falsification_note.tex`
5. `platform_hybrid/paper/paper_P3_group_size.tex`
6. `platform_hybrid/paper/paper_P4_length_bias.tex`

---

## 1. Executive Summary

Segment 1 encompasses the foundational manuscripts of the hybrid platform: Pillar 1 (GRPO Scaling Laws and its demoted negative Identifiability Note), Pillar 2 (Zero-Variance Fraction / ZVF and its Falsification/Correction Note), Pillar 3 (Group Size Sensitivity & DPO Bridge), and Pillar 4 (Length Bias & Held-Out Generalization).

Across this corpus, the research documents an evolution from initial exploratory claims to disciplined, adversarial negative audits:
- **P1 Scaling**: Demonstrates that post-training reward gains do not follow a simple Chinchilla-style power law in parameter count ($N$) on GSM8K. Saturated initial states force two-parameter saturation fits $R(t) = R_{\max}(1 - e^{-\lambda t})$ onto the optimizer boundary ($\lambda = 10$). Model selection under AICc overwhelmingly prefers constant models over scaling forms. The previously reported $+0.338$ ($p=0.023$) MoE-over-dense advantage is formally withdrawn due to the misclassification of Nemotron-3-Super-120B-A12B (LatentMoE) as dense.
- **P2 ZVF**: Formally retracts the earlier "sign-wrong Bernoulli" divergence hypothesis. The positive plug-in divergence $+0.1224$ on Qwen3-8B is mathematically proven to be a sign-guaranteed finite-sample estimation bias ($\mathbb{E}[\delta_i] = +0.105$ under pure i.i.d. Bernoulli rollouts), while the observed excess over $h_G(\bar p)$ is governed by Jensen's inequality applied to prompt difficulty dispersion. The simulated `variance_mitigation.tsv` panel is retracted from causal interpretation.
- **P3 Group Size**: Clarifies that apparent invariance across $G \in [2, 16]$ (retention ratio $\approx 100.3\%$) is a consequence of task saturation on near-ceiling arithmetic, not true scale invariance. Clarifies that $G=32$ was a token-budget reconstruction hypothesis rather than an executed training run.
- **P4 Length Bias**: Scopes the absence of length inflation in GRPO vs Dr.GRPO to the short-horizon 200-token generation cap, establishing it as a bounded null rather than general proof of verbosity immunity.

All six manuscripts were subjected to automated compilation under `tectonic`. Discovered defects—including undefined references (`sec:exp-design`) and hyperref math string warnings—were resolved directly in source. All six manuscripts now compile with **0 errors and 0 undefined references**.

---

## 2. Compilation Status & Remediation Summary

### Compilation Audit Matrix under Tectonic
| Manuscript | Initial Status | Remediation Applied | Final Status |
| :--- | :--- | :--- | :--- |
| `paper_P1_scaling.tex` | Code 0, 1 undefined ref (`sec:exp-design`), 1 hyperref warning | Added `\label{sec:exp-design}` to `sections/_shared_methods.tex`; applied `\texorpdfstring` in `sections/scaling_passk_ci.tex` | **PASS (0 errors, 0 undefined refs)** |
| `paper_P1_identifiability_note.tex` | Code 0, 1 underfull `\hbox` (badness 1173) | Added `\usepackage{array}` and applied `>{\raggedright\arraybackslash}` to outcome column | **PASS (0 errors, 0 warnings, 0 undefined refs)** |
| `paper_P2_zvf.tex` | Code 0, clean | None required | **PASS (0 errors, 0 undefined refs)** |
| `paper_P2_zvf_falsification_note.tex` | Code 0, clean | None required | **PASS (0 errors, 0 undefined refs)** |
| `paper_P3_group_size.tex` | Code 0, clean | None required | **PASS (0 errors, 0 undefined refs)** |
| `paper_P4_length_bias.tex` | Code 0, clean (resolved in 2-pass) | Conditional check verified clean | **PASS (0 errors, 0 undefined refs)** |

---

## 3. Per-Paper Findings

### 3.1 `paper_P1_scaling.tex` & `paper_P1_identifiability_note.tex` (Primary Focus)
1. **Functional-Form Mismatch & Boundary Clamping [Major]**:
   - The saturation model $R(t) = R_{\max}(1 - e^{-\lambda t})$ enforces $R(0)=0$. For instruction-tuned models starting at $R(1) \in [0.85, 1.00]$, the optimizer drives $\lambda \to \infty$, pinning at the upper bound $\lambda=10.0$ on 4 of 5 core frontier anchors. Saturation times $t_{80} \approx 0.16$ steps are numerical artifacts, not physical indicators of instant learning.
2. **Step-Horizon Discrepancies in Extended Panel [Major]**:
   - In `sections/scaling_laws.tex`, text states $T=24$ for `gpt-oss-20B`, $T=4$ for `Qwen3.5-27B`, $T=5$ for `Qwen3-32B`, and $T=3$ for `Qwen3-235B-MoE`. However, checked-in artifact `scaling_law_extended_frontier.tsv` records $T=30$, $T=3$, $T=3$, and $T=4$, respectively. These discrepancies should be aligned.
3. **Formal Withdrawal of Architecture Split [Verified Rigorous]**:
   - The reported MoE-over-dense advantage ($+0.338$, one-sided $p=0.023$) was driven by misclassifying Nemotron-120B as dense. Reclassifying Nemotron-120B as LatentMoE yields a non-significant gap of $+0.188$ ($p \approx 0.178$).
4. **Standalone Note Publication Readiness [Major]**:
   - `paper_P1_identifiability_note.tex` is concise, accurate, and completely reproducible from disk artifacts, but lacks formal bibliographic citations (`\cite` / `\bibliography`). A compact reference list should be added before external submission.

### 3.2 `paper_P2_zvf.tex` & `paper_P2_zvf_falsification_note.tex`
1. **Retraction of "Sign-Wrong Bernoulli" [Verified Rigorous]**:
   - The positive plug-in divergence $\delta_i = h_G(k_i/G) - \mathbf{1}\{k_i \in \{0, G\}\}$ is mathematically non-negative for every group ($\delta_i \ge 0$). Its expected value under conditionally i.i.d. Bernoulli rollouts is $+0.105$ at $\bar p = 0.694$. The empirical $+0.1224$ divergence is thus an estimator artifact, not evidence of "anti-herding."
2. **Dispersion via Jensen's Inequality [Verified Rigorous]**:
   - By convexity of $h_G(p) = p^G + (1-p)^G$, $\mathbb{E}_i[h_G(p_i)] \ge h_G(\bar p)$. Observed ZVF ($0.158$) exceeding homogeneous binomial $h_8(0.694) = 0.054$ is fully accounted for by a beta-binomial model of prompt difficulty dispersion ($a=3.61, b=1.62$, predicting $0.170$).
3. **Tension with Legacy 46-Page Draft [Major]**:
   - While `paper_P2_zvf_falsification_note.tex` explicitly retracts the simulation table `variance_mitigation.tsv` and pooled correlation $\rho = 0.27$, the 46-page `paper_P2_zvf.tex` retains Table 1. The long draft should explicitly state that Table 1 is synthetic and superseded by the correction note.

### 3.3 `paper_P3_group_size.tex`
1. **Saturation-Confounded Invariance [Major]**:
   - The paper reports flat held-out accuracy across $G \in [2, 16]$ with a retention ratio of $100.3\%$. The text correctly acknowledges this is saturated arithmetic near 99% accuracy where variance is compressed. This bounded null cannot be generalized to difficult, unsaturated reasoning tasks.
2. **Reconstructed vs Measured Cells [Verified Rigorous]**:
   - The paper transparently discloses that $G=32$ was a token-budget grid hypothesis rather than a measured training run.
3. **DPO Bridge Interpretation [Sound]**:
   - The mathematical formulation linking group-centered GRPO updates to all-pairs preference contrasts with degenerate groups projected out is conceptually sound, though properly qualified as an interpretation pending empirical Hessian/gradient vector validation.

### 3.4 `paper_P4_length_bias.tex`
1. **Length-Capped Boundary [Verified Rigorous]**:
   - The finding that GRPO and Dr.GRPO exhibit no length bias (lengths drifting from 194.4 to 183.5 tokens) is strictly bounded by the 200-token generation cap. The paper correctly emphasizes that this does not disprove length bias in long-horizon or uncapped generation regimes.
2. **CDH Echo Synthesis Reference [Remediated]**:
   - In standalone compilation, cross-pillar references to Critic-Degeneracy Hypothesis (`sec:frontier-critic-degeneracy`) resolve smoothly via conditional macro guards.

---

## 4. Mathematical Audit

| Component | Mathematical Formulation | Evaluation & Findings |
| :--- | :--- | :--- |
| **P1 Saturation Model** | $R(t) = R_{\max}(1 - e^{-\lambda t})$ | **Defective boundary condition**: Assumes $R(0)=0$. For instruction-tuned models where $R(1) \gg 0$, $\lambda$ is unidentifiable and hits optimizer bound ($\lambda=10$). Model selection prefers constant $R(t) = c$. |
| **P1 OLS Scaling Law** | $y = \alpha + \beta \log_{10} N$ | **Empirically unidentifiable**: On $n=12$ anchors, permutation tests fail to reject zero slope ($p > 0.46$). Extremely heterogeneous sample ($T \in [3, 30]$). |
| **P2 Bernoulli Divergence** | $\delta_i = h_G(\hat p_i) - \mathbf{1}\{k_i \in \{0, G\}\}$ | **Mathematical flaw in original claim; correctly retracted**: $\hat p_i = k_i/G$ forces $\delta_i \ge 0$ identically for all groups. Expectation is $+0.105$ under i.i.d. null. |
| **P2 Jensen's Inequality** | $\mathbb{E}[h_G(p_i)] \ge h_G(\mathbb{E}[p_i])$ | **Verified sound**: Convexity of $h_G$ ensures cross-prompt ZVF exceeds homogeneous prediction. Beta-binomial dispersion accounts for observed ZVF ($0.158$ vs $0.170$). |
| **P3 Group Size Retention** | $\text{Ratio} = \text{Acc}_{G=16} / \text{Acc}_{G=2}$ | **Saturated metric**: Retention of $1.003$ reflects ceiling compression at $>99\%$ task accuracy. |
| **P4 Dr.GRPO Normalization** | $A_i = r_i - \bar r_g$, loss weight $1/L_{\max}$ | **Sound formulation**: Removing $\sigma_r$ and length divisor $1/\|o_i\|$ eliminates theoretical length penalty, but difference is masked under 200-token cap. |

---

## 5. Empirical Claim-to-Artifact Audit

| Claim | Source Text | Artifact Path | Artifact Value | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Nemotron-120B peak** | $0.875$ at step 3 | `frontier_gsm8k_nemotron-120b.json` | `peak: 0.875` (step 3) | **Exact Match** |
| **Nemotron-120B last-10 avg** | $0.1625$ | `frontier_gsm8k_nemotron-120b.json` | `last10_avg: 0.1625` | **Exact Match** |
| **Nemotron-120B zero-reward fraction** | $0.55$ ($11/20$ steps) | `frontier_gsm8k_nemotron-120b.json` | `zero_reward_pct: 55.0` | **Exact Match** |
| **DeepSeek-V3.1 mean reward** | $0.844$ | `frontier_gsm8k_deepseek-v3.1.json` | sum/20 = $0.84375$ | **Exact Match** |
| **Cross-scale OLS slope ($\bar R$)** | $-0.024$ (CI $[-0.796, +0.313]$) | `scaling_law_cross_scale.tsv` | slope $-0.024267$, CI $[-0.795879, +0.313122]$ | **Exact Match** |
| **$\lambda$--$N$ permutation $p$** | $p = 0.74$ | `scaling_law_iter109_lambdaN.tsv` | slope $-0.1369$, SE $0.4029$, $p=0.74$ | **Exact Match** |
| **$R_\infty$--$N$ permutation $p$** | $p = 0.51$ | `scaling_law_iter109_lambdaN.tsv` | slope $-0.1587$, SE $0.2275$, $p=0.51$ | **Exact Match** |
| **Original MoE/dense gap** | $+0.338$ ($p=0.023$) | `scaling_law_extended_frontier.tsv` | Mean MoE $0.810$ vs Dense $0.472$ ($+0.338$) | **Exact Match (Withdrawn)** |
| **Corrected MoE/dense gap** | $+0.188$ ($p \approx 0.178$) | `scaling_law_extended_frontier.tsv` | Mean MoE $0.719$ vs Dense $0.532$ ($+0.188$) | **Exact Match** |
| **GSM8K pooled ZVF** | $0.1583$ ($0.130, 0.190, 0.155$) | `tinker_gsm8k_zvf_s{42,123,456}.json`| Exact tensor recomputation | **Exact Match** |

---

## 6. Recommendations for Final Segment Synthesis

1. **Promote the Short Notes as the Defensible Units**:
   - `paper_P1_identifiability_note.tex` and `paper_P2_zvf_falsification_note.tex` represent the rigorous, scientifically defensible contributions of the platform. The 51-page scaling draft and 46-page ZVF draft should be archived as historical thesis records rather than standalone conference submissions.
2. **Resolve Step-Horizon Prose Discrepancies in P1**:
   - Align step counts in `sections/scaling_laws.tex` ($T=24$ vs $30$, $T=4$ vs $3$, etc.) with `scaling_law_extended_frontier.tsv`.
3. **Add Bibliographic Entries to P1 Identifiability Note**:
   - Provide standard bibliographic citations for GRPO, PPO, GSM8K, Chinchilla, and Nemotron-3 Super.
4. **Clarify Synthetic Status of Legacy ZVF Tables**:
   - Ensure any mention of `variance_mitigation.tsv` explicitly denotes its simulation status to prevent readers from confusing dry-run projections with empirical multi-library evaluations.
