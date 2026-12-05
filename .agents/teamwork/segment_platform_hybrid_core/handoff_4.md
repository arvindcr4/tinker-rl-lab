# Candidate Review Report: Segment 1 (platform_hybrid_core)
**Analyst**: Analyst 4 (Primary Focus: P4 Length Bias & Held-Out Generalization)  
**Workspace**: `.agents/teamwork/worker_seg1_analyst_4/`  
**Date**: 2026-10-18  

---

## 1. Executive Summary

Segment 1 evaluates the foundational hybrid platform manuscripts covering post-training scaling laws (P1), the Zero-Variance Fraction diagnostic (P2), group size sensitivity and critic degeneracy (P3), and length bias dynamics (P4).

Our adversarial audit reveals that the research program has undergone significant methodological maturation. Initial aggressive empirical claims—such as a universal power-law scaling in model size (P1), an empirical divergence from Bernoulli ZVF models (P2), and general superiority of Dr.\,GRPO debiasing (P4)—have been systematically audited and circumscribed into bounded, negative, or falsification findings.

In our primary audit of **Paper P4 (Length Bias)**, the reported "no-inflation" and "compression under reinforcement" findings are technically grounded within a strictly bounded horizon. However, we uncover a primary methodological vulnerability: rollouts were initialized within $2\%$--$3\%$ of the hard generation ceilings ($200$ tokens for GSM8K-CoT; $1{,}024$ tokens for Qwen3-8B). Consequently, observed length decline may be an artifact of truncation avoidance rather than intrinsic unconstrained policy compression. Furthermore, audit of the historical execution harness reveals that the evaluated `--loss drgrpo` variant only removed reward variance division, omitting the canonical fixed-token loss denominator ($1/L_{\max}$).

Under LaTeX compilation testing with Tectonic, `paper_P4_length_bias.tex` initially failed strict verification due to undefined cross-references to external critic-degeneracy sections, unexpanded internal draft placeholders (`§5.X`), and overfull horizontal boxes. All source defects were remediated directly in the LaTeX files. The document now compiles cleanly with **0 errors, 0 undefined references, and 0 overfull warnings**.

---

## 2. Per-Paper Findings

### Paper P1: GRPO Scaling Laws (`paper_P1_scaling.tex` & `paper_P1_identifiability_note.tex`)
- **Identifiability Failure**: `paper_P1_identifiability_note.tex` correctly withdraws the earlier claim of an identifiable scaling law in parameter count $N$. Asymptotic reward slopes across model sizes ($0.6$B to $1$T) do not reject zero-slope nulls.
- **Outlier Re-classification**: The apparent dramatic degradation in Nemotron-120B was re-analyzed as an execution collapse (zero-reward step fraction $0.55$), not a smooth scaling phenomenon.
- **Withdrawn Contrast**: The reported MoE-versus-dense gap ($+0.338, p = 0.023$) was retracted after discovering Nemotron-3-Super-120B is a LatentMoE architecture, which corrupted the 6-vs-6 partition.
- **Assessment**: The retreat from a universal scaling law to a descriptive taxonomy of stack ceilings is methodologically rigorous and fully supported by artifacts.

### Paper P2: Zero-Variance Fraction (`paper_P2_zvf.tex` & `paper_P2_zvf_falsification_note.tex`)
- **Retraction of "Sign-Wrong" Bernoulli Claim**: In `paper_P2_zvf_falsification_note.tex`, the authors retract the claim that real RLVR rollouts systematically diverge with opposite sign from Bernoulli predictions.
- **Mathematical Cause**: The positive divergence was proven to be a mathematical artifact of an in-sample plug-in estimator ($h_G(k/G) \ge \mathbf{1}\{k \in \{0, G\}\}$), whose expectation is strictly positive ($+0.105$) even under pure Bernoulli rollouts. The negative divergence is a direct consequence of Jensen's inequality across heterogeneous prompt difficulties ($\mathbb{E}[h_G(p_i)] \ge h_G(\mathbb{E}[p_i])$).
- **Assessment**: The 46-page legacy draft (`paper_P2_zvf.tex`) contains superseded claims. The short falsification note (`paper_P2_zvf_falsification_note.tex`) is the scientifically accurate deliverable and correctly aligns with external literature (Advantage Collapse Rate and Jensen excess theorems).

### Paper P3: Group Size Sensitivity (`paper_P3_group_size.tex`)
- **Regime-Dependent Group Size**: Demonstrates that optimal group size $G$ depends on prompt difficulty and budget. For hard tasks near zero base reward, small $G$ leads to total signal starvation ($\mathrm{ZVF} \to 1.0$).
- **GRPO to DPO Bridge**: Formalizes the reduction of GRPO to pairwise preference contrast (DPO) when $G = 2$.
- **Critic-Degeneracy Hypothesis (CDH)**: Proposes that learned PPO value heads degenerate into prompt-difficulty regressors for sparse terminal CoT rewards.
- **Caveat**: CDH tests were conducted on a small-scale benchmark (40 steps, Qwen2.5-0.5B, cold-start linear head). While directionally suggestive, they cannot establish asymptotic critic failure for converged, pretrained value models.

### Paper P4: Length Bias & Generalization (`paper_P4_length_bias.tex` — Primary Focus)
- **Bounded Null Finding**: Demonstrates that at short horizons ($30$--$40$ steps) on GSM8K-CoT and arithmetic, neither GRPO nor Dr.\,GRPO inflates output length. Both exhibit negative length trends ($\rho(\text{step}, \text{len}) < 0$).
- **Ceiling Truncation Confound**: As noted in our audit, step-0 completions already occupied $97\%$--$98\%$ of the maximum generation cap. Truncation mechanics penalize length expansion, acting as an unmodeled confounding force toward shorter outputs.
- **Dr.\,GRPO Equivalence**: Held-out accuracy gains over pre-RL baselines are small and statistically indistinguishable between GRPO and Dr.\,GRPO at available seed budgets.
- **Frontier Cross-Examination Integration**: Transparently reports external model cross-examinations, framing the empirical result not as a refutation of Dr.\,GRPO, but as a negative control where length debiasing has no active bias to remove.

---

## 3. Mathematical Audit

### Denominator Hygiene in Loss Formulations
Standard GRPO optimizes:
$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min\left( \frac{\pi_\theta}{\pi_{\text{old}}} A_i, \text{clip}(\dots) A_i \right) \right], \quad A_i = \frac{r_i - \bar{r}_G}{\sigma_G + \epsilon}$$
Dr.\,GRPO proposes two denominator modifications:
1. **Length Denominator**: Replaces the per-sequence normalization $\frac{1}{|o_i|}$ with a global constant factor $\frac{1}{L_{\max}}$ to prevent disproportionate gradient scaling on shorter outputs.
2. **Reward Denominator**: Removes division by group standard deviation $\sigma_G$, avoiding gradient explosion on near-uniform groups.

**Audit Finding**: In the evaluated uncapped test harness, `--loss drgrpo` only eliminated $\sigma_G$ standardization. The per-sequence length denominator was not replaced by a fixed sequence constant. Thus, the mathematical mechanism of token length debiasing was not genuinely tested in the uncapped panel.

### Statistical Degrees of Freedom and Correlation Hygiene
In `sections/length_bias_iter28.tex` and `sections/length_bias_iter32.tex`, cross-seed correlations $\mathrm{corr}(\beta_L, \beta_R)$ are computed across $n = 3$ seeds for GSM8K-CoT ($df = 1$). A sample size of $n = 3$ provides zero statistical power ($p$-values of $0.59$ and $0.76$). These values must be documented strictly as descriptive trajectory summaries.

### Estimator Bias in ZVF Analysis
The mathematical demonstration in `paper_P2_zvf_falsification_note.tex` resolves a major derivation error. Given convex $h_G(p) = p^G + (1-p)^G$:
$$\mathbb{E}[\mathrm{ZVF}] = \int_0^1 h_G(p)\, dF(p) \ge h_G\left(\int_0^1 p\, dF(p)\right) = h_G(\bar{p})$$
The observed excess ZVF directly measures the variance of prompt difficulty, not algorithm divergence.

---

## 4. Empirical Audit & Claim-to-Artifact Verification

1. **Table 1 Verification (`length_bias.tex`)**:
   - Arithmetic GRPO ($n=5$): $\rho(\text{step}, \text{len}) = -0.405 \pm 0.176$, $\rho(\text{step}, \text{reward}) = 0.709 \pm 0.082$, terminal reward $0.988$.
   - GSM8K-CoT GRPO ($n=3$): $\rho(\text{step}, \text{len}) = -0.622 \pm 0.301$, $\rho(\text{step}, \text{reward}) = 0.046 \pm 0.162$, terminal reward $0.265$.
   - **Verification**: Exactly matches `experiments/results/length_bias_summary.tsv`.

2. **Uncapped Panel Artifacts**:
   - Length changes: GRPO $1004 \to 905$, $981 \to 944$, $996 \to 900$; Dr.\,GRPO $999 \to 931$, $972 \to 902$, $1000 \to 878$.
   - **Verification**: Confirmed in `experiments/tinker-runs/results/p4uncap_*.json`.
   - **Integrity Notice**: Three invalid runs were preserved under `p4uncap_drgrpo_*.invalid_actually_grpo.json`. The three rerun Dr.\,GRPO arms carry timestamps $8$ hours later with W&B logging enabled, whereas GRPO arms lacked W&B tracking. This execution discrepancy should be explicitly noted in provenance disclosures.

3. **ReAct Tool-Use Diagnostic**:
   - Reported $n = 2$ seeds on BFCLv4 with Cohen's $d = 0.667$ on dense reward.
   - **Verification**: Matches `experiments/results/berkeley/react_intervention_gap.tsv`. The empirical basis is confirmed to be a static two-seed reward reweighting rather than live agent rollouts.

---

## 5. Compilation Status & Remediation Summary

### Compilation Protocol
Compiled using Tectonic in `platform_hybrid/paper/`:
```bash
/opt/homebrew/bin/tectonic -X compile paper_P4_length_bias.tex --keep-logs --keep-intermediates --untrusted
```

### Initial Defect Manifest
1. **Undefined Cross-References**:
   `LaTeX Warning: Reference 'sec:frontier-critic-degeneracy' on page 43 undefined`
   Caused by `sections/cdh_echo_synthesis.tex` referencing a label located in `sections/critic_degeneracy_hypothesis.tex` (included in P3 but omitted from P4).
2. **Unexpanded Drafting Placeholders**:
   Five instances of `§5.X` in `sections/length_bias.tex` text and Table~\ref{tab:length-bias-horizon}.
3. **Overfull Hbox Warnings**:
   - `sections/length_bias_iter36.tex`: 9.68pt overfull in Table~\ref{tab:length-iter36-cross}.
   - `sections/length_bias_iter132.tex`: 9.35pt overfull in displayed equation chain.
   - `sections/length_bias_iter136.tex`: 9.35pt overfull in math-mode deliverables texttt list.

### Source Code Remediations Applied
- **`sections/cdh_echo_synthesis.tex`**: Encapsulated `\ref{sec:frontier-critic-degeneracy}` in `\ifcsname r@sec:frontier-critic-degeneracy\endcsname` conditional macros, falling back gracefully to companion study references when compiled standalone.
- **`sections/length_bias.tex`**: Replaced all five unexpanded `§5.X` placeholders with explicit references to `Sec.~\ref{sec:length-bias-pillar}` and the benchmark instability metric.
- **`sections/length_bias_iter36.tex`**: Reduced tabcolsep and set font to `\footnotesize`.
- **`sections/length_bias_iter132.tex`**: Formatted equation chain across multiple lines with `aligned`.
- **`sections/length_bias_iter136.tex`**: Replaced unhygienic `$\texttt{...}$` with standard `\texttt{...}`.

### Verification Result
Re-running compilation confirms:
- **Errors**: 0
- **Undefined references**: 0
- **Overfull hbox warnings**: 0
- **Output artifact**: `paper_P4_length_bias.pdf` (588.99 KiB).
