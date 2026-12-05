# Candidate Review Report (Candidate 2 — RAIT 2027 Lead)

**Segment scope**: Conference Camera-Ready Manuscripts (Lead Focus: RAIT 2027 camera-ready `outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex` & `paper_camera.tex`; Cross-evaluation: ICICC 2027, ACL ARR Oct 2026, IEEE Attribution).

---

## 1. Summary

This manuscript studies signal starvation in Group Relative Policy Optimization (GRPO) for reinforcement learning with verifiable rewards (RLVR). When all $G$ completions for a prompt receive identical rewards, advantage estimates become zero. The paper defines the Zero-Variance Fraction (ZVF) and Pairwise Contrast Density (PCD). It proposes a Bernoulli signal model $S(p, G) = p(1-p)(1 - h_G(p))$ with $h_G(p) = p^G + (1-p)^G$. The authors report empirical audits across 368 runs, a 505-task conditional utility analysis, and an adaptive group-size controller evaluation. The empirical results show that starvation is mostly easy-driven and that adaptive heuristics fire primarily on already-solved prompts. The manuscript provides valuable negative results, but it contains critical mathematical flaws, contradictory Jensen inequality derivations, an invalid empirical test for prediction T1, numerical rounding mismatches, and an overfull layout warning.

---

## 2. Strengths

- **Practical Problem Isolation**: The paper cleanly isolates within-group variance collapse in GRPO and identifies easy-driven prompt saturation.
- **Honest Reporting of Null Results**: The counterfactual trace reveals that 92.3% of adaptive escalations fire on solved prompts. This provides strong evidence against naive variance-recovery heuristics.
- **Closed-Form Signal Modeling**: The analytical signal model $S(p, G)$ provides a clear reference baseline to study group-size dynamics under i.i.d. sampling.
- **Auditable Telemetry**: The authors persist raw per-group reward tensors, enabling exact recomputation and reproduction of reported metrics.
- **Cross-Portfolio Coherence**: The core empirical telemetry aligns consistently across the conference portfolio (ICICC 2027, ACL ARR Oct 2026, and IEEE Attribution).

---

## 3. Weaknesses

- **Mathematical Contradiction in Jensen's Gap and Table I**: $h_G(p)$ is strictly convex on $[0,1]$ for $G \ge 2$. Jensen's inequality requires $\mathbb{E}[h_G(p)] \ge h_G(\mathbb{E}[p])$. The text claims measured ZVF sits above $h_G(\bar{p})$, but Table I reports negative residuals (measured ZVF below theory) across all $G$.
- **Tautological Test of Prediction T1**: The paper tests $E[\text{ZVF} \mid p] = h_G(p)$ by binning groups by empirical success rate $\hat{p}$. Because group variance is zero if and only if $\hat{p} \in \{0, 1\}$, this test evaluates an algebraic identity rather than a statistical prediction.
- **PCD Symmetry Flaw**: The paper motivates PCD to resolve the mastery-versus-incapacity ambiguity of ZVF. However, $\text{PCD} \propto p(1-p)$ is completely symmetric around $p=0.5$ and evaluates to zero at both $p=0$ and $p=1$.
- **PCD Definition Discrepancy**: Eq. (3) defines PCD as $\frac{G-1}{G}\mathbb{E}[p(1-p)]$, but describes it as the expected fraction of differing pairs. The true expected fraction of differing pairs is $2\mathbb{E}[p(1-p)]$.
- **Budget Contradiction in Table II**: The caption states "same data, budget and seeds", but the Rollouts column lists 120 rollouts for GRPO versus 186 rollouts for Adaptive-$G$ (+55% compute).
- **Run Audit Artifact Misalignment**: The 368-run audit inventory (`zvf-audit.tsv`) contains 9 distinct models, not 7. Furthermore, 318 of the 368 runs executed for only 5 steps, contradicting the text claim of 30--50 steps.
- **Layout and Typography Defects**: Compilation yields an overfull `\hbox` of 6.156pt at line 253 in `body.tex` (Table II) and unbalance columns on Page 4 (Column 2 is 75% empty).

---

## 4. Anchored Comments

### [CRITICAL] Contradiction between Table I Residual Signs and Jensen's Inequality
- **File & Lines**: `outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex`, lines 168--170, 195--204, 282--285.
- **Observation**: Line 168 states: *"At run level, measured ZVF sits above $h_G(\bar p)$ at every $G$, which is consistent with a Jensen gap"*. However, Table I lists measured ZVF as strictly below $h_G$ theory for every $G$, showing negative residuals: $-0.126$ ($G=2$), $-0.191$ ($G=4$), $-0.232$ ($G=8$), and $-0.073$ ($G=16$). Section V later admits: *"Measured ZVF falls below it at a single pooled rate (Table I), but against the correct per-step-average baseline it modestly exceeds it"*.
- **Theoretical Flaw**: For $G \ge 2$, $h_G(p) = p^G + (1-p)^G$ has second derivative $h_G''(p) = G(G-1)[p^{G-2} + (1-p)^{G-2}] > 0$ on $(0, 1)$. Strict convexity guarantees that $\mathbb{E}[h_G(p)] \ge h_G(\mathbb{E}[p])$ by Jensen's inequality. Prompt heterogeneity must produce a positive residual over pooled theory $h_G(\bar{p})$. Negative residuals in Table I contradict convexity and indicate inconsistent pooled rate estimation.
- **Remediation**:
  1. Recompute $h_G$ using the true prompt-level difficulty distribution $\mathbb{E}_{p \sim \mathcal{D}}[h_G(p)]$ or clarify the exact per-step baseline in Table I.
  2. Remove the contradictory statement in line 168.
  3. Explain that a naive pooled-rate baseline underestimates interior variance when prompt difficulty shifts across training steps.

### [CRITICAL] Tautological Empirical Conditioning in Prediction T1
- **File & Lines**: `outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex`, lines 119, 166--167.
- **Observation**: Line 119 predicts: *"(T1) the expected ZVF indicator of a group equals $h_G(p)$"*. Line 166 reports: *"T1. Binning per-group reward tensors by empirical success rate gives a ZVF indicator of 1.000 at $\hat p \in \{0,1\}$ and 0.000 in every interior bin"*.
- **Theoretical Flaw**: For binary rewards $r_j \in \{0, 1\}$, unbiased sample variance is $\widehat{\text{Var}}(r) = \frac{G}{G-1}\hat{p}(1-\hat{p})$. Group variance is zero if and only if $\hat{p} \in \{0, 1\}$. For any group with $\hat{p} \in (0, 1)$, variance is at least $\frac{1}{G} \ge \frac{1}{16} = 0.0625 \gg 10^{-6}$. Conditioning an empirical group on its own sample mean $\hat{p}$ algebraically forces ZVF to 1 at the boundaries and 0 in the interior. This tests an algebraic identity, not the statistical model $\mathbb{E}[\text{ZVF} \mid p] = h_G(p)$.
- **Remediation**:
  1. Revise Section IV-C to state clearly that binning by within-group empirical $\hat{p}$ is an algebraic sanity check on the variance threshold $\epsilon$.
  2. Test T1 properly by estimating prompt-level latent difficulty $p_i$ on independent holdout rollouts, then binning prompts by estimated $p_i$ and measuring empirical group ZVF.

### [CRITICAL] PCD Symmetry Fails to Disambiguate Mastery from Incapacity
- **File & Lines**: `outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex`, lines 14--15, 100--105, 229--236.
- **Observation**: Lines 14--15 assert: *"Because ZVF cannot tell mastery from incapacity... we promote the pairwise contrast density (PCD) as the control signal"*. Line 100 states: *"ZVF is unsigned: an all-wrong group and an all-correct group score identically. We therefore also track the pairwise contrast density"*.
- **Theoretical Flaw**: $\text{PCD} \propto p(1-p)$ is completely symmetric around $p=0.5$. When $p=1$ (mastery), $\text{PCD} = 0$. When $p=0$ (incapacity), $\text{PCD} = 0$. PCD is just as unsigned and symmetric as ZVF. It cannot differentiate solved prompts from impossible prompts. This mathematical symmetry is the exact reason why 92.3% of the adaptive controller escalations fired on all-correct groups.
- **Remediation**:
  1. Acknowledge in Section III-B that PCD is symmetric and cannot separate $p=0$ from $p=1$.
  2. State that resolving the ambiguity requires directional tracking via group reward mean $\mu_g = \hat{p}$, separating all-correct groups ($\hat{p}=1$) from all-wrong groups ($\hat{p}=0$).

### [MAJOR] Prefactor Error in Pairwise Contrast Density Equation
- **File & Lines**: `outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex`, lines 102--105.
- **Observation**: Eq. (3) defines $\text{PCD} = \frac{G-1}{G}\mathbb{E}[p(1-p)]$. Line 105 describes PCD as *"the expected fraction of within-group pairs whose rewards differ"*.
- **Mathematical Flaw**: The number of distinct pairs in a group of size $G$ is $\binom{G}{2} = \frac{G(G-1)}{2}$. For i.i.d. Bernoulli trials, the probability that a pair differs is $2p(1-p)$. The expected number of differing pairs is $\binom{G}{2} \cdot 2p(1-p) = G(G-1)p(1-p)$. The expected fraction of differing pairs is $\frac{G(G-1)p(1-p)}{G(G-1)/2} = 2p(1-p)$. The author's formula $\frac{G-1}{G}p(1-p)$ represents the expected plug-in sample variance $\mathbb{E}[\hat{p}(1-\hat{p})]$, not the fraction of differing pairs. It is off by a factor of $\frac{2G}{G-1}$.
- **Remediation**:
  1. Define Pairwise Contrast Density correctly as $\text{PCD} = 2\,\mathbb{E}[p(1-p)]$, or define it as the plug-in group variance $\mathbb{E}[\hat{p}(1-\hat{p})]$ and rename it accordingly.

### [MAJOR] Rollout Budget Contradiction in Table II
- **File & Lines**: `outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex`, lines 231--234, 238--253 (Table II).
- **Observation**: Table II caption and line 231 claim: *"same data, budget and seeds"*. However, Table II reports:
  - GRPO: 120 rollouts (+0.500 gain)
  - Dr. GRPO: 120 rollouts (+0.575 gain)
  - Dynamic sampling: 174 rollouts (+0.550 gain, +45% budget)
  - Adaptive-$G$: 186 rollouts (+0.575 gain, +55% budget)
- **Flaw**: Adaptive-$G$ used 55% more rollouts than GRPO and Dr. GRPO. The claim of "same budget" is directly false. Furthermore, Dr. GRPO achieved +0.575 gain at 120 rollouts, outperforming Adaptive-$G$ on compute efficiency.
- **Remediation**:
  1. Revise caption to: *"Four-arm open-trainer audit (same prompt data and seeds; variable rollout budgets)"*.
  2. State explicitly that Adaptive-$G$ consumed 55% more rollouts than Dr. GRPO while achieving identical held-out gain.

### [MAJOR] Inconsistency in 368-Run Audit Model Count and Step Count
- **File & Lines**: `outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex`, lines 13, 153, 278--279.
- **Observation**: The paper states: *"in a 368-run audit across seven models"* (lines 13, 153) and *"runs are single-seed early-training snapshots of 30--50 steps"* (lines 278--279).
- **Artifact Evidence**: Verification of `platform_hybrid/experiments/results/wandb_inventory/zvf-audit.tsv` reveals:
  - Exactly 368 runs, but across **nine** distinct models: `Llama-3.2-3B` (112), `Llama-3.2-1B` (107), `Qwen3-4B-Instruct` (113), `Qwen3-8B` (6), `gpt-oss-20b` (6), `NVIDIA-Nemotron-3-Nano-30B` (6), `Qwen3-30B-A3B-Instruct` (6), `Qwen3-32B` (6), `Llama-3.1-8B-Instruct` (6).
  - Model distribution is extremely skewed: 332 of 368 runs (90.2%) belong to only three models.
  - Step counts: 318 runs ran for 5 steps, 40 ran for 12 steps, 8 ran for 2 steps, 2 ran for 3 steps. The maximum step count in the audit is 12 steps, not 30--50 steps.
- **Remediation**:
  1. Correct "seven models" to "nine models" (or state the selection criteria for excluding `gpt-oss-20b` and `Llama-3.1-8B-Instruct`).
  2. Disclose the run length distribution honestly: median 5 steps, range 2--12 steps.

### [MAJOR] Undefined Experimental Setup in Table II and Audit Metrics
- **File & Lines**: `outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex`, lines 219--224, 238--253.
- **Observation**:
  - The 505-task conditional utility audit (line 222) claims a preference for $G=4$ over $G=5$ by 0.00177 ($[0.00082, 0.00270]$), but "conditional utility" is never defined.
  - Table II reports held-out gains (+0.500 to +0.575), but omits the dataset, base model, initial accuracy, training steps, and seed count.
- **Remediation**:
  1. Define conditional utility as normalized contrastive yield per compute unit: $\text{Yield} / \sqrt{G}$.
  2. Add the base model (Qwen2.5-0.5B), task (synthetic arithmetic), and baseline accuracy in Table II.

### [MINOR] Marginal Reduction Rounding Discrepancies
- **File & Lines**: `outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex`, lines 217--218; Table I; Fig. 1b.
- **Observation**:
  - Line 217 states: *"0.075 from $G=2$ to 4, but only 0.059 from $G=8$ to 16"*.
  - In Table I: $0.838 - 0.764 = 0.074$ (Fig. 1b also prints `+0.074`). The text says 0.075.
  - In Table I: $0.691 - 0.631 = 0.060$, and GU is $0.369 - 0.309 = 0.060$. The text and Fig. 1b say 0.059.
  - In Table I: $G=4$ residual is printed as $-0.191$, whereas $0.764 - 0.954 = -0.190$.
- **Root Cause**: Unrounded raw data differences ($0.8380 - 0.7635 = 0.0745 \approx 0.075$; $0.6906 - 0.6312 = 0.0594 \approx 0.059$; $0.7635 - 0.9544 = -0.1909 \approx -0.191$) were mixed with 3-decimal rounded table entries.
- **Remediation**: Harmonize rounding across text, tables, and figures. Use 0.074 and 0.060 consistently when displaying 3-decimal rounded metrics.

### [MINOR] Notation Switching Between $G$ and $K$
- **File & Lines**: `outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex`, lines 36, 83--87, 103, 108.
- **Observation**: Section I and Section III-C use $G$ for group size. Section III-A introduces $K$ in Eq. (2) and line 83 (*"each with $K$ sampled completions"*), then switches back to $G$ in line 103.
- **Remediation**: Replace $K$ with $G$ in Section III-A and Eq. (2).

### [MINOR] Inaccurate RLVR Definition Citation
- **File & Lines**: `outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex`, line 33, citation [1].
- **Observation**: Line 33 cites Ouyang et al. (2022) [1] (InstructGPT) for the statement: *"Reinforcement learning with verifiable rewards (RLVR) trains a language model against a programmatic checker... instead of a learned reward model [1]"*. InstructGPT introduced RLHF with a learned reward model, not RLVR with programmatic checkers.
- **Remediation**: Cite true RLVR papers (e.g., DeepSeek-R1 [3] or DeepSeekMath [2]).

### [SUGGESTION] Justify the 0.3 Heuristic Threshold
- **File & Lines**: `outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex`, line 297--298.
- **Observation**: Conclusion recommends: *"a rise of more than 0.3 sustained over ten steps is a warning"*. This threshold appears without prior empirical derivation in Section IV.
- **Remediation**: Link this threshold to the Spearman $\rho = 0.56$ collapse telemetry in Section IV-B.

---

## 5. Arithmetic Verification Table

| Location | Claimed Value | Recomputed / Source Value | Status | Finding & Root Cause |
| :--- | :--- | :--- | :--- | :--- |
| **Table I, G=2** | Measured: 0.838, Theory: 0.964, Res: $-0.126$, GU: 0.162 | Diff: $-0.126$; GU: 0.162 | **PASS** | Negative residual contradicts Jensen claim in Sec IV-C. Implied $p=0.9816$. |
| **Table I, G=4** | Measured: 0.764, Theory: 0.954, Res: $-0.191$, GU: 0.236 | Printed: $-0.190$; Raw: $-0.1909$ | **FAIL (-0.001)** | Table I shows $-0.191$ due to unrounded subtraction. As printed, $0.764-0.954=-0.190$. |
| **Table I, G=8** | Measured: 0.691, Theory: 0.923, Res: $-0.232$, GU: 0.309 | Diff: $-0.232$; GU: 0.309 | **PASS** | Negative residual contradicts Jensen claim in Sec IV-C. Implied $p=0.9899$. |
| **Table I, G=16** | Measured: 0.631, Theory: 0.704, Res: $-0.073$, GU: 0.369 | Diff: $-0.073$; GU: 0.369 | **PASS** | Negative residual contradicts Jensen claim in Sec IV-C. Implied $p=0.9782$. |
| **Sec IV-D, l. 217 vs T1** | Marginal reduction $G=2 \to 4$: "0.075" | Table I: $0.074$; Fig 1b: `+0.074` | **FAIL (+0.001)** | Raw data difference is $0.0745$. Text rounds up to 0.075; Table I and Fig 1b report 0.074. |
| **Sec IV-D, l. 218 vs T1** | Marginal reduction $G=8 \to 16$: "0.059" | Table I: $0.060$; GU diff: $0.060$ | **FAIL (-0.001)** | Raw data difference is $0.0594$. Text & Fig 1b report 0.059; Table I entries subtract to 0.060. |
| **Table II, Rollouts** | Caption: "same budget" | GRPO: 120, Dr. GRPO: 120, Dyn: 174, Adapt: 186 | **FAIL (Contradiction)** | Adaptive-$G$ consumed 186 rollouts (+55% budget). Caption assertion is false. |
| **Sec IV-A, l. 143** | Stored GSM8K: 0.130, 0.190, 0.155 (pooled 0.1583) | $(0.130+0.190+0.155)/3 = 0.15833$ | **PASS** | Exact match. |
| **Sec IV-E, l. 260** | Trace: 1,723 of 1,867 escalations (92.3%) all-correct | $1,723 / 1,867 = 0.92287$ | **PASS** | Exact match to `summary.json`. |
| **Sec IV-E, l. 257** | Degenerate: 461 of 640 prompt-step pairs | $427 + 34 = 461$ | **PASS** | Exact match. |
| **Sec IV-D, l. 222** | 505-task audit: $G=4$ over $G=5$ by 0.00177 [0.00082, 0.00270] | Point: 0.001767; CI: [0.000818, 0.002704] | **PASS** | Exact match to `summary.json`. |
| **Abstract / Sec IV-B** | 368-run audit across 7 models | Inventory: 368 runs across 9 models | **FAIL (Mismatch)** | Inventory contains 9 models. 90.2% of runs are on only 3 models. Max steps $\le 12$. |

---

## 6. Build & Layout Verification Results

### Compilation Telemetry (Tectonic)
- **Engine**: Tectonic v0.15.0 (XeTeX-based)
- **Target**: `papers/rait2027/paper_camera.tex`
- **Exit Status**: Clean exit (code 0)
- **Page Count**: Exactly 4 pages (112.9 KiB)

### Observed Diagnostic Warnings
1. `body:253: Overfull \hbox (6.15607pt too wide) in paragraph at lines 243--253` [HIGH SEVERITY]
2. `body:56: Underfull \hbox (badness 1755) in paragraph at lines 54--56` [LOW SEVERITY]
3. `body:88: Underfull \vbox (badness 10000) has occurred while \output is active` [MEDIUM SEVERITY]
4. `body:265: Underfull \hbox (badness 7685) in paragraph at lines 255--265` [MEDIUM SEVERITY]
5. `paper_camera.bbl:72: Underfull \hbox (badness 3623) in paragraph at lines 69--72` [LOW SEVERITY]

### Layout Analysis and Page 4 Balancing
- **Page 4 Column Imbalance**: Column 1 contains text from $y = 51.0\text{pt}$ to $y = 718.1\text{pt}$ (full column). It includes Discussion, Conclusion, and References [1]--[8]. Column 2 contains only References [9]--[13] ($y = 52.6\text{pt}$ to $y = 230.9\text{pt}$), leaving 75% of the column completely blank.
- **Compliance Violation**: IEEEtran conference style mandates balanced columns on the final page.

---

## 7. Recommended Source Code Edits

### Edit 1: Resolve Overfull `\hbox` (6.156pt) at Line 253 in `body.tex`
Adjust `\tabcolsep` before `\begin{tabular}` in Table II:
```latex
% File: outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex
% Line: 242-243
\begin{table}[t]
\caption{Four-arm open-trainer audit (same prompt data and seeds; variable rollout budgets).}
\label{tab:arms}
\centering
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lccc@{}}
\toprule
Arm & Held-out gain & Mean ZVF & Rollouts \\
\midrule
GRPO & +0.500 & 0.25 & 120 \\
Dr.\ GRPO~\cite{liu2025understanding} & +0.575 & 0.27 & 120 \\
Dynamic sampling~\cite{yu2025dapo} & +0.550 & 0.00 & 174 \\
Adaptive-$G$ & +0.575 & 0.23 & 186 \\
\bottomrule
\end{tabular}
\end{table}
```
*Verification*: Tested and verified with Tectonic. The 6.156pt overfull warning is eliminated completely.

### Edit 2: Balance Columns on Page 4 in `paper_camera.tex`
Add `\usepackage{balance}` in `paper_camera.tex`:
```latex
% File: outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/paper_camera.tex
\documentclass[conference]{IEEEtran}
\IEEEoverridecommandlockouts
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{textcomp}
\usepackage{xcolor}
\usepackage{url}
\usepackage{balance}
\begin{document}
...
\balance
\input{body}
...
```

### Edit 3: Correct Group Size Notation in Section III-A
Replace $K$ with $G$ in lines 83--87 of `body.tex`:
```latex
% File: outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex
% Line: 83-87
For a batch $\mathcal{B}_t$ of prompt groups at step $t$, each with $G$
sampled completions and rewards normalised to $[0,1]$,
\begin{equation}
\mathrm{ZVF}_t = \frac{1}{|\mathcal{B}_t|}\sum_{g\in\mathcal{B}_t}
\mathbb{1}\!\left[\widehat{\mathrm{Var}}(r_{g,1},\dots,r_{g,G}) \le \epsilon\right],
\end{equation}
```

### Edit 4: Fix Discrepant Marginal Reduction Numbers
Harmonize rounding in lines 217--218 of `body.tex`:
```latex
% File: outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex
% Line: 217-218
The marginal ZVF reduction shrinks with $G$: 0.074 from $G=2$ to 4, but only
0.060 from $G=8$ to 16.
```

### Edit 5: Clarify Jensen Inequality and Residual Direction in Section IV-C
Revise lines 168--170 of `body.tex`:
```latex
% File: outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex
% Line: 168-170
Measured ZVF in Table~\ref{tab:gsweep} falls below the single pooled-rate baseline
$h_G(\bar p)$, because an aggregated $\bar p$ fails to capture per-step prompt difficulty
shifts; when evaluated against the per-step mean, measured ZVF modestly exceeds the
theoretical expectation due to the convexity of $h_G(p)$ (Jensen's inequality).
```

---

## 8. Cross-Evaluation Across Conference Portfolio

| Manuscript | Venue | Key Overlapping Claims | Consistency Status | Critical Divergence or Concern |
| :--- | :--- | :--- | :--- | :--- |
| **RAIT 2027** (`body.tex`) | IEEE RAIT | ZVF (0.72--0.77), $S(p, G)$ model, 368 runs, 505 tasks, Adaptive-$G$ 4-arm (+0.575 at 186 rollouts), 92.3% fires. | Lead Paper | Contains Jensen residual contradiction, T1 empirical tautology, PCD symmetry defect, and Table II rollout budget contradiction. |
| **IEEE Attribution** (`paper.tex`) | IEEE Conf | Imports ZVF definition, 0.72--0.77 rate, 368 runs, 505 tasks, Adaptive-$G$ trace (1,723/1,867 = 92.3%), ANOVA $\eta^2$ values, 14 suites. | Consistent Telemetry | Clarifies veRL/OpenRLHF as dry-run launch plans (not pooled), avoiding some attribution ambiguities present in RAIT. |
| **ACL ARR Oct 2026** (`body.tex`) | ACL ARR | Framework vs algorithm ANOVA (marginal $\eta^2$ 0.546 vs 0.558, sum 1.897), PPO/GRPO null ($\Delta = -0.002, p = 0.374$). | High Consistency | Identical statistical exhibits E-1 through E-7 to Section IV-D of IEEE Attribution. |
| **ICICC 2027** (`paper_camera.tex`) | Springer LNCS | Fourteen-lane receipt governance, terminal states, VerilogEval 41.35%, Omni-MATH 51.31%, SWE-bench Pro 0.274%. | High Consistency | Exact match to the campaign results reported in Section IV-F of IEEE Attribution. |

**Portfolio Conclusion**: The experimental numbers are consistent across the portfolio, demonstrating shared telemetry pipelines. However, RAIT 2027 carries the highest density of theoretical and mathematical vulnerabilities, specifically regarding PCD symmetry, Jensen's inequality residual sign definitions, and budget comparability. Applying the recommended remediations will protect the submission against critical reviewer rejection.
