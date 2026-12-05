# Handoff Report — Segment 5 Analyst 3 (Empirical & Mathematical Consistency)

## 1. Observation
- **Mathematical Divergence**: `Phase1_Project_Report_ZVF.tex` (Eq. 855–866) and `group6-original-report.tex` (Eq. 370–381) define canonical PPO-clipped GRPO with probability ratio $\rho_i$ and KL penalty $\beta \mathbb{D}_{\text{KL}}$. In contrast, `group6-original-report.tex` Table 4.1 (`tab:grpo-fidelity`) confirms that the central runner implements: probability ratio $\rho_i = \text{No}$, PPO clip = $\text{No}$, reference KL penalty = $\text{No}$, and completion token masking = $\text{Partial/unverified}$. Main-track paper Section 1.2 confirms $61.6\%\text{--}89.6\%$ of loss magnitude comes from unmasked prompt tokens.
- **PPO Ranking Artifact**: `group6-original-report.tex` lines 194, 551, and 722 show Qwen3-8B PPO last-10 online reward recorded as $0.225$ in the result ledger, but $0.350$ in the statistics summary. Comparing GRPO ($0.344$) against $0.225$ yields $+0.119$ (GRPO wins), while against $0.350$ yields $-0.006$ (PPO wins). `REVIEW43_ERRATUM.md` line 6 confirms: "Ranking reversal is unresolved, not an established central finding."
- **GSM8K Metric Contradictions**: Qwen3-8B GSM8K scores fluctuate across documents: Table 5.2 records $7\% \to 100\%$; Table 5.3 records last-10 mean $0.9437$; Table 5.10 records last-10 means of $0.275\text{--}0.350$; Table 9 records $85.6\%$; Table 12 records $98.8\%$; Table 11/29 records $89.8\% \to 94.2 \pm 0.5\%$ ($p=0.006$); line 731 records $82.0\% \to 83.3 \pm 2.2\%$ ($p=0.26$).
- **Statistical Formulations**: Line 731 defines $p=0.26$ as a one-sample test ($t=1.32$); line 1064 defines it as an independent between-group test. Text cites `p=0.539 (evaluated on a random 50-problem subset)`, but provenance file `p0_gsm8k_paired.md` (lines 4, 28) shows $p=0.539$ was evaluated on $n=200$ paired prompts ($t=0.614$).
- **P8 Fraud Leakage and Cross-Domain Transplant**: `P8-fraud.tex` Section 4.1 explicitly admits XGBoost models fit on full `fraud_data.csv` and score `test_data.csv` (a subset of `fraud_data.csv`), inflating AUC toward 1.0. Baseline recall@K=2% jumps from $0.368$ to $1.000$. Section 4.18 verbatim copies the Phase 1 RL telemetry detector ($N=160$ rows, 4 RL methods `grpo`, `aero`, `areal`, `gift`, AUROC $0.838$) into the fraud detection paper.
- **DPO Outcome Contradiction**: `CONTRIBUTIONS.md` line 14 states Arumugam's DPO keyword result was negative ("did not improve the chosen keyword metric"), whereas `group6-original-report.tex` lines 629 and 1117 report it as a positive low-data result.

## 2. Logic Chain
1. *Theory vs. Code*: Claiming properties of PPO clipping, trust regions, or reference regularization while running an unclipped, unregularized REINFORCE loop with $61.6\%\text{--}89.6\%$ prompt-token gradient corruption invalidates algorithmic claims.
2. *Ranking Reversal*: The central stack-identifiability thesis relies on Qwen3-8B favoring GRPO over PPO. Because Qwen3-8B PPO performance is ambiguous ($0.225$ vs. $0.350$), the direction of $\Delta_A$ is indeterminate ($+0.119$ vs. $-0.006$). The ranking reversal is an unverified artifact.
3. *Metric Conflation*: Base models starting at $7\%$ training reward reflect zero format compliance under strict syntax checkers, while base accuracy is $82.0\%$ under standard greedy decoding. Conflating format reward with task capability generates inflated learning-curve narratives.
4. *Data Leakage*: Fitting decision trees on the entire dataset and evaluating on a subset leaks labels into training, producing near-perfect AUC ($0.999$) and invalidating calibration and cost analyses.
5. *Evidence Lineage*: The presence of Phase 1 RL method-trace classifiers inside a credit-card fraud manuscript represents uncurated copy-paste artifact reuse across unrelated research phases.

## 3. Caveats
- No original run GPUs were re-executed during this review; findings are based on cross-examination of LaTeX sources, published PDFs, and committed provenance JSON/MD files.
- The underlying cause of the PPO ledger discrepancy ($0.225$ vs. $0.350$) cannot be adjudicated without access to the original W&B run IDs or raw step logs.

## 4. Conclusion
The historical and academic reports across Phases 1, Sem 3, and Sem 4 exhibit severe empirical and mathematical inconsistencies. Core algorithmic claims (canonical GRPO stability, stack-conditioned ranking reversals, and tree-vs-LLM fraud tradeoffs) are confounded by runner divergence (unmasked prompt tokens, omitted clipping/KL), conflicting summary artifacts, train-test leakage, and cross-domain text transplantation. The candidate review at `segment_historical_and_academic_reports/handoff_3.md` provides an objective, itemized assessment with actionable remediations.

## 5. Verification Method
- **Inspect Mathematical Definitions**: View `group6-original-report.tex:370` and compare with `group6-original-report.tex:411` (Table 4.1).
- **Inspect PPO Conflict**: Search `0.225` in `group6-original-report.tex` (lines 194, 280, 551, 708, 722) and compare with `REVIEW43_ERRATUM.md:6`.
- **Inspect Sample Size Discrepancy**: Search `0.539` in `group6-original-report.tex:102` (claims 50 prompts) and view `platform_hybrid/experiments/p0_gsm8k_paired.md:4` (proves 200 prompts).
- **Inspect Data Leakage**: View `platform_hybrid/paper/archive/absorbed/P08_fraud/sections/p8_evidence.tex:44-53`.
- **Inspect Transplanted RL Detector**: View `platform_hybrid/paper/archive/absorbed/P08_fraud/sections/p8_reproducible_detector.tex:1-30` and compare with `Phase1_Project_Report_ZVF.tex:1131-1155`.
