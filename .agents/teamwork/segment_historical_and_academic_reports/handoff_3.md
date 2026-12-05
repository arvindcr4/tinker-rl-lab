**Segment scope**: Historical milestones and academic defense reports across Phase 1 (`Phase1_Project_Report_ZVF.tex`), Semester 3 (`group6-original-report.tex`, `main-track-paper.tex`), Semester 4 (`P8-fraud.tex`), and supporting provenance (`REVIEW43_ERRATUM.md`, `EXPERIMENTS.md`, `claim_lineage_review43.json`, `p0_gsm8k_paired.md`, `CONTRIBUTIONS.md`).

# Potential Mistakes and Improvements

- **[Critical] Methodological Divergence Between Canonical GRPO Objective and Empirical REINFORCE Runner (Unmasked Prompt Tokens and Missing Trust Region)**
  - *Location*: `Phase1_Project_Report_ZVF.tex` (Eq. 855–866, p. 34), `group6-original-report.tex` (Eq. 370–381, Table 4.1, p. 15), `main-track-paper.tex` (Section 1.2, p. 2).
  - *Observation*: The mathematical exposition in Phase 1 (Eq. 856) and Semester 3 (Eq. 370) formalizes GRPO as a PPO-clipped surrogate objective with importance sampling ratios $\rho_i = \pi_\theta / \pi_{\theta_{\text{old}}}$ and a frozen reference-policy KL penalty $\beta \mathbb{D}_{\text{KL}}[\pi_\theta \| \pi_{\text{ref}}]$. However, Table 4.1 (`tab:grpo-fidelity`) in `group6-original-report.tex` explicitly confirms that the central training runner in `platform_tinker/tinkerrl/grpo.py` implements: (1) no probability ratio ($\rho_i$ omitted), (2) no clipping mechanism, (3) no reference policy or KL divergence penalty, and (4) unverified completion token masking. The NeurIPS main-track paper further documents that $61.6\%\text{--}89.6\%$ of the loss magnitude originates from unmasked prompt tokens.
  - *Impact*: The empirical runner is an unclipped, unregularized REINFORCE loop with a group-mean baseline, corrupted by prompt-token gradients. Attributing observed dynamics, training collapses, or algorithm comparisons to canonical GRPO properties is mathematically invalid.
  - *Remediation*: Explicitly align the mathematical definitions with the executed code. State that the audited runner is a group-normalized REINFORCE variant without clipping or reference regularization. Mask prompt tokens (`labels = -100`) across all training call sites before drawing conclusions about group-relative RL dynamics.

- **[Critical] PPO vs. GRPO Ranking Reversal Founded on Unresolved Artifact Contradiction (The 0.225 vs. 0.350 PPO Discrepancy)**
  - *Location*: `group6-original-report.tex` (lines 194, 280, 551, 708, 722), `REVIEW43_ERRATUM.md` (line 6), `claim_lineage_review43.json` (line 6).
  - *Observation*: The primary thesis of stack identifiability (Figure 6.1 Panel D, lines 280, 781, 875) asserts that algorithm rankings reverse between model families: Qwen3-8B is reported to favor GRPO ($0.344$ vs. PPO $0.225$), while Llama-3.1-8B-Instruct favors PPO ($0.975$ vs. GRPO $0.844$). However, lines 194, 551, and 722 admit that the archived result ledger records Qwen3-8B PPO at $0.225$, whereas the statistical summary records $0.350$. 
  - *Impact*: If PPO performance is $0.350$, the margin relative to GRPO ($0.344$) changes from $+0.119$ to $-0.006$. PPO outperforms GRPO on both models, eliminating the observed ranking reversal. `REVIEW43_ERRATUM.md` confirms: "Ranking reversal is unresolved, not an established central finding." Claiming an empirical ranking reversal based on contradictory archived artifacts invalidates the core stack-identifiability claim.
  - *Remediation*: Withdraw the ranking reversal claim. Re-evaluate Qwen3-8B PPO from verified raw step logs, or state that the ranking direction cannot be established without run-level trace reconstruction.

- **[Critical] Severe Internal Inconsistency and Metric Conflation in Qwen3-8B GSM8K Baselines and Final Scores**
  - *Location*: `group6-original-report.tex` (Table 5.2, Table 5.3, Table 5.10, lines 731, 1073), `main-track-paper.tex` (Table 9, Table 11, Table 12, Table 29), `Phase1_Project_Report_ZVF.tex` (Table 5.2, Table 5.4).
  - *Observation*: Reported Qwen3-8B GSM8K performance values contradict each other across sections and manuscripts:
    1. Table 5.2 in the capstone report records base performance at $7\%$ and final performance at $100\%$.
    2. Table 5.3 records last-10 training mean at $0.9437$.
    3. Table 5.10 records five seeded runs peaking at $62.5\%\text{--}87.5\%$ with last-10 means of $0.275\text{--}0.350$.
    4. Table 9 in the NeurIPS paper records last-10 reward at $85.6\%$ (and $84.4\%$).
    5. Table 12 in the NeurIPS paper records the exact same checkpoint (`s=42`) with last-10 reward at $98.8\%$.
    6. Table 11 and Table 29 record a baseline of $89.8\%$ moving to $94.2 \pm 0.5\%$ ($p = 0.006$).
    7. Finding 5 and Section 6.4 (line 731) record baseline at $82.0\%$ moving to $83.3 \pm 2.2\%$ ($p = 0.26$).
  - *Impact*: The manuscripts mix on-policy training-batch rollout rewards (which reflect strict XML format compliance starting at 7%) with held-out greedy test set accuracies (82.0% baseline). Conflating format reward with mathematical accuracy distorts the empirical baseline and obscures actual model capability.
  - *Remediation*: Reconcile all tables to reference a single validated run inventory. Distinctly separate on-policy training rollout reward from held-out test evaluation benchmarks. Clearly label each table with its evaluation protocol, prompt set, and decoding temperature.

- **[Critical] In-Sample Train-Test Data Leakage and Unstable Baseline Recall in Semester 4 P8 Fraud Report**
  - *Location*: `platform_hybrid/sem 4 work/P8-fraud.tex` (Section 4.1, `sections/p8_evidence.tex`, lines 44–53), `platform_hybrid/paper/archive/absorbed/P08_fraud/paper_P8_fraud.tex`.
  - *Observation*: Section 4.1 explicitly admits: "The calibration and robustness pipeline that produces these tables fits on the full `fraud_data.csv` and scores `test_data.csv`, whose rows are a subset of `fraud_data.csv`; the training set therefore overlaps the evaluation rows, which inflates the absolute AUC toward 1.0 and drives top-2% caught-recall to 1.000." Furthermore, baseline recall@K=2% for `XGB-24full` fluctuates wildly across subsections: $0.778$ (Table 21), $0.9931$ (p. 23), $0.951$ (Table 49), $0.9792$ (p. 40), $0.389$ (p. 44), $0.368$ (p. 45), and $1.000$ (Table 51). The drop from $0.979$ to $0.389$ on page 44 is incorrectly attributed to "xgboost 3.x + numpy 2.x" library updates rather than removing in-sample data leakage.
  - *Impact*: In-sample evaluation invalidates all empirical calibration, precision-recall, and threshold transfer results in Sections 4–7. Evaluating decision regret and cost frontiers on leaked training data overstates tree performance and invalidates comparisons with the LLM sensor.
  - *Remediation*: Re-run all downstream scripts strictly on disjoint partitions (`train_data.csv` with 40,000 rows, `test_data.csv` with 10,000 rows). Eliminate all in-sample evaluation tables. Report a single, verified set of leakage-free metrics.

- **[Critical] Cross-Domain Evidence Transplantation: Phase 1 RL Telemetry Detector Injected into Semester 4 Credit-Card Fraud Manuscript**
  - *Location*: `platform_hybrid/sem 4 work/P8-fraud.tex` (Section 4.18, `sections/p8_reproducible_detector.tex`), `platform_tinker/reports/esa_phase1/Phase1_Project_Report_ZVF.tex` (Section 5.8, Table 5.2, Table 7.1).
  - *Observation*: Section 4.18 of `P8-fraud.tex` evaluates a logistic regression classifier on RL training-step reward tensors (`zvf`, `reward_mean`, `adv_std`, `lag1_autocorr`) across four RL methods (`grpo`, `aero`, `areal`, `gift`) with $N=160$ rows ($120$ surrogate vs. $40$ genuine), reporting an AUROC of $0.838 \pm 0.010$ vs. $0.426 \pm 0.027$ reward-only. This section is a verbatim transplant of the RL telemetry auditor from Phase 1 (`Phase1_Project_Report_ZVF.tex`).
  - *Impact*: RL policy-gradient telemetry tensors have no relevance to credit-card fraud detection, XGBoost tabular scoring, or FinCEN SAR drafting. Inserting unadapted RL experiments into a fraud detection paper creates severe cross-domain evidence confusion and damages scientific integrity.
  - *Remediation*: Remove Section 4.18, Section 6.8, and all cross-paper references to `P5`, `P6`, `P7`, `GRPO`, and `ZVF` from `P8-fraud.tex`.

- **[Major] Contradictory Statistical Test Formulations and Sample Sizes for Held-Out GSM8K Null Finding ($p=0.26$ and $p=0.539$)**
  - *Location*: `group6-original-report.tex` (lines 102, 130, 217, 264, 286, 545, 731, 781, 798, 1064, 1073), `platform_hybrid/experiments/p0_gsm8k_paired.md` (lines 4, 28), `REVIEW43_ERRATUM.md` (lines 7–8).
  - *Observation*: The headline negative result ($82.0\% \to 83.3\%$) contains conflicting statistical descriptions:
    1. Line 731 defines $p=0.26$ as a one-sample test ($t=1.32$) comparing the 5-seed GRPO mean against a fixed base score ($82.0\%$).
    2. Line 1064 defines $p=0.26$ as a between-group test treating the five GRPO runs and the base model as independent samples at the run level.
    3. The text repeatedly injects the phrase `paired per-prompt p=0.539 (evaluated on a random 50-problem subset)`. However, the provenance artifact `p0_gsm8k_paired.md` explicitly proves that $p=0.539$ was computed on $n=200$ paired prompts ($t=0.614$), not on 50 prompts.
  - *Impact*: Conflating one-sample and independent two-sample test designs undermines the statistical validity of the claim. Describing an evaluation on $n=200$ paired prompts as a "random 50-problem subset" creates an unverified data provenance discrepancy.
  - *Remediation*: Unify the statistical test reporting. Specify the exact degrees of freedom and test formula. Correct the sample size in the text from 50 to 200 paired prompts to match `p0_gsm8k_paired.md`.

- **[Major] Statistical Pseudoreplication: Autocorrelated Training Step Trajectories Treated as Independent Replicates**
  - *Location*: `group6-original-report.tex` (Section 5.4, p. 70–71), `main-track-paper.tex` (Table 7, Table 19, Figure 13, Table 27, Table 30).
  - *Observation*: Multiple inferential tables evaluate two-sample Welch $t$-tests, Mann-Whitney $U$ tests, and binomial $Z$-tests across consecutive training steps within single-seed runs. For example, Table 19 treats the last 10 steps of two single-seed runs as $n_A=10$ and $n_B=10$ independent samples to claim effect size $d=12.75$ and $p < 0.001$. In Section 5.4, 128 rollouts generated across 8 prompts ($G=16$ completions per prompt) are treated as independent binary trials, ignoring intra-prompt clustering.
  - *Impact*: Successive training steps along a single trajectory are autocorrelated time-series observations, not independent replicates. Treating them as independent artificially inflates sample size, yielding spurious statistical significance ($p < 10^{-10}$).
  - *Remediation*: Remove all hypothesis tests that treat training steps within a single run as independent samples. Compute statistical tests exclusively across independent random seeds ($N \ge 5$) on held-out evaluation benchmarks. Cluster standard errors at the prompt level.

- **[Major] Inclusion of Synthetic Data and Dry-Run Fallbacks in Empirical Comparison Tables**
  - *Location*: `main-track-paper.tex` (Table 9, Table 10, Table 28, Section 5.2).
  - *Observation*: Table 28 in the NeurIPS main-track paper lists the 5-seed arithmetic accuracy for Tinker (GRPO) ($0.999 [0.997, 1.000]$) as `synth. (mean ± SE, n=5)`. This synthetic entry is used in Table 10 to claim an empirical 5-seed result and tested with Welch $t$-tests against real baselines. Additionally, Section 5.2 and Table 9 state that the `verl` and `OpenRLHF` rows are "deterministic dry-run fallbacks."
  - *Impact*: Fabricated or synthetic data points presented alongside real empirical runs violate empirical reporting standards.
  - *Remediation*: Purge all synthetic numbers and dry-run fallback rows from empirical tables and statistical tests. Report only verified runs executed on real backends.

- **[Major] Unresolved Group-Size Sweet Spot Contradictions Across Research Phases ($G=4$ vs. $G=8$ vs. $G=32$)**
  - *Location*: `Phase1_Project_Report_ZVF.tex` (Section 5.3, Table 5.3, line 1018), `main-track-paper.tex` (Table 9, Figure 17, Section 9.1).
  - *Observation*: The optimal group size recommendation contradicts itself across phases:
    1. In Phase 1 single-seed sweep, $G=4$ appeared optimal ($+0.125$ held-out gain on $n=8$), but the 3-seed matched-token campaign showed $G=4$ had zero gain ($+0.000$), performing worse than $G=2, 8, 16$ ($+0.083$).
    2. In the NeurIPS paper, Table 9 reports that $G=8$ achieves peak reward ($100\%$) and the highest last-10 reward ($84.4\%$).
    3. Conversely, Figure 17 plots $G=8$ with a last-10 reward of $0.34$ and annotates $G=4$ ($0.52$) as the empirical sweet spot.
    4. Section 9.1 contradicts both by arguing that critic-free RL requires careful group-size selection at $G=32$.
  - *Impact*: Readers cannot determine whether $G=4$, $G=8$, or $G=32$ is the optimal operating regime. Point estimates from single-seed runs fail to support universal group-size claims.
  - *Remediation*: Clearly state that single-seed sweeps cannot establish a universal group-size optimum. Reconcile the numerical values between Table 9 and Figure 17, and present group size as a trade-off between exploration density and compute budget.

- **[Major] Direct Factual Contradiction in Aerospace DPO Outcomes (Negative in CONTRIBUTIONS.md vs. Positive in TeX)**
  - *Location*: `platform_hybrid/sem 3 work/CONTRIBUTIONS.md` (line 14), `group6-original-report.tex` (lines 629, 1117), `REVIEW43_ERRATUM.md` (line 9).
  - *Observation*: `CONTRIBUTIONS.md` records: "Arumugam Chetty K: Aerospace-domain DPO pipeline and formal analysis. The submitted negative result showed that the small preference set did not improve the chosen keyword metric." In contrast, `group6-original-report.tex` states: "Arumugam's DPO keyword experiment shows a large relative improvement under a tiny data regime... Positive low-data result; not a broad RL claim" (line 629, line 1117).
  - *Impact*: Direct contradiction between the formal contribution registry and the manuscript text leaves the scientific outcome of this experiment unverified.
  - *Remediation*: Reconcile the text with verified experiment logs. If run-level artifacts are missing, formally document this experiment as unresolved pending raw data recovery.

- **[Major] Mathematical Ambiguity in Reward Normalization, Format Conflation, and ZVF Hygiene on Dense Rewards**
  - *Location*: `group6-original-report.tex` (Eq. 361, line 843), `Phase1_Project_Report_ZVF.tex` (Eq. 787).
  - *Observation*: 
    1. Eq. 361 defines advantage as $\hat{A}_i = (r_i - \bar{r})/(\sigma_r + \epsilon)$. When rewards are binary and all identical, $r_i - \bar{r} = 0$, guaranteeing $\hat{A}_i = 0$ as long as $\epsilon > 0$. However, neither paper defines numerical tolerance for floating-point rewards. For dense/partial rewards (e.g. Madhu's pipeline with observed early ZVF 0.10, line 843), small floating-point variations cause $\sigma_r > 0$, preventing exact zero detection ($\sigma_r = 0$).
    2. The capstone report states that rewards sum format correctness (0/1) and answer correctness (0/1) to a maximum of 2.0 (p. 67), but later defines reward as pass rate $k/128 \in [0, 1]$ (p. 69). Format compliance without correct answers yields a reward of 0.50, which is conflated with 50% task accuracy.
  - *Impact*: Unclear reward definitions allow format learning to be misinterpreted as task reasoning. Undefined epsilon tolerances prevent reliable ZVF evaluation on continuous reward surfaces.
  - *Remediation*: Define an explicit threshold for zero-variance detection under dense rewards ($|\sigma_r| < \tau$). Strictly decouple format compliance penalties from verifiable task accuracy.

# Minor Corrections and Typos

- **Injected Macro-Expansion Redundancy**: `group6-original-report.tex` repeatedly includes the literal string `($p=0.26, paired per-prompt p=0.539 (evaluated on a random 50-problem subset)$) under the chosen test ($p=0.26, paired per-prompt p=0.539 (evaluated on a random 50-problem subset)$)` (e.g. lines 102, 130, 217, 264, 286, 545, 731, 781, 798, 1064, 1073). Clean up this repetitive macro expansion.
- **Degrees-of-Freedom Discrepancy**: Advantage standard deviation is written with population variance $1/G$ in Eq. 361 and Eq. 787, whereas sample standard deviation $1/(G-1)$ is used in standard empirical statistics. At small group sizes ($G=2$), this shifts the advantage magnitude by $\sqrt{2}$, confounding group-size sweeps. Standardize the degrees-of-freedom convention.
- **Discordant Metric Reporting for Kimi-K2 and Llama-3.1**: In `main-track-paper.tex`, Table 9 reports Kimi-K2 last-10 reward as $62.5\%$, while the footnote on page 29 reports $80.0\%$. Table 9 and Table 18 report Modal PPO Llama-3.1-8B-Instruct last-10 reward as $97.5\%$, whereas Figure 12 and Table 27 report $95.0\%$. Unify these values.
- **Informal Academic Phrasing**: `group6-original-report.tex` contains colloquial terms ("stuff", "screws up", "chokes", p. 16, 33, 56) and unedited team metadata headers (e.g. `5.3.4 HumanEval Coding Results (Madhu)`). Replace with formal academic tone.
- **Missing Figure in P8 Fraud**: Page 30 of `P8-fraud.tex` renders the placeholder text `[figure p8_noisy_sensor.pdf pending regeneration]`. Regenerate and embed the graphic.
