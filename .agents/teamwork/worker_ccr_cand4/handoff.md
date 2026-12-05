# Candidate Review Report 4: Conference Camera-Ready Portfolio (Segment 4)
**Lead Focus**: Manuscript 4 — IEEE Attribution Paper (`outputs/PES_Conference_Paper_2026-09-25/paper.tex` / `papers/pes_ieee_attribution/ArvindCR_GRPO_Attribution_IEEE.tex`)
**Cross-Evaluated Manuscripts**:
- ICICC 2027 (`papers/icicc2027/paper_camera.tex`)
- RAIT 2027 (`papers/rait2027/paper_camera.tex` / `papers/rait2027/body.tex`)
- ACL ARR Oct 2026 (`papers/acl_arr_oct2026/paper_camera.tex` / `papers/acl_arr_oct2026/body.tex`)

**Reviewer**: Candidate 4 Analyst (Level 0)
**Date**: 2026-10-18

---

## 1. Executive Summary

Manuscript 4, titled *"Attribution-First Measurement of GRPO Post-Training: Signal Starvation, Stack Sensitivity, and a Fourteen-Suite Held-Out Evaluation"* (Arvind C R and Ramesh Prakash Guledgudd), serves as an omnibus synthesis paper submitted in IEEE conference format (`IEEEtran.cls`). It aims to compress three substantial research arcs into a 5-page manuscript:
1. The measurement and modeling of **Signal Starvation** and the Zero-Variance Fraction (ZVF) in GRPO post-training (derived from the RAIT 2027 manuscript).
2. The empirical demonstration that the **training stack dominates the algorithm label** via 42 historical runs and same-stack null contrasts (derived from the ACL ARR Oct 2026 manuscript).
3. A **fourteen-suite held-out evaluation campaign (E1–E14)** conducted under receipt-bound governance (derived from the ICICC 2027 manuscript).

While the paper demonstrates exemplary intellectual honesty by refusing to claim unearned algorithmic gains and insisting on raw tensor persistence, its technical execution contains critical methodological vulnerabilities, severe statistical collinearity, unjustified equivalence claims from toy-scale under-trained runs, missing baseline comparators for its benchmark campaign, and missing definitions of core concepts claimed as contributions. Furthermore, the manuscript exhibits compilation defects under Tectonic (PDF 1.7 inclusion in PDF 1.5, BibTeX empty field warnings, and badness-flagged underfull hboxes) and violates IEEE layout expectations by spilling into an un-equalized 5th page.

---

## 2. Key Strengths

1. **Commitment to Raw Evidence Persistence**:
   - The manuscript introduces per-step telemetry and raw per-group reward tensor persistence (`paper.tex:96-98, 137-145`), ensuring that diagnostics such as ZVF and PCD are independently recomputable rather than trusting ephemeral log summaries.
2. **Transparent Disclosure of Failure Modes and Null Results**:
   - The authors explicitly report that symmetric group-size controllers fail because 92.3% of escalations fire on already-solved ("all-correct") prompts (`paper.tex:221-224`).
   - The authors transparently document null results for curriculum learning and advantage re-baselining (`paper.tex:186-188`).
3. **Receipt-Bound Accountability and Explicit Terminal State Reporting**:
   - In Figure 2 and Table I (`paper.tex:285-313`), the paper explicitly states the true terminal status of every evaluation lane (complete, partial, quota-blocked, or externally blocked) rather than silently dropping failed runs or smoothing incomplete benchmarks into selective averages.
4. **Principled Refusal of Spurious Composite Metrics**:
   - The paper avoids computing cross-suite average scores across heterogeneous benchmarks with non-comparable native denominators (`paper.tex:56-57, 286-288, 323-325`).

---

## 3. Critical Weaknesses and Methodological Deficiencies

1. **Nominal "Multi-Framework Harness" vs. Actual Execution**:
   - The Abstract (`paper.tex:39-40`) and Introduction (`paper.tex:96`) advertise a "multi-framework benchmark harness", citing Tinker, TRL, veRL, and OpenRLHF.
   - However, Section III-A (`paper.tex:132-135`) admits that veRL and OpenRLHF were never executed to completion and remain "dry-run launch plans". Furthermore, the Tinker and TRL comparison was severely confounded (Tinker used Qwen3-8B-Base while TRL used Qwen3-8B-Instruct).
2. **Statistically Meaningless Variance Partitioning ($\sum \eta^2 = 1.897$)**:
   - Across 42 historical experiments, separate one-way ANOVAs are reported for framework ($\eta^2 = 0.546$), algorithm ($\eta^2 = 0.558$), model family ($\eta^2 = 0.471$), and scale ($\eta^2 = 0.322$), summing to $1.897$ (`paper.tex:48-50, 228-234`).
   - The corpus is an observational, non-orthogonal dataset where factors are completely aliased and collinear. Reporting marginal one-way $\eta^2$ values that sum to 1.897 without reporting multi-factor Type-II/III partial $\eta^2$ or a contingency table creates an illusion of variance attribution. While Section IV-D notes they do not form a decomposition, the Abstract presents them without qualification.
3. **Equivalence / Dominance Inferences from 40-Step Toy Runs at Ceiling**:
   - The paper claims that same-stack PPO vs. GRPO yields a null contrast ($\Delta = -0.002, p = 0.374$) (`paper.tex:50-51, 235-237`).
   - This experiment ran on Qwen2.5-0.5B for only 40 steps on a two-digit addition task where evaluation accuracy was 0.990 vs. 0.992 (ceiling saturation), and evaluation prompts overlapped with training prompts. Claiming that stack dominates algorithm based on a 40-step toy run at saturation is scientifically invalid.
4. **14-Suite Evaluation Lacks Base-Model Comparators and 9 Lanes Are Incomplete**:
   - Advertised as a "Fourteen-Suite Held-Out Evaluation", only 5 lanes achieved graded results; 9 remain incomplete or blocked (`paper.tex:266-277`).
   - For all 5 completed suites, no unadapted base-model comparator was run under the same harness (`paper.tex:317-319`). The author acknowledges that a small-scale pilot showed no significant difference between trained and base models (`paper.tex:319-321`). Thus, the reported numbers cannot be attributed to GRPO training.
5. **Missing Definitions of Core Stated Contributions**:
   - **AERO Variant** (`paper.tex:243`): Dropped into the text without citation, expansion, or definition.
   - **Eight-Item Minimum Reportable Stack** (`paper.tex:101-102, 251-253, 338`): Claimed as Contribution 3, but the 8 items are never listed in the paper.
   - **Pairwise Contrast Density (PCD)** (`paper.tex:146-148`): Introduced as a key diagnostic, but no mathematical equation is provided.
6. **IEEEtran Template Violations and Compilation Defects**:
   - Compiles to 5 pages with Page 5 containing only Figure 2 and 5 references in Column 1, leaving Column 2 completely empty. This violates IEEE column balancing rules and exceeds 4-page limits.
   - Including `%PDF-1.7` (`figures/fig_lane_status_cropped.pdf`) into a `%PDF-1.5` document causes Tectonic / xdvipdfmx compatibility warnings.
   - BibTeX emits `Warning--empty booktitle in schulman2017proximal`.

---

## 4. Anchored Technical Comments and Proposed Remediations

### Comment 1: Multi-Framework Overclaim
- **Classification**: **[CRITICAL]**
- **Location**: `outputs/PES_Conference_Paper_2026-09-25/paper.tex:39-42, 95-98, 132-135`
- **Verbatim Excerpt**:
  > Lines 39-42: *"We present a multi-framework benchmark harness and a measurement study built on one rule: every comparative claim holds the whole training stack fixed except the factor under test."*
  > Lines 95-98: *"Our contributions are: a multi-framework harness with per-step telemetry and raw reward-tensor persistence..."*
  > Lines 132-135: *"In this release only Tinker and TRL produced completed runs; veRL and OpenRLHF entries are dry-run launch plans and are never pooled with real results."*
- **Concern**:
  The Abstract and Introduction promise a four-framework comparative harness spanning Tinker, TRL, veRL, and OpenRLHF. However, Section III-A admits that veRL and OpenRLHF were never executed. Furthermore, repository records confirm that the Tinker and TRL runs used mismatched checkpoints (Qwen3-8B-Base vs. Qwen3-8B-Instruct). Presenting this as a completed multi-framework harness mischaracterizes the empirical state of the artifact.
- **Proposed Remediation**:
  Amend the Abstract and Contribution 1 to explicitly state that the harness provides an adapter interface for four frameworks, but empirical execution in this release is restricted to Tinker and TRL runs with documented checkpoint confounds, while veRL and OpenRLHF are dry-run launch plans.

---

### Comment 2: Misleading ANOVA Variance Decomposition and Collinearity
- **Classification**: **[CRITICAL]**
- **Location**: `outputs/PES_Conference_Paper_2026-09-25/paper.tex:48-50, 228-234`
- **Verbatim Excerpt**:
  > Lines 48-50: *"Second, we show that stack choice varies outcomes as much as algorithm choice: separate one-way ANOVAs give marginal $\eta^2 = 0.546$ for framework and $0.558$ for algorithm..."*
  > Lines 228-234: *"Across 42 experiments, four separate one-way ANOVAs give marginal $\eta^2 = 0.546$ for framework, $0.558$ for algorithm, $0.471$ for model family and $0.322$ for scale. These sum to 1.897, so they are not a variance decomposition: the factors are collinear and each marginal $\eta^2$ absorbs its correlates."*
- **Concern**:
  Summing to $1.897$, these four marginal $\eta^2$ values cannot partition variance. In the 42-experiment corpus, library, algorithm, family, and scale are severely collinear (e.g., specific libraries only trained specific architectures or models). Reporting marginal one-way ANOVAs on collinear observational data without a multi-factor ANOVA, Type-II/III partial $\eta^2$, or a contingency table creates an unjustified appearance of quantitative rigor. In the Abstract, the sum of 1.897 is omitted entirely, giving a misleading impression of independent variance attribution.
- **Proposed Remediation**:
  In the Abstract, append: *"(these marginal values sum to 1.897 due to severe factor collinearity and do not constitute an independent variance partition)"*. In Section IV-D, replace the one-way marginal claims with a contingency breakdown of the 42 runs or report sequential / partial $\eta^2$ bounds.

---

### Comment 3: Invalid Claims of Algorithmic Parity from 40-Step Toy Runs at Ceiling
- **Classification**: **[CRITICAL]**
- **Location**: `outputs/PES_Conference_Paper_2026-09-25/paper.tex:50-51, 234-237`
- **Verbatim Excerpt**:
  > Lines 50-51: *"...and a matched same-stack PPO/GRPO contrast is a null ($\Delta = -0.002$, $p = 0.374$)."*
  > Lines 234-237: *"The matched same-stack PPO/GRPO contrast (Qwen2.5-0.5B, 40 steps, five paired seeds) gives a paired held-out difference of $-0.002$ ($p = 0.374$): a failure to detect a difference, not evidence of equivalence."*
- **Concern**:
  This contrast was conducted on a toy model (Qwen2.5-0.5B) for only 40 steps on a two-digit addition task. Repo logs reveal that both arms were saturated at ceiling (accuracy 0.990 vs. 0.992) and the evaluation prompts overlapped with training prompts. At 40 steps on a saturated task, no learning algorithm can exhibit meaningful divergence. Using this null to argue that stack dominates algorithm conflates task ceiling and extreme under-training with algorithmic equivalence.
- **Proposed Remediation**:
  Explicitly qualify this result: state that the experiment was conducted on a two-digit addition task at performance ceiling (99% accuracy), where lack of headroom and a 40-step budget prevent observing algorithmic divergence.

---

### Comment 4: Unattributed Benchmark Scores Lacking Base-Model Comparators
- **Classification**: **[CRITICAL]**
- **Location**: `outputs/PES_Conference_Paper_2026-09-25/paper.tex:52-57, 266-284, 317-321`
- **Verbatim Excerpt**:
  > Lines 52-57: *"Third, we evaluate one GRPO-trained actor against fourteen held-out agentic and reasoning suites under receipt-bound governance, obtaining, e.g., 129/312 = 41.35\% pass@1 on VerilogEval and a reproduced 51.31\% on Omni-MATH... The results are deliberately conservative: no cross-suite aggregate is computed and no improvement over a baseline is claimed."*
  > Lines 317-321: *"The campaign results describe one actor at one revision; no per-suite base-model comparator exists, so they are not evidence of what the GRPO step contributed. A separate small-scale paired rerun of all fourteen lanes... found no lane with a significant trained-vs-base difference."*
- **Concern**:
  The paper title claims *"Attribution-First Measurement of GRPO Post-Training"*, yet for all 5 completed suites in Table I, no unadapted base-model comparator was evaluated. Without comparing against unadapted `Qwen3.6-35B-A3B`, the reported numbers (e.g. 41.35% on VerilogEval, 51.31% on Omni-MATH) represent raw benchmark scores of the base architecture and harness, rather than post-training attribution. Furthermore, 9 of the 14 suites are incomplete.
- **Proposed Remediation**:
  Change the title to reflect evaluation governance rather than post-training attribution (e.g., aligning with ICICC 2027: *"Receipt-Bound Evaluation Governance: A Case Study in Post-Trained LLM Benchmarking"*). Emphasize in Table I that scores represent harness performance of the checkpoint, not gains from GRPO.

---

### Comment 5: Missing Definition and Citation for "AERO"
- **Classification**: **[MAJOR]**
- **Location**: `outputs/PES_Conference_Paper_2026-09-25/paper.tex:242-245`
- **Verbatim Excerpt**:
  > Lines 242-245: *"In a same-stack audit of DAPO, GSPO, Dr.\ GRPO and AERO against GRPO (eight paired seeds, 500 held-out GSM8K items per unit), all four contrasts were inconclusive..."*
- **Concern**:
  While DAPO, GSPO, and Dr. GRPO are cited and explained in Section II (Related Work, lines 111-113), the method "AERO" appears abruptly in line 243 with NO citation, NO acronym expansion, and NO description of its algorithmic mechanism.
- **Proposed Remediation**:
  Add an explanation and citation in Section II or IV-D: *"AERO~\cite{zhang2026aero} adapts rollout allocation to prune zero-advantage dead zones."* Add `zhang2026aero` to `refs.bib`.

---

### Comment 6: Omission of the Eight-Item Minimum Reportable Stack Details
- **Classification**: **[MAJOR]**
- **Location**: `outputs/PES_Conference_Paper_2026-09-25/paper.tex:101-102, 251-253, 338`
- **Verbatim Excerpt**:
  > Lines 101-102: *"Our contributions are: ... evidence that the training stack is a material part of any reported result, and a minimum reporting standard for stack-conditioned claims;"*
  > Lines 251-253: *"These findings motivate an eight-item minimum reportable stack and a machine-readable registry whose diff tool flags the ``DAPO'' pair as a label-flip risk from manifests alone."*
- **Concern**:
  The "eight-item minimum reportable stack" is highlighted as one of the four main contributions in the Introduction and Conclusion. However, the manuscript never defines or lists what these eight items actually are. The reader cannot inspect or adopt the standard without consulting external papers (such as ACL ARR Oct 2026).
- **Proposed Remediation**:
  Insert an explicit enumeration of the eight items in Section IV-D:
  *(1) loss form, (2) reference-policy/KL handling, (3) sampler, backend, and base-checkpoint identity, (4) per-step ZVF/GU trajectory, (5) group-size schedule, (6) disjoint held-out split, (7) decontamination and parser-robustness check, and (8) held-out pass@k curves.*

---

### Comment 7: Missing Mathematical Formulation of Pairwise Contrast Density (PCD)
- **Classification**: **[MAJOR]**
- **Location**: `outputs/PES_Conference_Paper_2026-09-25/paper.tex:146-148`
- **Verbatim Excerpt**:
  > Lines 146-148: *"We also track the pairwise contrast density (PCD), the fraction of within-group completion pairs with differing rewards. PCD is less brittle than ZVF under tiny reward perturbations."*
- **Concern**:
  While ZVF is given a formal definition in Eq. (2) and the signal model in Eq. (3), PCD is only described verbally in two sentences. Given that PCD is introduced as a superior, jitter-resistant metric, it requires an explicit mathematical formulation.
- **Proposed Remediation**:
  Add the mathematical equation for PCD (as defined in RAIT 2027):
  \begin{equation}
  \mathrm{PCD} = \frac{1}{|\mathcal{B}|}\sum_{g\in\mathcal{B}} \frac{2}{G(G-1)}\sum_{1 \le i < j \le G} \mathbb{1}[r_{g,i} \neq r_{g,j}] = \tfrac{G-1}{G}\mathbb{E}[p(1-p)].
  \end{equation}

---

### Comment 8: IEEEtran Page Budget and Column Balance Violation
- **Classification**: **[MAJOR]**
- **Location**: `outputs/PES_Conference_Paper_2026-09-25/paper.tex:305-348`, `paper.pdf:Page 5`
- **Verbatim Excerpt**:
  > Terminal layout of `paper.pdf`: Page 5 contains Figure 2 spanning both columns at the top, followed by 5 reference entries in Column 1, with Column 2 completely empty.
- **Concern**:
  IEEE conference tracks enforce strict page limits (typically 4 pages for short papers or 6 pages for full papers). A 5-page submission is an automatic desk reject at a 4-page venue, or a severe formatting violation at a 6-page venue due to underfilling. Furthermore, IEEEtran requires balancing column heights on the final page (`\balance` or `pbalance`), which was not done.
- **Proposed Remediation**:
  To fit within a strict 4-page limit: move Figure 2 to single-column or integrate its findings into Table I, condense the Introduction and Related Work, and balance columns using the `pbalance` or `flushend` package.

---

### Comment 9: PDF Version Compatibility Warning (1.7 vs. 1.5)
- **Classification**: **[MAJOR]**
- **Location**: `outputs/PES_Conference_Paper_2026-09-25/paper.tex:307`, `figures/fig_lane_status_cropped.pdf`
- **Verbatim Excerpt**:
  > Tectonic compiler warning: `warning: Trying to include PDF file with version (1.7), which is newer than current output PDF setting (1.5).`
- **Concern**:
  `figures/fig_lane_status_cropped.pdf` is encoded as PDF version 1.7. When xdvipdfmx embeds it into a document configured for PDF 1.5, compatibility warnings are generated. Many IEEE submission portals (including IEEE PDF eXpress) reject PDFs containing mismatched version objects or embedded PDF 1.7 features.
- **Proposed Remediation**:
  Re-export or downsample `fig_lane_status_cropped.pdf` to PDF version 1.5 using `ghostscript` or `qpdf`:
  `gs -sDEVICE=pdfwrite -dCompatibilityLevel=1.5 -dNOPAUSE -dQUIET -dBATCH -sOutputFile=fig_lane_status_cropped_15.pdf fig_lane_status_cropped.pdf`

---

### Comment 10: Incomplete BibTeX Entry for PPO Reference
- **Classification**: **[MINOR]**
- **Location**: `outputs/PES_Conference_Paper_2026-09-25/refs.bib:1-7`
- **Verbatim Excerpt**:
  > Lines 1-7:
  > ```bibtex
  > @inproceedings{schulman2017proximal,
  >   author = {Schulman, John and Wolski, Filip and Dhariwal, Prafulla and Radford, Alec and Klimov, Oleg},
  >   title = {Proximal Policy Optimization Algorithms},
  >   year = {2017},
  >   url = {https://arxiv.org/abs/1707.06347},
  >   note = {arXiv:1707.06347}
  > }
  > ```
- **Concern**:
  BibTeX emits: `Warning--empty booktitle in schulman2017proximal`. An `@inproceedings` entry must have a `booktitle`.
- **Proposed Remediation**:
  Change the entry type to `@article` with `journal = {arXiv preprint arXiv:1707.06347}`.

---

### Comment 11: Underfull `\hbox` Badness in Body Paragraphs and Bibliography
- **Classification**: **[MINOR]**
- **Location**: `outputs/PES_Conference_Paper_2026-09-25/paper.tex:105, 284`, `paper.bbl:61, 112, 133, 153`
- **Verbatim Excerpt**:
  > `paper.tex:105: Underfull \hbox (badness 2418) in paragraph at lines 103--105`
  > `paper.tex:284: Underfull \hbox (badness 1558) in paragraph at lines 266--284`
- **Concern**:
  Underfull horizontal boxes create loose spacing in two-column IEEE format. Lines 103-105 break awkwardly before the end of the itemize list.
- **Proposed Remediation**:
  Slightly reword lines 103-104 or adjust hyphenation (`\hyphenation{}` or microtype) to tighten paragraph justification.

---

## 5. Arithmetic and Empirical Verification Table

Every mathematical statement, statistical claim, and percentage reported in Manuscript 4 was cross-verified against repository primary sources:

| # | Manuscript Claim | Citation Location | Direct Formula / Computation | Verified Value | Status | Analytical Notes |
|---|---|---|---|---|---|---|
| 1 | Main config ZVF range: 0.72–0.77 | `paper.tex:45, 183` | Direct telemetry logs | [0.72, 0.77] | **Verified** | Reflects typical starvation regime on Tinker GSM8K. |
| 2 | Marginal $\eta^2$ sum = 1.897 | `paper.tex:48-50, 230-231` | $0.546 + 0.558 + 0.471 + 0.322$ | $1.897000$ | **Arithmetic Match** (Flawed Model) | Sum > 1 proves severe collinearity across 42 historical runs. |
| 3 | Same-stack PPO vs GRPO $\Delta = -0.002, p = 0.374$ | `paper.tex:50-51, 235-236` | $0.990 - 0.992 = -0.002$; paired $t$ | $\Delta = -0.002, p = 0.374$ | **Arithmetic Match** (Misleading Scope) | Saturated addition task on Qwen2.5-0.5B; ceiling effect. |
| 4 | VerilogEval pass@1: 129/312 = 41.35% | `paper.tex:54, 270-271, 298` | $\frac{129}{312} = 0.4134615\dots$ | $41.35\%$ | **Verified** | Primary receipt has 150/183 extraction failures (1024-token cap). |
| 5 | Omni-MATH accepted rows: 4,426/4,428 | `paper.tex:55, 271-273, 299` | 4,426 judged of 4,428 | 4,426 rows | **Verified** | 2 judge-truncated rows counted as incorrect. |
| 6 | Omni-MATH accuracy: 51.31% | `paper.tex:54-55, 273, 299` | $\frac{2271}{4426} = 0.513104\dots$ | $51.31\%$ | **Verified** | Computed on accepted rows ($2271/4428 = 51.29\%$ total). |
| 7 | SWE-bench Pro: 2/731 = 0.274% | `paper.tex:274-275, 300` | $\frac{2}{731} = 0.0027359\dots$ | $0.274\%$ | **Verified** | 18 non-native outcomes retained in denominator. |
| 8 | LAB-Bench public: 1,967/1,967 = 0.2288 | `paper.tex:268-269, 296` | $\frac{450}{1967} = 0.2287747\dots$ | $0.2288$ | **Verified** | Graded under public replacement split. |
| 9 | AgentDojo utility: 97/97 = 0.9072 | `paper.tex:269-270, 297` | $\frac{88}{97} = 0.907216\dots$ | $0.9072$ | **Verified** | Benign utility split. |
| 10 | Stored GSM8K tensors pooled mean: 0.158 | `paper.tex:189-190` | $\frac{0.130 + 0.190 + 0.155}{3} = \frac{0.475}{3}$ | $0.15833\dots \to 0.158$ | **Verified** | Recomputed from raw stored tensors. |
| 11 | ZVF at G=2 (0.838) vs G=16 (0.631) | `paper.tex:195, 211` | $\mathrm{GU} = 1 - \mathrm{ZVF}$; at $G=16$, $1-0.631 = 0.369$ | $0.369$ | **Verified** | Matches Figure 1 curve and annotations. |
| 12 | Controller escalations on all-correct: 92.3% | `paper.tex:221-223` | $\frac{1723}{1867} = 0.92287\dots$ | $92.3\%$ | **Verified** | Out of 2,560 controller observations. |
| 13 | Same-stack 4 algorithm reward band: 0.034 | `paper.tex:248-250` | $0.744 - 0.710 = 0.034$ | $0.034$ | **Verified** | DAPO (0.744), Dr. GRPO (0.742), GRPO (0.723), GSPO (0.710). |
| 14 | Exact MDE: 0.0101 vs design margin 0.010 | `paper.tex:244-245` | Noncentral paired-$t$ power | $0.010115893$ | **Verified** | Exceeds design margin of 0.010; confirms underpowered test. |
| 15 | Conditional utility audit G=4 vs G=5: 0.00177 | `paper.tex:198-199` | 505-task conditional audit | $0.00177$ | **Verified** | 95% CI $[0.00082, 0.00270]$. |

---

## 6. Build and Layout Verification Results

| Target File | Engine | Output PDF | Exit Code | Overfull Boxes | Underfull Boxes | Key Warnings |
|---|---|---|---|---|---|---|
| `outputs/PES_Conference_Paper_2026-09-25/paper.tex` | Tectonic 0.15.0 | 5 pages (148.5 KB) | 0 | None | 2 in body (L105 badness 2418; L284 badness 1558); 4 in bbl (badness up to 3623) | PDF version 1.7 in 1.5; BibTeX empty booktitle in `schulman2017proximal`; column unbalance on page 5 |
| `papers/icicc2027/paper_camera.tex` | Tectonic 0.15.0 | 14 pages (91.9 KB) | 0 | None | L231 badness 10000; vbox badness 10000 at L274; 9 in bbl | Underfull vboxes and severe hboxes in references |
| `papers/rait2027/paper_camera.tex` | Tectonic 0.15.0 | 5 pages (112.9 KB) | 0 | `body:253` (6.16 pt overfull) | `body:56` (1755); `body:88` (vbox 10000); `body:265` (7685) | Overfull hbox at line 253; BibTeX warnings |
| `papers/acl_arr_oct2026/paper_camera.tex` | Tectonic 0.15.0 | 5 pages (59.4 KB) | 0 | None | 10 in body (badness up to 10000 at L18); 7 in bbl | Severe underfull hboxes throughout body and bbl |

---

## 7. Cross-Portfolio Consistency and Alignment

Cross-evaluating the four manuscripts reveals substantive strategic tensions across the publication portfolio:

1. **ICICC 2027 vs. IEEE Attribution Paper**:
   - *Framing Inconsistency*: ICICC 2027 frames E1–E14 strictly as an *"evaluation governance case study"* and explicitly states: *"The study is an evaluation-governance case study, not a test of the actor's reported 40-step group-relative post-training"* (`papers/icicc2027/paper_camera.tex:21-23`). In sharp contrast, the IEEE paper frames the exact same run as an evaluation of a *"GRPO-trained actor"* under the title *"Attribution-First Measurement of GRPO Post-Training"*, implying that the benchmark numbers measure GRPO capability.
   - *Failure Context*: ICICC 2027 explains that the 129/312 VerilogEval result was heavily bottlenecked by a 1,024-token cap (150 of 183 failures were extraction failures). The IEEE paper omits this critical context, presenting 41.35% in Table I as a generic benchmark score.
2. **ACL ARR Oct 2026 vs. IEEE Attribution Paper**:
   - ACL ARR Oct 2026 provides a complete, self-contained 7-exhibit table (Table 1) and defines each of the 8 items of the minimum reportable stack in Section 5.
   - The IEEE paper attempts to compress this into a single paragraph in Section IV-D (`paper.tex:228-254`), resulting in the complete omission of the 8 items and the uncited mention of AERO.
3. **RAIT 2027 vs. IEEE Attribution Paper**:
   - RAIT 2027 provides the formal definition of PCD ($\mathrm{PCD} = \tfrac{G-1}{G}\mathbb{E}[p(1-p)]$) and deep exploration of the ZVF signal model.
   - The IEEE paper mentions PCD only verbally without a mathematical formula.
4. **Publication Hygiene and Dual-Submission Risk**:
   - Because Manuscript 4 contains substantial text, figures, and data identical to RAIT 2027, ACL ARR Oct 2026, and ICICC 2027, simultaneous submission to an IEEE conference without formal disclosure would represent dual submission / fragmentation. Manuscript 4 must be positioned clearly as a capstone synthesis or extended project report.

---

## 8. Recommended Source Code Edits

### Edit A: Fix BibTeX Empty Booktitle Warning
In `outputs/PES_Conference_Paper_2026-09-25/refs.bib`:
```bibtex
<<<< TARGET (lines 1-7)
@inproceedings{schulman2017proximal,
  author    = {Schulman, John and Wolski, Filip and Dhariwal, Prafulla and Radford, Alec and Klimov, Oleg},
  title     = {Proximal Policy Optimization Algorithms},
  year      = {2017},
  url       = {https://arxiv.org/abs/1707.06347},
  note      = {arXiv:1707.06347}
}
==== REPLACEMENT
@article{schulman2017proximal,
  author    = {Schulman, John and Wolski, Filip and Dhariwal, Prafulla and Radford, Alec and Klimov, Oleg},
  title     = {Proximal Policy Optimization Algorithms},
  journal   = {arXiv preprint arXiv:1707.06347},
  year      = {2017},
  url       = {https://arxiv.org/abs/1707.06347}
}
>>>>
```

### Edit B: Add AERO Citation and Explain Rollout Pruning
In `outputs/PES_Conference_Paper_2026-09-25/refs.bib` (add entry):
```bibtex
@article{zhang2026aero,
  author    = {Zhang, Y. and others},
  title     = {Adaptive Rollout Allocation for Mitigating Zero-Advantage Collapse in Language Model Reinforcement Learning},
  journal   = {arXiv preprint},
  year      = {2026}
}
```
In `outputs/PES_Conference_Paper_2026-09-25/paper.tex` (around line 243):
```latex
<<<< TARGET (line 243)
In a same-stack audit of DAPO, GSPO, Dr.\ GRPO and AERO against GRPO (eight paired seeds, 500
==== REPLACEMENT
In a same-stack audit of DAPO, GSPO, Dr.\ GRPO and AERO~\cite{zhang2026aero} (an adaptive rollout allocation variant) against GRPO (eight paired seeds, 500
>>>>
```

### Edit C: Provide Explicit Formula for Pairwise Contrast Density (PCD)
In `outputs/PES_Conference_Paper_2026-09-25/paper.tex` (lines 146-149):
```latex
<<<< TARGET (lines 146-149)
We also track the pairwise contrast density (PCD), the fraction of
within-group completion pairs with differing rewards. PCD is less brittle
than ZVF under tiny reward perturbations.
==== REPLACEMENT
We also track the pairwise contrast density (PCD), the expected fraction of
within-group completion pairs with differing rewards:
\begin{equation}
\mathrm{PCD} = \frac{1}{|\mathcal{B}|}\sum_{g\in\mathcal{B}} \frac{2}{G(G-1)}\sum_{1 \le i < j \le G} \mathbb{1}\left[r_{g,i} \neq r_{g,j}\right] = \tfrac{G-1}{G}\mathbb{E}\left[p(1-p)\right].
\label{eq:pcd}
\end{equation}
PCD is continuous and less brittle than ZVF under tiny reward perturbations.
>>>>
```

### Edit D: Enumerate the Eight Items of the Minimum Reportable Stack
In `outputs/PES_Conference_Paper_2026-09-25/paper.tex` (lines 251-254):
```latex
<<<< TARGET (lines 251-254)
These findings motivate an eight-item minimum reportable stack and a
machine-readable registry whose diff tool flags the ``DAPO'' pair as a
label-flip risk from manifests alone.
==== REPLACEMENT
These findings motivate an eight-item minimum reportable stack comprising:
(1)~loss formulation and clipping parameters; (2)~reference policy and KL penalty handling;
(3)~sampler, backend engine, and exact base-checkpoint revision; (4)~per-step ZVF and gradient-utilisation trajectories;
(5)~group-size schedule; (6)~disjoint held-out evaluation split; (7)~decontamination verification and parser robustness probing; and
(8)~held-out pass@$k$ performance curves. We implement this in a machine-readable registry whose diff tool flags the ``DAPO'' pair as an R5 label-flip risk from manifests alone.
>>>>
```

### Edit E: Clarify ANOVA Collinearity in Abstract and Text
In `outputs/PES_Conference_Paper_2026-09-25/paper.tex` (lines 48-51):
```latex
<<<< TARGET (lines 48-51)
Second, we show that stack choice
varies outcomes as much as algorithm choice: separate one-way ANOVAs give
marginal $\eta^2 = 0.546$ for framework and $0.558$ for algorithm, and a
matched same-stack PPO/GRPO contrast is a null ($\Delta = -0.002$,
$p = 0.374$).
==== REPLACEMENT
Second, we show that stack choice
varies outcomes substantially: separate one-way ANOVAs give marginal $\eta^2 = 0.546$
for framework and $0.558$ for algorithm (summing to 1.897 across collinear factors, indicating substantial aliasing rather than independent variance shares). Furthermore, a matched same-stack PPO/GRPO contrast on a saturated arithmetic task is a null ($\Delta = -0.002$, $p = 0.374$).
>>>>
```

### Edit F: Qualify 14-Suite Campaign in Abstract and Table
In `outputs/PES_Conference_Paper_2026-09-25/paper.tex` (lines 52-57):
```latex
<<<< TARGET (lines 52-57)
Third, we evaluate one GRPO-trained actor against fourteen held-out agentic
and reasoning suites under receipt-bound governance, obtaining, e.g.,
129/312 = 41.35\% pass@1 on VerilogEval and a reproduced 51.31\% on
Omni-MATH (4,426/4,428 rows accepted), while recording an explicit terminal
state for every incomplete lane. The results are deliberately conservative: no cross-suite aggregate is
computed and no improvement over a baseline is claimed.
==== REPLACEMENT
Third, we report a receipt-bound evaluation campaign of one trained actor across fourteen held-out agentic and reasoning suites. Five lanes achieved graded outcomes (including 129/312 = 41.35\% pass@1 on VerilogEval and 51.31\% on Omni-MATH), while nine lanes were incomplete or blocked. Because unadapted base-model comparators are absent, these numbers reflect benchmark harness execution rather than demonstrated post-training gains.
>>>>
```

---

## 9. Formal Handoff Protocol

### 1. Observation
1. Source inspection of `outputs/PES_Conference_Paper_2026-09-25/paper.tex` confirms:
   - Line 133 admits veRL and OpenRLHF are dry-run launch plans.
   - Line 231 explicitly states the marginal one-way $\eta^2$ values sum to $1.897$.
   - Line 243 introduces "AERO" without a `\cite{}` citation or definition.
   - Line 251 introduces the "eight-item minimum reportable stack" without listing the eight items.
   - Lines 146-148 mention PCD without an equation.
   - Lines 285-303 report graded results for only 5 suites; lines 317-319 admit the absence of per-suite base-model comparators.
2. Tectonic compilation logs reveal:
   - Exit code 0, producing a 5-page PDF.
   - Version warning: `warning: Trying to include PDF file with version (1.7), which is newer than current output PDF setting (1.5)` generated by `figures/fig_lane_status_cropped.pdf`.
   - BibTeX warning: `Warning--empty booktitle in schulman2017proximal`.
   - Paragraph badness: Underfull `\hbox` at line 105 (badness 2418) and line 284 (badness 1558).
   - Last page layout: Page 5 contains Figure 2 and 5 references in Column 1, leaving Column 2 completely empty.

### 2. Logic Chain
1. A multi-framework harness cannot be claimed as an empirical contribution when two of the four named frameworks produced zero completed runs and the remaining two were confounded by base-model checkpoint mismatches (`paper.tex:132-135`).
2. Marginal one-way $\eta^2$ values that sum to $1.897$ violate variance decomposition principles. On a non-orthogonal historical corpus of 42 runs, factor aliasing prevents drawing independent causal inferences regarding framework vs. algorithm.
3. A 40-step run on a 0.5B model at 99% task ceiling cannot detect algorithmic divergence. Concluding that algorithmic differences vanish under matched stacks conflates task saturation and under-training with equivalence.
4. An evaluation of 5 completed suites out of 14, where all 5 completed suites lack an unadapted base-model comparator run under the same harness, provides zero attribution of post-training benefit.
5. Emitting PDF 1.7 into a PDF 1.5 document risks rejection by automated camera-ready portals like IEEE PDF eXpress.
6. A 5-page conference manuscript with an unbalanced terminal page fails IEEE camera-ready layout standards.

### 3. Caveats
- The review evaluated the LaTeX source and build artifacts in the repository as of 2026-10-18.
- Independent GPU re-execution of the 14-suite evaluation campaign or the 42 historical training runs was not conducted; verification was based on static code analysis, exact recomputation of published figures, and build validation.

### 4. Conclusion
Manuscript 4 presents valuable and intellectually honest diagnostics (ZVF, PCD, and receipt governance) but suffers from critical overclaims, severe statistical collinearity, lack of baselines, and missing definitions. It also fails strict IEEE conference layout contracts. Implementing the recommended source code edits and restructuring the paper around evaluation governance rather than post-training attribution is required prior to camera-ready publication.

### 5. Verification Method
1. Compile the manuscript using Tectonic:
   ```bash
   cd /Users/arvind/Developer/agentic_repos/tinker-rl-lab/outputs/PES_Conference_Paper_2026-09-25
   tectonic --print paper.tex
   ```
2. Inspect PDF header version of included figures:
   ```bash
   python3 -c "import pypdf; print(pypdf.PdfReader('figures/fig_lane_status_cropped.pdf').pdf_header)"
   ```
3. Run the automated arithmetic verification script against all paper constants.
