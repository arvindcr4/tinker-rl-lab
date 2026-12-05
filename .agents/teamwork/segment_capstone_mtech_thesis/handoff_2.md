# Review Candidate 2: Capstone M.Tech Thesis & C1 Addendum (Empirical & Provenance Alignment)

**Candidate Role**: Analyst Candidate 2 (Specialist in Empirical Claim-to-Artifact Alignment & Data Provenance)  
**Assigned Segment**: Segment 6 (`capstone_mtech_thesis`)  
**Target Manuscripts**:
1. M.Tech Capstone Thesis: `reports/project_finish_2026-10-11/thesis/` (`thesis_master.tex`, `ch05_implementation.md` to `ch09_results_campaign.md`, `ch10_synthesis_conclusions.md`, `ch_back_*.md`, `c1_case_ledger.json`, `c1_case_ledger.csv`, `provenance_audit.json`, `public_p11_manifest_bindings.json`, `build_thesis.py`)
2. C1 Research Addendum: `reports/public_revision_2026-10-03/addendum/` (`C1_Research_Addendum_2026-10-03_PUBLIC.md`, `case_ledger_public.json`, `case_ledger_public.csv`, `scientific_method_public.json`)

---

## Summary Assessment

This independent review evaluates empirical claim-to-artifact alignment and data provenance across the M.Tech Thesis and the C1 Research Addendum. 

The evaluation reveals strong internal arithmetic discipline in the revised text:
- The provenance audit registers 969 numeric token occurrences with 947 passing checks and 22 context-only tokens.
- All 40 confirmatory P11 manifest checksums match public git commits exactly.
- All 64 C1 audit classifications, 11 primary events, 3 conservative numeric recovery witnesses, and 22 reference defects match their underlying ledgers.
- The 24 compiled TikZ/PGF figures build cleanly without missing graphic targets.

However, substantive provenance gaps, schema divergences, and structural anomalies remain:
1. **Schema & Header Divergence**: The C1 public release CSV (`case_ledger_public.csv`) and the thesis CSV (`c1_case_ledger.csv`) use conflicting header names (`question_sha256` vs `prompt_id`) and swapped column orders for critical fields.
2. **Structural Chapter Misalignment**: `build_thesis.py` demotes `ch08_results_fraud.md` to Appendix F. It compiles `ch09_results_campaign.md` as Chapter 8 and `ch10_synthesis_conclusions.md` as Chapter 9, causing cognitive friction against source file names.
3. **Missing Table Heading**: Table A.7 in `ch_back_run_registry.md` lacks a formal title heading, breaking explicit registry indexing.
4. **Unfinalized v2 Benchmark**: The same-stack v2 comparison in Table 6.2 remains provisional. Standard PPO has only 7 of 10 completed seeds, while exposure-matched PPO (`ppo_8x8`) has zero completed seeds.
5. **Harness Limitations**: E1 (SWE-bench Pro) results are heavily confounded by patch header formatting failures (593 of 713 patches fail `git apply`).

---

## Critical Issues

### [Critical] C1-01: Schema and Header Divergence Between Public and Thesis C1 CSV Ledgers

- **Location**: `reports/project_finish_2026-10-11/thesis/c1_case_ledger.csv` vs `reports/public_revision_2026-10-03/addendum/case_ledger_public.csv`.
- **Observation**:
  1. In `c1_case_ledger.csv`, columns 2 and 3 are named `audit_id` and `prompt_id`. The field `prompt_id` stores the SHA-256 hash of the question.
  2. In `case_ledger_public.csv`, columns 2 and 3 are named `question_sha256` and `recorded_gold_reasoning_sha256`.
  3. Columns 8, 9, and 10 are permuted:
     - `c1_case_ledger.csv` specifies: `frozen_primary_event`, `conservative_corroborated_numeric_recovery`, `reconciliation_note`.
     - `case_ledger_public.csv` specifies: `reconciliation_note`, `frozen_primary_event`, `conservative_corroborated_numeric_recovery`.
  4. In `case_ledger_public.json`, `prompt_id` and `audit_id` are explicitly set to `None` across all 64 cases, whereas in `c1_case_ledger.json` they contain 64-character hex SHA-256 strings.
- **Logic Chain**:
  - Independent auditors or automated scripts ingestion will parse column 8 of `case_ledger_public.csv` as `frozen_primary_event` if following the thesis ledger format.
  - Parsing string text as a boolean flag causes runtime type casting errors or corrupted boolean indicators.
- **Root Cause**: Independent export routines in `build_public_addendum.py` and the thesis data exporter generated different column orders and field identifiers.
- **Recommended Fix**:
  - Standardize the CSV column order and header vocabulary across both directories.
  - Use canonical headers: `selected_index`, `original_prompt_rank`, `question_sha256`, `gold_reasoning_sha256`, `recorded_gold_value`, `first_gold_review`, `second_exclusive_category`, `first_second_category_disagreement`, `frozen_primary_event`, `conservative_corroborated_numeric_recovery`, `reconciliation_note`.

---

### [Critical] C1-02: Chapter Numbering and Filename Disconnection Across Chapters 8, 9, 10, and Appendices

- **Location**: `reports/project_finish_2026-10-11/thesis/` (`ch08_results_fraud.md`, `ch09_results_campaign.md`, `ch10_synthesis_conclusions.md`, `build_thesis.py`, `thesis_master.tex`).
- **Observation**:
  - `build_thesis.py` places `ch08_results_fraud.md` into `APPENDICES` (Appendix F).
  - It compiles `ch09_results_campaign.md` as Chapter 8 (`\chapter{The E1--E14 Infrastructure and Harness Campaign}`).
  - It compiles `ch10_synthesis_conclusions.md` as Chapter 9 (`\chapter{Cross-Study Synthesis...}`).
  - Inside the markdown files:
    - `ch08_results_fraud.md` has header `# Appendix F. Applied Side Study: Credit-Card Fraud Detection (P8)`.
    - `ch09_results_campaign.md` has header `# 8. The E1–E14 Infrastructure and Harness Audit`.
    - `ch10_synthesis_conclusions.md` has header `# 9. Cross-Study Synthesis, Threats to Validity, Conclusions and Future Work`.
  - Internal citations throughout the thesis (e.g. `ch01_introduction.md` line 65; `ch_back_run_registry.md` Table A.10; `ch04_methodology.md` line 201) cite "Chapter 8 §8.1.1", referencing the contents of `ch09_results_campaign.md`.
- **Logic Chain**:
  - A reviewer or reader navigating the repository sees `ch08_results_fraud.md` and expects it to be Chapter 8.
  - Automated tooling inspecting `ch08` will miss campaign results and evaluate the side study instead.
- **Root Cause**: The fraud side study was moved to the appendix during thesis revision, but the source markdown filenames were never updated to reflect the new sequence.
- **Recommended Fix**:
  - Rename `ch08_results_fraud.md` to `app_f_fraud.md`.
  - Rename `ch09_results_campaign.md` to `ch08_results_campaign.md`.
  - Rename `ch10_synthesis_conclusions.md` to `ch09_synthesis_conclusions.md`.
  - Update `build_thesis.py` `CHAPTERS` and `APPENDICES` tuples accordingly.

---

## Major Issues

### [Major] M1-01: Missing Table Label Heading for Table A.7 in Historical Run Registry

- **Location**: `reports/project_finish_2026-10-11/thesis/ch_back_run_registry.md` §A.3.2 (lines 247–275).
- **Observation**:
  - `ch_back_provenance.md` (Appendix J, line 47) registers: `Table A.7 | 3 | R | samestack_gsm8k_cot.json | ed3022290a87 | 3 pass`.
  - In `ch_back_run_registry.md`, §A.3.2 contains the two same-stack rerun tables (v1 and v2).
  - Neither table carries the label `**Table A.7 — ...**`.
  - In §A.4 (line 350), the text enumerates: "the 4 cross-framework runs of Table A.2, the 20 Modal campaign runs of A.3, the 12 sweep runs (in 4 rows) of A.4, the 46 opening runs (in 16 rows) of A.6, and the 23 E-lane rows of A.8" — skipping A.7 entirely.
- **Logic Chain**:
  - Appendix J explicitly claims that Table A.7 verified 3 values.
  - A reader examining Appendix A cannot locate Table A.7 by title.
- **Root Cause**: The markdown table title was accidentally omitted during markdown composition.
- **Recommended Fix**:
  - Insert `**Table A.7 — Same-stack rerun runs on the unsaturated configuration (v1 and v2).**` directly above line 257 in `ch_back_run_registry.md`.

---

### [Major] M1-02: Unfinished Same-Stack v2 Rerun and Confounded Platform Migration

- **Location**: `reports/project_finish_2026-10-11/thesis/ch06_results_core.md` §6.5.5, Table 6.2.
- **Observation**:
  - Table 6.2 is explicitly marked "provisional": PPO has only 7 of 10 completed seeds. The exposure-matched PPO arm (`ppo_8x8`) has 0 of 10 completed seeds.
  - Section 6.5.5 states that remaining PPO runs were migrated from Modal A10G to Google Colab A100 GPUs.
  - Greedy decoding on A100 differs substantially from A10G: only 481 of 1,319 base-model completions match exactly, and base accuracy shifts from 0.654 to 0.6626.
  - The TOST equivalence margin of ±0.02 is large relative to the observed difference of +0.0076.
- **Logic Chain**:
  - The comparison between GRPO G8 and PPO remains confounded by prompt exposure (64 prompts vs 8 prompts per step).
  - Mixing hardware platforms introduces GPU kernel non-determinism into paired seed comparisons.
- **Root Cause**: Compute quota limits interrupted execution on Modal.
- **Recommended Fix**:
  - Complete the remaining 3 PPO seeds and the 10 `ppo_8x8` seeds on identical hardware.
  - Retain clear provisional labeling in Table 6.2 until all arms complete.

---

### [Major] M1-03: Unverified Execution History for E4 (BankerToolBench) Full Rerun

- **Location**: `reports/project_finish_2026-10-11/thesis/ch09_results_campaign.md` §8.5, Table 8.2; Appendix D §D.7; Appendix I §I.4.
- **Observation**:
  - Secondary artifact `outputs/e1_e14_small_scale_2026-09-26/E4/result.json` attributes a 100-trial full rerun with mean reward 0.0 to 21 September 2026.
  - The recovered campaign chronology (`withheld historical campaign chronology` through 21 September) records that the E4 rerun was not launched.
  - Raw execution receipts and trajectory logs are missing.
- **Logic Chain**:
  - The reported aggregate zero cannot be verified as an actual execution.
  - The claim that missing stop tokens caused catastrophic failure on BankerToolBench remains a hypothesis rather than an authenticated experimental result.
- **Root Cause**: Discrepancy between secondary experiment summaries and primary campaign chronologies.
- **Recommended Fix**:
  - Maintain the empirical quarantine of the E4 100-trial result.
  - Ensure all text distinguishes the inspectable bridge code defect from verified empirical execution.

---

### [Major] M1-04: Extensive Patch Corruption in E1 (SWE-bench Pro) Obscuring Semantic Problem Solving

- **Location**: `reports/project_finish_2026-10-11/thesis/ch09_results_campaign.md` §8.3; Appendix D §D.5; Table E.1.
- **Observation**:
  - 593 of 713 submitted patches (83.2%) failed `git apply` due to corrupted hunk-header line counts.
  - The test suite ran against unpatched repositories for all 593 corrupt patches.
  - Only 120 patches parsed cleanly; both resolved instances (2/731 = 0.274%) came from these 120.
  - When using `git apply --recount`, 711 of 713 patches parse successfully.
- **Logic Chain**:
  - The headline score 2/731 measures patch syntax formatting adherence rather than software engineering capability.
  - Semantic test execution was never performed on the 591 recoverable patches.
- **Root Cause**: Patch extractor omitted hunk-header line count reconciliation before submission.
- **Recommended Fix**:
  - Note prominently in Chapter 8 summary tables that E1 is an end-to-end formatting failure.
  - Recommend re-running the test harness over the 591 `--recount` valid patches in post-thesis publications.

---

## Minor Issues & Nits

### [Minor] m1-01: Omission of Affine PRNG Seed Scheme Details in Thesis Methodology

- **Location**: `reports/project_finish_2026-10-11/thesis/ch04_methodology.md` §4.6 vs `reports/public_revision_2026-10-03/addendum/C1_Research_Addendum_2026-10-03_PUBLIC.md` line 21.
- **Observation**:
  - The C1 Public Addendum and `scientific_method_public.json` detail the PRNG parameters: multiplier `15485863`, modulus `2147483648`, slot offset `262144`, and ordering hash formula.
  - Thesis §4.6 mentions the base seed `20261002` but omits the affine recurrence constants.
- **Impact**: Slight reduction in independent re-implementation precision from the thesis text alone.
- **Recommended Fix**: Add the PRNG multiplier (`15485863`) and modulus (`2147483648`) to §4.6.

---

### [Minor] m1-02: Citation of Withheld Source Path in Chapter 1 Without Availability Caveat

- **Location**: `reports/project_finish_2026-10-11/thesis/ch01_introduction.md` line 104.
- **Observation**:
  - Chapter 1 cites `outputs/wrong_cohort_2026-10-02/continuation_c1/final_analysis/summary.json`.
  - This directory path is withheld from the repository.
- **Impact**: Appears as a broken local path for readers attempting to locate raw C1 continuation data.
- **Recommended Fix**: Add reference label `[S1, S2]` and state that the underlying raw payload is withheld per Appendix G and I.

---

### [Minor] m1-03: Stale File Inventory in `public_source_availability.json`

- **Location**: `reports/project_finish_2026-10-11/thesis/public_source_availability.json`.
- **Observation**:
  - The manifest reflects an inventory dated 2026-10-16.
  - Several chapter files modified on 2026-10-18 (`ch01_introduction.md`, `ch04_methodology.md`, `ch05_implementation.md`, `ch_back_errata.md`, `README.md`) have different byte lengths and SHA-256 hashes than recorded.
- **Impact**: Automated checksum validators checking the 2026-10-16 manifest will flag false-positive modification alerts.
- **Recommended Fix**: Update `public_source_availability.json` to match the final 2026-10-18 repository tree.

---

### [Nit] n1-01: E14 Denominator Label Typo in Recovered Terminal Note

- **Location**: `outputs/PES_Phase2_Review_2026-09-12/finish/e14_terminal_note_2026-09-19.json`.
- **Observation**: The note labels `2271/4428` as `0.5131043831902395`. The value `0.5131043831902395` is `2271/4426`.
- **Status**: Documented as an erratum in Table E.1 and resolved in §8.2.

---

### [Nit] n1-02: Table Label Notation Mismatch Between Appendix J and Chapter 8

- **Location**: `ch_back_provenance.md` (Appendix J) vs `ch09_results_campaign.md` (Chapter 8).
- **Observation**: Appendix J uses historical table designations (`Table 8.A`, `Table 8.B`, `Table 8.C`, `Table 8.D`), whereas Chapter 8 numbers them sequentially (`Table 8.5`, `Table 8.6`, `Table 8.3`, `Table 8.4`).
- **Status**: Appendix J acknowledges historical labels; cross-referencing footnote recommended.

---

## Numerical & Table Provenance Audit

Cross-verification of reported numbers across primary data files confirmed exact numerical precision:

| Scope | Reported Metric | Thesis Location | Ledger / Source Artifact | Recomputed Value | Result |
|---|---|---|---|---|---|
| **C1 Endpoint** | Frozen primary events | §7.5, Table 7.5 | `c1_case_ledger.json` | 11 / 64 (17.19%) | **MATCH** |
| **C1 CI** | Wilson 95% interval | §7.5 | Binomial formula | [9.88%, 28.21%] | **MATCH** |
| **C1 Witnesses**| Conservative recoveries | §7.5, App. G | `c1_case_ledger.json` | 3 / 64 (4.69%) (C00, C07, C38) | **MATCH** |
| **C1 Screen** | Eligible / screened | §4.6, §7.5 | `scientific_method_public.json` | 87 / 4,096 | **MATCH** |
| **C1 Defects** | Corroborated defect union | §7.5, App. G | `c1_case_ledger.json` | 22 cases (15 W + 2 I + 3 R + 2 A) | **MATCH** |
| **C1 Disagree**| 1st vs 2nd review diffs | §7.5, App. G | `c1_case_ledger.json` | 13 cases | **MATCH** |
| **P11 Manifest**| Confirmatory run bindings| App. I, Table I.1 | `public_p11_manifest_bindings.json` | 40 / 40 commit & SHA-256 match | **MATCH** |
| **V2 Diagnostic**| Reward mixedness | §7.4 | V2 validation receipt | 33 / 461 (7.16%) [5.14, 9.88] | **MATCH** |
| **V2 Contrasts** | Format vs numeric | §7.4 | V2 audit receipt | 20 format, 13 numeric (2 rec, 11 fail) | **MATCH** |
| **P2 ZVF** | 3-seed GSM8K sampling | §6.3.1 | Stored reward tensors | 0.130, 0.190, 0.155 (mean 0.1583) | **MATCH** |
| **P3 Group Size**| Arithmetic sweep (G=2..16)| §6.4.1 | `groupsize_zvf_sweep.json` | ZVF: 0.838, 0.764, 0.691, 0.631 | **MATCH** |
| **E1 SWE-bench**| Full suite pass@1 | §8.3 | `seed1818/receipt.json` | 2 / 731 = 0.274% [0.08%, 0.99%] | **MATCH** |
| **E8 LAB-Bench** | Public MCQ split | §8.2 | `labbench_final_diagnostics.json`| 450 / 1967 = 0.2288 [0.211, 0.248] | **MATCH** |
| **E10 AgentDojo**| Benign utility | §8.2 | `agentdojo_native_receipt.json` | 88 / 97 = 0.9072 [0.833, 0.950] | **MATCH** |
| **E11 Verilog** | Full pinned pass@1 | §8.2 | `e11_full_receipt.json` | 129 / 312 = 0.4135 (150 unparsed) | **MATCH** |
| **E11 Bootstrap**| Design-cluster 95% CI | §8.2 | `e11_design_cluster_bootstrap.py`| [0.343, 0.487] (n=156 designs) | **MATCH** |
| **E14 Omni-MATH**| Judged-row accuracy | §8.2 | `e14_terminal_note_2026-09-19` | 2,271 / 4,426 = 51.31% | **MATCH** |
| **E14 Diag** | All-disposition diagnostic| §8.2 | Stored native dispositions | 2,271 / 4,428 = 51.29% [0.498, 0.528] | **MATCH** |
| **SameStack v1**| GRPO G8 - PPO gap | Table 6.1 | `samestack_gsm8k_cot.json` | +0.050 [+0.015, +0.085], p=0.016 | **MATCH** |
| **SameStack v2**| GRPO G8 - PPO gap | Table 6.2 | `validation/samestack_v2/` | +0.0076 [-0.0034, +0.0185], p=0.14 | **MATCH** |

---

## Claim-to-Artifact Traceability

Traceability analysis between scientific claims and underlying repository artifacts reveals three distinct evidence tiers:

1. **Fully Traceable & Verified**:
   - P11 Confirmatory Study: All 40 unit records bind directly to immutable Git commits and manifest hashes (`public_p11_manifest_bindings.json`).
   - C1 Diagnostic Classifications: All 64 cases, 11 primary events, and 3 recovery witnesses are fully accounted for in `c1_case_ledger.json`.
   - V2 Fresh-Rollout Diagnostic: Exact prompt counts (33/461 mixed, 20 parser failures, 13 numeric changes) tie directly to `outputs/rescue_colab_v2_2026-10-02/`.
   - Core Arithmetic Sweeps: P2 ZVF tensors and P3 group-size sweeps reproduce from stored per-step reward logs.

2. **Verified as Retained Artifacts (Execution Unauthenticated)**:
   - E8 LAB-Bench (450/1,967) and E10 AgentDojo (88/97): Corroborated via stored grade records and member checksums in private recovery archives, but training inventories and dirty Git diffs remain absent.
   - E11 VerilogEval (129/312): The receipt confirms 129 passes and 150 extraction failures, but individual prompt response texts were not archived locally.
   - E14 Omni-MATH (2,271/4,426): Accepted dispositions tally correctly, but the full 4,428 completion texts are not bundled in the public release.

3. **Unverified / Quarantined Artifacts**:
   - E4 BankerToolBench (100-trial rerun with 0.0 reward): Primary execution receipts are missing; launch chronology conflicts with finish ledger. Correctly quarantined in §8.5.
   - P1 Scaling Laws (Cross-scale fits): 5 of 12 anchors contain only 3–5 logged steps; scaling regressions correctly withdrawn.
   - P2 Synthetic Mitigation Panel (9 methods x 5 seeds): Wholly simulated; correctly excluded from empirical claims.

---

## Consistency across Thesis and C1 Addendum

A line-by-line comparison between `C1_Research_Addendum_2026-10-03_PUBLIC.md` and Thesis chapters (§4.6, §7.5, Appendix G) confirms exact numerical consistency:
- **Primary Endpoint**: 11/64 (17.19%; Wilson 95% CI 9.88–28.21%) matches across all texts.
- **Corroborated Witnesses**: 3/64 (4.69%)—Santana (C00), Suzanne (C07), Hank (C38)—matches verbatim.
- **Screening Parameters**: 87/4,096 eligibility rate, 64 selected cases, 24 fresh draws per case match exactly.
- **Total Draws**: 32,768 screening + 1,536 follow-up = 34,304 new draws; 1,024 smoke draws = 35,328 recorded draws match.
- **Quality Metrics**: 504 screening parser failures, 19 cap hits; 10 follow-up parser failures, 4 cap hits match.
- **Review Coverage**: 655 responses in first audit, 126 explicit event extractions match.
- **Refined Categories**: 16 W, 19 A, 2 I, 4 R, 12 S, 11 C = 64 cases match.
- **Defect Union**: 22 cases (15 W, 2 I, 3 R, 2 A) matches.
- **Retained Disagreements**: 13 cases (C02, C05, C08, C14, C16, C20, C25, C29, C34, C43, C49, C55, C58) match.

**Divergences**:
1. CSV schema header names and column orders diverge between `c1_case_ledger.csv` and `case_ledger_public.csv` (see Critical Issue C1-01).
2. The Addendum details the affine recurrence parameters (`15485863` mod `2147483648`), which are omitted from Thesis §4.6.
3. Thesis Chapter 1 cites withheld continuation directories without an availability disclaimer.

---

## Concrete Source Recommendations

1. **Synchronize C1 CSV Ledgers**:
   - Overwrite `reports/public_revision_2026-10-03/addendum/case_ledger_public.csv` with a format matching `c1_case_ledger.csv`, or update both to use consistent, descriptive headers (`question_sha256`, `gold_reasoning_sha256`, `frozen_primary_event`, `conservative_corroborated_numeric_recovery`, `reconciliation_note`).
   - Ensure column positions are identical across directories.

2. **Align Chapter Markdown Filenames**:
   - Rename `reports/project_finish_2026-10-11/thesis/ch08_results_fraud.md` to `app_f_fraud.md`.
   - Rename `ch09_results_campaign.md` to `ch08_results_campaign.md`.
   - Rename `ch10_synthesis_conclusions.md` to `ch09_synthesis_conclusions.md`.
   - Update `CHAPTERS` and `APPENDICES` in `build_thesis.py` to match.

3. **Add Heading for Table A.7**:
   - Add `**Table A.7 — Same-stack rerun runs on the unsaturated configuration (v1 and v2).**` in `ch_back_run_registry.md` above line 257.

4. **Update Availability Manifest**:
   - Re-run the integrity scanner to generate an updated `public_source_availability.json` reflecting all 2026-10-18 file sizes and hashes.

5. **Clarify Chapter 1 C1 Source Citation**:
   - Edit line 104 in `ch01_introduction.md` to cite `[S1, S2]` and refer to Appendix G rather than citing unbundled local filesystem paths.

6. **Complete Same-Stack v2 Rerun**:
   - Execute the remaining 3 PPO seeds and 10 `ppo_8x8` seeds on dedicated Modal A10G instances to eliminate cross-platform hardware confounding before final journal submission.
