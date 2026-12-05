**Segment scope**: Historical and academic defense manuscripts covering Phase 1 project report, Semester 3 capstone report, Semester 3 main-track paper, Semester 4 P8 fraud paper, and supporting provenance files.

# Potential Mistakes and Improvements

### 1. [Critical] Roster contract violation and uncoordinated namespace reuse for P8-fraud
- **Observation**:
  - The file `platform_hybrid/sem 4 work/P8-fraud.tex` exists as a standalone root document with `\documentclass{article}`.
  - The file `platform_hybrid/sem 4 work/README.md` (lines 32–39) lists `P8-fraud.pdf` as paper 8 in the active "Ready-to-read papers" list.
  - In `platform_hybrid/paper/scripts/publication_worthiness_check.py` (lines 49–72), `P08_fraud` is categorized under `ABSORBED_ARCHIVED` (absorbed into `thesis`, archived under `platform_hybrid/paper/archive/absorbed/P08_fraud/`). The path `platform_hybrid/paper/paper_P8_fraud.tex` is listed under `FORBIDDEN_LIVE_PATHS`.
  - In `platform_hybrid/paper/archive/absorbed/README.md` (lines 18–19), the policy mandates: *"Do not re-list these as separate papers in decks, checklists, or submission queues without restoring them from archive and reopening a program decision."*
  - In `ACTIVE_ROSTER` of `publication_worthiness_check.py` (line 26), active ID `P8` is assigned to `platform_hybrid/paper/neurips_2026_variants/paper_P8_workshop.tex`.
- **Logic Chain**:
  - The repository governance retired the credit-card fraud paper from standalone status.
  - The repository reassigned the identifier `P8` to the NeurIPS workshop manuscript.
  - Maintaining `sem 4 work/P8-fraud.tex` as a standalone candidate paper violates `publication_worthiness_check.py` and creates a dual-paper identity collision.
- **Actionable Remediation**:
  - Retire `sem 4 work/P8-fraud.tex` from active paper rosters.
  - Update `sem 4 work/README.md` to reference `P08_fraud` strictly as an archived thesis appendix.
  - Ensure all internal indices use `P8` exclusively for `paper_P8_workshop.tex`.

---

### 2. [Critical] Non-compilable source state and threefold TikZ figure duplication in P8-fraud.tex
- **Observation**:
  - In `platform_hybrid/sem 4 work/P8-fraud.tex`, line 12 executes `\input{sections/_shared_preamble}`, line 15 executes `\input{sections/_shared_author}`, and lines 19–71 execute 49 section inputs (`\input{sections/p8_*}` and `\input{sections/synth_*}`).
  - No directory named `sections/` exists within `platform_hybrid/sem 4 work/`. The required sections reside only in `platform_hybrid/paper/archive/absorbed/P08_fraud/sections/` and `platform_hybrid/paper/sections/`. Direct compilation via `pdflatex P8-fraud.tex` fails immediately.
  - Lines 76–174 define Figures 1 through 5 (`fig:p08_fig1` to `fig:p08_fig5`).
  - Lines 178–276 repeat Figures 1 through 5 with identical TikZ code and labels.
  - Lines 280–378 repeat Figures 1 through 5 a third time with identical TikZ code and labels.
- **Logic Chain**:
  - The source file contains unanchored relative paths that break isolated compilation.
  - Duplicate labels (`fig:p08_fig1` through `fig:p08_fig5` declared three times each) trigger 10 LaTeX cross-reference multiply-defined warnings.
  - This demonstrates corrupted source assembly in the archived candidate file.
- **Actionable Remediation**:
  - Remove the two redundant blocks of TikZ figures (lines 178–378).
  - Anchor file inputs to canonical repository paths or document that compilation requires the root archive directory.

---

### 3. [Major] Misrepresentation and byte-level duplication of capstone report as main-track-paper.tex
- **Observation**:
  - The file `platform_hybrid/sem 3 work/main-track-paper.tex` has 1,234 lines and 141,871 bytes.
  - An exact diff between `platform_hybrid/sem 3 work/main-track-paper.tex` and `platform_hybrid/sem 3 work/group6-original-report.tex` produces 0 differences (`diff -u` exits with code 0).
  - Both files contain the full PES University Capstone Final Report structure: Title Page (lines 65–95), Roman-numeral front matter, 7 chapters, and full appendices.
  - In `platform_hybrid/sem 3 work/submissions/neurips-main-track/SUBMISSION_MANIFEST.md`, the actual NeurIPS blind-review submission is recorded as `main_anon.tex` (104 KB) and `main_anon.pdf` (51 pages), compiled via `latexmk -pdf main_anon.tex`.
- **Logic Chain**:
  - `main-track-paper.tex` is mislabeled. It contains the university capstone defense thesis rather than the NeurIPS conference submission manuscript.
  - Presenting a duplicate capstone thesis report as the conference submission artifact creates false equivalence between distinct academic deliverables.
- **Actionable Remediation**:
  - Replace or symlink `main-track-paper.tex` with the true NeurIPS conference LaTeX source (`main_anon.tex` or the unanonymized conference source).
  - If retaining the file for historical archival, clearly document that `main-track-paper.tex` in `sem 3 work/` is an archival duplicate of `capstone_final_report.tex`.

---

### 4. [Major] Unresolved empirical contradiction in student contribution records (Aerospace DPO)
- **Observation**:
  - In `platform_hybrid/sem 3 work/group6-original-report.tex` (Table 8.1, line 1117), Arumugam Chetty K's contribution is described as: *"0.5B model | DPO | Keyword generation | Complete external | Positive low-data result; not a broad RL claim."*
  - In `platform_hybrid/sem 3 work/CONTRIBUTIONS.md` (line 14), the entry states: *"Arumugam Chetty K: Aerospace-domain DPO pipeline and formal analysis. The submitted negative result showed that the small preference set did not improve the chosen keyword metric."*
  - In `platform_hybrid/sem 3 work/REVIEW43_ERRATUM.md` (line 9), the conflict is noted: *"Arumugam's aerospace DPO outcome is negative in CONTRIBUTIONS.md and positive in the TeX. Neither version is selected as fact without run-level evidence."*
- **Logic Chain**:
  - The official contribution table asserts a positive outcome.
  - The provenance record asserts a negative outcome.
  - Conflicting claims on student-specific experimental outcomes undermine the integrity of the CRediT statement and student grading records.
- **Actionable Remediation**:
  - Locate primary run execution logs for the 0.5B aerospace DPO pipeline.
  - Harmonize Table 8.1 in the capstone documentation with `CONTRIBUTIONS.md` based on verified run-level evidence.

---

### 5. [Major] Peer attribution deficit in Semester 4 solo paper series
- **Observation**:
  - In `platform_tinker/reports/esa_phase1/Phase1_Project_Report_ZVF.tex`, Section 1.6 ("Contribution of the Candidate", lines 394–421) clearly delineates inherited Semester 3 Group 6 work from new individual work.
  - In contrast, the standalone papers P1 through P8 in `platform_hybrid/paper/` and `sem 4 work/` use `platform_hybrid/paper/sections/_shared_author.tex`.
  - `_shared_author.tex` lists only Arvind C R (author) and Ramesh Prakash Guledgudd (guide).
  - Several P-series papers directly analyze data, codebases, or pipelines produced by Group 6 peers during Semester 3:
    - Sandhya Jeyaraj: three-phase tool-call scaling experiments (used in P5 and general framing).
    - Madhu Kumara L: code-generation GRPO and HumanEval checkpoints (used in P5/P6).
    - Group 6 shared multi-framework infrastructure and literature review.
  - In `platform_hybrid/sem 4 work/claim_lineage_review43.json`, key claims (e.g. `tool_schema_improvement`, `qwen_ppo_grpo_ranking`) are flagged with `"owners_by_role": {}` and `"status": "needs_exact_run_and_contribution_records"`.
- **Logic Chain**:
  - Academic integrity standards (COPE, IEEE, ACM) require attribution for peer contributions incorporated into derivative individual manuscripts.
  - Omitting formal acknowledgments or CRediT attribution of student peers in individual P-series papers creates an attribution deficit.
- **Actionable Remediation**:
  - Add explicit acknowledgments or contribution notes to each standalone paper in `platform_hybrid/paper/` and `sem 4 work/` acknowledging the contributions of Semester 3 Group 6 collaborators.

---

### 6. [Major] Premature publication assertion in canonical CITATION.cff metadata
- **Observation**:
  - In `platform_hybrid/sem 3 work/CITATION.cff` (lines 51–56), the preferred citation declares:
    - `type: conference-paper`
    - `title: "tinker-rl-lab: A Controlled Study of GRPO, PPO, and DPO Across Seven RL Libraries and Five Model Families"`
    - `collection-title: "Advances in Neural Information Processing Systems 39 (NeurIPS 2026)"`
    - `year: 2026`
  - In `platform_hybrid/sem 4 work/claim_lineage_review43.json` (lines 10–11), the audit records:
    - `"submission_status": "no_submission_receipt_in_this_inventory"`
    - `"submission_required_fields": ["venue", "track", "artifact_sha256", "submission_id", "receipt"]`
- **Logic Chain**:
  - A prepared blind-review submission bundle does not constitute proof of submission or peer-reviewed conference publication.
  - Recording a work as published in "Advances in Neural Information Processing Systems 39" in public machine-readable citation metadata without a submission receipt or acceptance notice constitutes premature publication attribution.
- **Actionable Remediation**:
  - Update `CITATION.cff` preferred citation type to `unpublished` or `manuscript`.
  - Clarify in `message` that the manuscript is a preprint / submitted conference artifact pending formal acceptance.

---

### 7. [Major] Institutional student registration number (SRN) discordance across reports
- **Observation**:
  - In `platform_hybrid/sem 3 work/group6-original-report.tex` (lines 80–87) and `source/capstone_final_report.tex`:
    - Arvind C R is recorded with SRN `PES2PGE24DS006`.
    - Sandhya Jeyaraj is recorded with SRN `PES2PGE24DS101`.
    - Arumugam Chetty K is recorded with SRN `PES2PGE24DS022`.
    - Dhruva N Murthy is recorded with SRN `PES2PGE24DS054`.
    - Mohammad Rafi is recorded with SRN `PES2PGE24DS189`.
    - Madhu Kumara L is recorded with SRN `PES2PGE24DS176`.
  - In official Phase 1 reports (`platform_tinker/reports/esa_phase1/Phase1_Project_Report_ZVF.tex`, lines 10, 102, 137, 198), thesis review documentation (`sem 4 work/submissions/mtech-final-review/README.md`, line 88), and final defense records:
    - Arvind C R is recorded with SRN `PES2PGE24DS140`.
    - Sandhya Jeyaraj is recorded in departmental records as `PES2PGE24DS144`.
    - Arumugam Chetty K is recorded as `PES2PGE24DS137`.
    - Mohammad Rafi is recorded as `PES2PGE24DS157`.
    - Dhruva N Murthy is recorded as `PES2PGE23DS169`.
- **Logic Chain**:
  - University capstone deliverables require valid institutional student identification numbers.
  - Discrepant SRNs across official deliverables create institutional non-compliance and student record ambiguity.
- **Actionable Remediation**:
  - Verify authoritative university registry records for all Group 6 candidates.
  - Correct the title pages of `group6-original-report.tex` and `capstone_final_report.tex` to reflect official university SRNs.

---

# Minor Corrections and Typos

### 1. [Minor] Statistical test design ambiguity and sample size inconsistency in capstone reporting
- **Observation**:
  - In `platform_hybrid/sem 3 work/group6-original-report.tex` (Abstract, line 102; line 130; line 217; line 264; line 286), the text states:
    *"held-out GSM8K lift was statistically insignificant, $p=0.26, paired per-prompt p=0.539 (evaluated on a random 50-problem subset)$"*.
  - Lines 129–130 describe the evaluation as a *"GSM8K 200-example slice"*.
  - Line 1064 states: *"The reported $p$-value is based on a between-group test that treats the five GRPO runs and the base model as independent samples at the run level. A paired per-prompt test... is present as `p0_gsm8k_paired.md`."*
  - `REVIEW43_ERRATUM.md` (lines 7–8) notes that $p=0.539$ is associated with 50 prompts in the report and 200 prompts in `p0_gsm8k_paired.md`.
- **Logic Chain**:
  - Mixing between-group run-level $p=0.26$ and paired per-prompt $p=0.539$ within a single parenthetical expression without clear separation confuses the inference design.
  - Conflicting denominator sizes (50 vs 200) impair evaluation reproducibility.
- **Actionable Remediation**:
  - Separate between-group run-level inference ($n=5$ runs, 200 prompts, $p=0.26$) from paired prompt-level inference ($n=50$ or $n=200$, $p=0.539$).
  - Explicitly document prompt IDs for the 50-problem random subset.

---

### 2. [Minor] Discrepant degree program nomenclature across semester milestones
- **Observation**:
  - `platform_hybrid/sem 3 work/group6-original-report.tex` (line 70) lists: *"M.Tech in Data Science and Artificial Intelligence"*.
  - `platform_tinker/reports/esa_phase1/Phase1_Project_Report_ZVF.tex` (line 95) lists: *"Master of Technology in Data Science and Machine Learning"*.
  - `platform_hybrid/sem 4 work/submissions/mtech-final-review/README.md` (line 11) lists: *"M.Tech Data Science & AI"*.
- **Logic Chain**:
  - Official degree titles must remain consistent across degree milestones submitted to the same department and faculty.
- **Actionable Remediation**:
  - Harmonize the program nomenclature across all cover pages according to the official PES University Faculty of Engineering degree registry.

---

### 3. [Minor] Syntactic formatting and unclosed parenthetical in capstone TeX
- **Observation**:
  - In `platform_hybrid/sem 3 work/group6-original-report.tex`, line 102, line 130, and line 1073 contain:
    `($p=0.26, paired per-prompt p=0.539 (evaluated on a random 50-problem subset)$)`.
  - The math mode dollar signs enclose the inner text unevenly, resulting in suboptimal mathematical typesetting in pdflatex.
- **Actionable Remediation**:
  - Reformat to: `($p = 0.26$; paired per-prompt $p = 0.539$, evaluated on a random 50-problem subset)`.
