# Review Candidate 4: Capstone M.Tech Thesis & C1 Addendum (Attribution, Byte-Lock Integrity & Synthesis)

**Segment scope**: M.Tech Capstone Thesis (`reports/project_finish_2026-10-11/thesis/`) and C1 Research Addendum (`reports/public_revision_2026-10-03/addendum/C1_Research_Addendum_2026-10-03_PUBLIC.md`).

## Summary Assessment

This candidate review evaluates the complete 308-page M.Tech Capstone Thesis manuscript and the accompanying C1 Research Addendum. The audit prioritizes four domains:
1. Verification of byte-locked provisional `SAMESTACK-V2` blocks.
2. Academic attribution, institutional lineage, and declarations.
3. Bibliography hygiene and citation completeness in `references.bib`.
4. Soundness of cross-study synthesis and conclusions in Chapter 10 (compiled Chapter 9) against experimental results in Chapters 6 through 9.

The review confirms that the author rigorously preserved the provisional boundaries of `SAMESTACK-V2`. Stored experimental records were not modified or overwritten. Unsupported scaling laws, synthetic prediction claims, and contaminated arithmetic contrasts were systematically retracted or excluded from core scientific support. The compilation pipeline (`build_portable.sh` using `tectonic`) builds cleanly with zero undefined citations, zero unresolved cross-references, and zero page boundary violations.

However, several substantive governance and presentation issues require remediation before final institutional submission:
- The frontmatter retains an unsigned declaration disclaimer and placeholder author approval notes.
- Mandatory institutional approval certificates are omitted.
- An attribution asymmetry exists between the individual author, current guide, and inherited Semester 3 student collaborators.
- Three web bibliography entries lack publication years, and one tech report entry contains double-brace author encapsulation.
- A structural indexing discrepancy exists between markdown filenames and compiled chapter numbers.

---

## Critical Issues

No critical issues were identified that invalidate the core mathematical derivations, empirical data records, or primary thesis conclusions. The author exercised substantial restraint by retracting overclaims and strictly preserving provisional empirical boundaries.

---

## Major Issues

### [Major] Issue 1: Unsigned Declaration Draft and Omission of Mandatory Institutional Certificate Page
- **Location**: `reports/project_finish_2026-10-11/thesis/frontmatter.tex`, lines 74, 81, 105–110, 113–120.
- **Observation**:
  - Line 74 explicitly notes: `"It is not a certified institutional submission and does not carry the historical certificate."`
  - Line 81 displays a bold draft disclaimer: `\textbf{Unsigned declaration draft; requires the author's confirmation.}`
  - Lines 105–110 contain an unexecuted signature line (`\dotfill \\ \textbf{Arvind C R}`).
  - Line 113 contains an editorial placeholder: `% NEEDS AUTHOR APPROVAL (16 October 2026 draft): expanded from the tools...`
  - The manuscript entirely omits the standard PES University M.Tech Thesis Certificate page signed by the Project Guide, Head of Department, and External Examiners.
- **Root Cause**: The manuscript was packaged as an evaluation review draft rather than an institutional submission copy.
- **Impact**: While acceptable for internal pre-defense audits, an uncertified manuscript without signed declarations cannot be admitted for official degree conferral under university statutory regulations.
- **Recommended Remediation**:
  1. Remove the draft disclaimer at line 81.
  2. Complete and sign the student declaration.
  3. Re-insert the formal PES University Certificate page with signature blocks for Project Guide Ramesh Prakash Guledgudd, the CSE Head of Department, and designated Examiners.

---

### [Major] Issue 2: Attribution Asymmetry Regarding Semester 3 Student Collaborators and Prior Guides
- **Location**: `reports/project_finish_2026-10-11/thesis/frontmatter.tex` (Declaration lines 88–96; Acknowledgement lines 174–182) vs. `ch_back_reproducibility.md` (lines 66–67).
- **Observation**:
  - In `frontmatter.tex` (Declaration line 90 and Acknowledgement line 178), the foundational work is attributed vaguely to `"the Semester-3 project group, of which I was a member"`.
  - In contrast, current guide Ramesh Prakash Guledgudd is acknowledged prominently by name on the title page and in the acknowledgements.
  - The names of the five Semester 3 student co-authors (Sandhya Jeyaraj, Madhu Kumara L, Mohammad Rafi, Dhruva N Murthy, Arumugam Chetty K) and the two original project guides (Dr. Anwesh Reddy Paduri and Dr. Narayana Darapaneni) appear only in Appendix B §B.9.
- **Root Cause**: The frontmatter declaration summarizes institutional group work at a high level without transferring specific co-author names from provenance records.
- **Impact**: Omitting collaborator names from the prominent frontmatter declaration creates an attribution asymmetry. Institutional evaluators may view this as insufficient credit for the multi-framework harness and initial baseline integrations.
- **Recommended Remediation**:
  Explicitly name the five student collaborators and both original project guides in the frontmatter Declaration and Acknowledgement sections.

---

### [Major] Issue 3: Incomplete Entry Metadata in Bibliography (`@misc` Entries Lacking Publication Years)
- **Location**: `reports/project_finish_2026-10-11/thesis/references.bib`, lines 839–844, 855–860, 923–928.
- **Observation**:
  - Three `@misc` entries lack a `year` or `date` field:
    1. `halluminatewebbench`: GitHub benchmark repository for WebBench (`https://github.com/Halluminate/WebBench`).
    2. `khandpurswemultilingual`: 300-task SWE-bench Multilingual benchmark announcement (`https://www.swebench.com/multilingual.html`).
    3. `openrewardplatform`: OpenReward platform documentation (`https://openreward.ai/`).
- **Root Cause**: The bibliography maintainers included access dates in the `note` field but omitted explicit `year` fields to avoid inventing release dates.
- **Impact**: Author-year citation processors (such as Natbib and standard BibTeX styles) render references lacking years as `(Author, n.d.)` or emit compilation warnings under strict validation.
- **Recommended Remediation**:
  Add `year = {2024}` or `year = {2025}` based on the initial release dates established in the respective public repository commit logs and website announcement headers.

---

### [Major] Issue 4: Structural File-Index to Chapter-Numbering Divergence
- **Location**:
  - File tree: `ch08_results_fraud.md`, `ch09_results_campaign.md`, `ch10_synthesis_conclusions.md`.
  - Build script: `reports/project_finish_2026-10-11/thesis/build_thesis.py`, lines 32–52.
  - Markdown headings: `ch09_results_campaign.md` line 1 (`# 8. The E1–E14 Infrastructure...`), `ch10_synthesis_conclusions.md` line 1 (`# 9. Cross-Study Synthesis...`).
- **Observation**:
  - `ch08_results_fraud.md` was relocated from the main text to Appendix F because it describes a synthetic supervised learning side study.
  - Consequently, `ch09_results_campaign.md` compiles as Chapter 8, and `ch10_synthesis_conclusions.md` compiles as Chapter 9.
  - In `ch01_introduction.md` line 135, the text refers to Chapter 9 for Synthesis, matching the compiled PDF.
  - However, across scripts, commit messages, and internal documentation, authors and automated agents frequently refer to "Chapter 10" and "Chapter 8".
- **Root Cause**: Incomplete file renaming following the migration of the fraud study to Appendix F.
- **Impact**: Discrepancies between markdown file basenames and rendered chapter numbers increase cognitive burden and lead to broken cross-references in automated tools.
- **Recommended Remediation**:
  Add an explicit note in `README.md` and chapter headings documenting the mapping between file basenames and compiled chapter numbers.

---

## Minor Issues & Nits

### [Minor] Issue 5: Malformed Double-Brace Encapsulation for Personal Names in `group6capstone2026survey`
- **Location**: `reports/project_finish_2026-10-11/thesis/references.bib`, lines 282–289.
- **Observation**:
  Line 283 defines:
  `author = {{Madhu Kumara L} and {Sandhya Jeyaraj} and {Mohammad Rafi} and {Arumugam Chetty K} and {Arvind C R} and {Dhruva N Murthy}},`
- **Root Cause**: Each individual author name is enclosed in double curly braces `{...}`.
- **Impact**: Double braces signal institutional or corporate authors to BibTeX. This prevents standard surname-first sorting and comma separation.
- **Recommended Remediation**:
  Change to standard personal author format:
  `author = {Madhu Kumara, L. and Jeyaraj, Sandhya and Rafi, Mohammad and Chetty K., Arumugam and Arvind, C. R. and Murthy, Dhruva N.},`

---

### [Minor] Issue 6: Unresolved Cross-Platform Calibration Tag in Section 6.5.5
- **Location**: `reports/project_finish_2026-10-11/thesis/ch06_results_core.md`, line 187.
- **Observation**:
  Paragraph heading reads: `**Execution platform. [PENDING: cross-platform calibration]**`.
  The text explains that remaining PPO seeds and the `ppo_8x8` arm were executed on Colab A100 rather than Modal A10G, introducing potential decoding shifts.
- **Root Cause**: The author left an active bracketed marker indicating ongoing calibration.
- **Impact**: While scientifically transparent, bracketed `[PENDING: ...]` markers give the appearance of an unpolished manuscript draft.
- **Recommended Remediation**:
  Revise the heading to: `**Execution platform and cross-platform calibration boundary.**` and state clearly that cross-platform calibration is an open analytical objective.

---

### [Minor] Issue 7: Quarantined Status and Conflicting Chronology for E4 Full Rerun
- **Location**: `reports/project_finish_2026-10-11/thesis/ch09_results_campaign.md`, lines 105–115; `ch10_synthesis_conclusions.md`, lines 27, 51, 106.
- **Observation**:
  The thesis properly quarantines the secondary 100-trial zero-mean record for BankerToolBench (`E4`) because its reported execution date contradicts the pending-state ledger and lacks primary job receipts.
- **Root Cause**: Secondary log exports contained inconsistent timestamps.
- **Impact**: Removing empirical histogram data prevents misleading conclusions, but leaves E4 without a verified full-run score.
- **Recommended Remediation**:
  Ensure all references consistently emphasize that E4 full-run outcomes remain unresolved pending primary trajectory recovery.

---

## Byte-Locked Provisional Block Audit

### Integrity Verification of SAMESTACK-V2 Provisional Blocks
The dispatch assignment requires strict verification that byte-locked provisional `SAMESTACK-V2` blocks across `frontmatter.tex`, `ch_back_errata.md`, and `ch01_introduction.md` remain unmodified.

The audit verified every occurrence against the historical baseline:
1. **`frontmatter.tex` (Line 72 & Line 212)**:
   - Line 72: *"Table 6.2 retains the existing provisional v2 snapshot, including its seven completed PPO seeds and pending exposure-matched control. Its values were not regenerated or promoted to final equivalence."*
   - Line 212: *"The existing provisional v2 snapshot uses a 512-token cap and warm-started critic, with GRPO minus PPO $+0.0076$ (95\% interval $[-0.0034,+0.0185]$) over seven paired seeds. Its interim TOST does not settle the pending exposure-matched comparison."*
   - Status: **VERIFIED PASS (Strictly Unmodified)**.

2. **`ch01_introduction.md` (Lines 31, 67, 89, 151, 170)**:
   - Line 31: Confirms +0.0076 contrast and interim TOST are retained unchanged and explicitly provisional.
   - Line 67: Documents GRPO G8 - PPO of +0.76 percentage points (+0.0076; 95% CI [-0.34, +1.85] points), interim TOST $p = 0.016$ at $\pm 2$ points ($\pm 0.02$).
   - Line 151 (Table 1.1): Exactly matches Table 6.2 (10 seeds GRPO G8/G2, 7 seeds PPO, 3 pending, exposure-matched PPO pending, 1,319 GSM8K test items).
   - Status: **VERIFIED PASS (Strictly Unmodified)**.

3. **`ch_back_errata.md` (Lines 51, 63, 68)**:
   - Line 51: Replaces v1 +0.050 gap with v2 rerun: $+0.0076$ (95% CI $[-0.34, +1.85]$ points), interim TOST at $\pm 0.02$ ($p = 0.016$), $G8 - G2 = +0.0079$ ($p = 0.14$).
   - Line 63 & 68: Reaffirms Table 6.2 and numbers remain unchanged and provisional.
   - Status: **VERIFIED PASS (Strictly Unmodified)**.

4. **`ch06_results_core.md` (Lines 167–185, Table 6.2)**:
   - Single source of truth: Table 6.2 retains identical seeds (10, 10, 7), accuracies (0.655 -> 0.699, 0.655 -> 0.691, 0.654 -> 0.690), paired differences (+0.0076, +0.0079, +0.0004), and TOST p-values.
   - Status: **VERIFIED PASS (Strictly Unmodified)**.

5. **`ch10_synthesis_conclusions.md` (Lines 13, 83–84)**:
   - Exactly reflects Table 6.2 headlines without modification or overclaim.
   - Status: **VERIFIED PASS (Strictly Unmodified)**.

Conclusion: **Zero unauthorized modifications or numerical alterations occurred across all provisional SAMESTACK-V2 blocks.**

---

## Attribution & Academic Lineage Review

### Student vs. Project Baseline Differentiation
- **Inherited Baseline (Semester 3)**:
  - Freeze boundary: Git tag `capstone-final-2026-04-25` (commit `21a99ef766543a1ca86bfbad188445d3596ea73c`).
  - Scope: Multi-framework training harness, baseline integrations (Tinker, TRL, SkyRL), initial GRPO/PPO/DPO implementations, early literature survey.
- **Individual Contribution (Semester 4)**:
  - Solo-authorship boundary: Commit `282e6b4f0f158de11b3f5bb4656e2d871f68f5c0` (7 July 2026).
  - Scope: P1–P7 technical reports, ZVF formalization and recomputation, minimum reporting standard (P5), machine-readable registry and `stackdiff` tool (P6), adaptive controller analysis (P7), E1–E14 benchmark governance campaign, and C1 research addendum.
- **Assessment**:
  The thesis maintains a clean evidentiary boundary. The author avoids claiming shared codebase lines as individual intellectual property, framing contributions around research design, diagnostic metrics, and governance audits.

### Institutional Guidance & Declarations
- **Project Guide**: Ramesh Prakash Guledgudd is acknowledged for technical guidance and support of conservative/negative reporting.
- **AI Tool Usage Declaration**:
  `frontmatter.tex` lines 122–167 provide an unusually thorough disclosure covering coding agents (Claude Code, OpenAI Codex, Factory Droid), parallel sessions (Grok CLI, Muse CLI, Antigravity with Gemini), automated literature search (hyperresearch), and LLM verification passes (Kimi).
- **Compliance Status**: Comprehensive in scope, but requires removal of draft disclaimer tags and formal signature.

---

## Bibliography & Citation Hygiene

### Verification Methodology & Results
An automated audit of `reports/project_finish_2026-10-11/thesis/references.bib` against all thesis markdown chapters and LaTeX files yielded:
- **Total BibTeX Entries in `references.bib`**: 122 entries.
- **Total Citations Collected in Text**: 259 citation instances.
- **Duplicate Keys**: 0 duplicate keys.
- **Missing Keys (Cited in Text but Absent in Bib)**: 0 missing keys.
- **Unused Entries (Present in Bib but Never Cited)**: 0 unused keys.
- **Syntax and Braces Balance**: 100% balanced braces.
- **BibTeX / LaTeX Compiler Diagnostics**: `build/thesis_master.log` contains 0 undefined citation warnings and 0 BibTeX errors.

### Noted Minor Discrepancies
1. Missing `year` fields in three `@misc` entries (`halluminatewebbench`, `khandpurswemultilingual`, `openrewardplatform`).
2. Double curly braces around individual personal names in `group6capstone2026survey`.
3. Acronyms in entry titles (`{LLM}`, `{RL}`, `{PPO}`, `{GRPO}`, `{GSM8K}`, `{LoRA}`) are correctly preserved in braces.

---

## Synthesis & Recommendations

### Soundness of Chapter 10 Conclusions Against Chapters 6–9
A rigorous adversarial cross-check was conducted between the synthesis claims in Chapter 10 (compiled Chapter 9) and the underlying evidence in Chapters 6 through 9:

1. **ZVF Signal Starvation Diagnostic (§9.1 vs. §6.3)**:
   - *Claim*: ZVF is an exact algebraic consequence of within-group variance collapse, recomputable from stored reward tensors (0.130, 0.190, 0.155; pooled 0.158), but does not predict held-out accuracy.
   - *Audit*: Fully justified. Chapter 6 §6.3.4 explicitly demonstrates that earlier correlation claims ($r = 0.22, r = 0.80$) arose from synthetic simulation rows and mixed outcome metrics. Chapter 10 accurately bounds the finding.

2. **Cross-Scale Scaling Laws (§9.1 vs. §6.1–6.2)**:
   - *Claim*: Five interrupted traces and heterogeneous single-seed runs prevent fitting an asymptotic scaling law or establishing a scaling null.
   - *Audit*: Fully justified. Unsupported power-law extrapolations were appropriately removed.

3. **Same-Stack PPO vs. GRPO (§9.1, §9.3 vs. §6.2.3, §6.5.5)**:
   - *Claim*: The historical arithmetic contrast is uninformative due to training overlap and saturation. The unsaturated v1 contrast (+5.0 points) is superseded by v2's provisional +0.76-point contrast (95% CI [-0.34, +1.85]), which fails to establish equivalence or superiority.
   - *Audit*: Fully justified. All numbers, confidence intervals, and TOST bounds in Chapter 10 match Table 6.2 exactly.

4. **Reporting Registry & Adaptive Controller (§9.1 vs. §7.1–7.3)**:
   - *Claim*: The registry and `stackdiff` tool represent functional reporting infrastructure, but do not validate causal outcome prediction. The adaptive controller's 92% escalation share on all-correct groups is predicted by the reward level, and plug-in Bernoulli models impose zero rescue.
   - *Audit*: Fully justified. Chapter 10 accurately conveys the theoretical and empirical limits established in Chapter 7.

5. **Campaign Infrastructure Audit (§9.1 vs. §8.1–8.7 / ch09)**:
   - *Claim*: The 40-step Qwen3.6-35B-A3B actor provides infrastructure and harness audit data across fourteen suites, not proof of RL training efficacy. The strict no-pooling rule is upheld, and paired comparisons with the base model show no significant difference.
   - *Audit*: Fully justified. Chapter 10 correctly avoids claiming capability gains.

6. **C1 Research Addendum Soundness**:
   - *Claim*: Frozen 11/64 score (17.19%) contains 3 corroborated numerical witnesses (4.69%), 3 convention-dependent interpretations, 4 ambiguous cases, and 1 wrong-reference match.
   - *Audit*: Fully justified. Chapter 10 and Section 7.5 align perfectly with `C1_Research_Addendum_2026-10-03_PUBLIC.md`.

### Recommended Action Items
1. **Frontmatter Finalization**: Remove `Unsigned declaration draft` disclaimers and insert the formal PES University Certificate page.
2. **Attribution Balance**: Add the five Semester 3 student collaborators and two prior guides by name to the frontmatter Declaration and Acknowledgement.
3. **Bibliography Polish**: Add publication years to `halluminatewebbench`, `khandpurswemultilingual`, and `openrewardplatform`, and correct the author format in `group6capstone2026survey`.
4. **Draft Marker Cleanup**: Replace bracketed `[PENDING: ...]` markers in Section 6.5.5 with formal scientific delimitation statements.
