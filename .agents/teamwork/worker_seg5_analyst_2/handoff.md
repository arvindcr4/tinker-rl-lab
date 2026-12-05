# Handoff Report — Segment 5 Analyst 2 (Attribution & Academic Integrity Review)

## 1. Observation

Direct observations and evidence gathered across the four manuscripts and supporting materials:

1. **Active Roster and Absorption Governance**:
   - `platform_hybrid/paper/scripts/publication_worthiness_check.py`:
     - Lines 26: `ACTIVE_ROSTER["P8"] = "platform_hybrid/paper/neurips_2026_variants/paper_P8_workshop.tex"`.
     - Lines 56: `ABSORBED_ARCHIVED["P08_fraud"] = ("thesis", "platform_hybrid/paper/archive/absorbed/P08_fraud")`.
     - Lines 70: `FORBIDDEN_LIVE_PATHS` includes `"platform_hybrid/paper/paper_P8_fraud.tex"`.
   - `platform_hybrid/paper/archive/absorbed/README.md`:
     - Lines 18–19: *"Do not re-list these as separate papers in decks, checklists, or submission queues without restoring them from archive and reopening a program decision."*
   - `platform_hybrid/sem 4 work/README.md`:
     - Lines 32–39: Lists `P8-fraud.pdf` under "Ready-to-read papers" as paper 8.
   - `platform_hybrid/sem 4 work/P8-fraud.tex`:
     - Standalone root document with `\documentclass{article}`.

2. **Source Assembly and Label Duplication in P8-fraud.tex**:
   - `platform_hybrid/sem 4 work/P8-fraud.tex`:
     - Lines 12, 15, 19–71: Calls `\input{sections/...}` for 49 section files, but directory `sections/` does not exist in `platform_hybrid/sem 4 work/`.
     - Lines 76–174: Declares Figures 1 through 5 (`fig:p08_fig1` to `fig:p08_fig5`).
     - Lines 178–276: Identical duplicate block declaring Figures 1 through 5 with identical labels.
     - Lines 280–378: Second identical duplicate block declaring Figures 1 through 5 with identical labels.

3. **Manuscript 3 Misidentification**:
   - `platform_hybrid/sem 3 work/main-track-paper.tex`:
     - 1,234 lines, 141,871 bytes.
     - Command: `diff -u "platform_hybrid/sem 3 work/main-track-paper.tex" "platform_hybrid/sem 3 work/group6-original-report.tex"` exits 0 with zero diff lines.
     - Contains full Capstone Final Report front matter, 7 chapters, and appendices.
   - `platform_hybrid/sem 3 work/submissions/neurips-main-track/SUBMISSION_MANIFEST.md`:
     - Records NeurIPS blind review submission as `main_anon.tex` (104 KB) and `main_anon.pdf` (51 pages), not the capstone report.

4. **Student Contribution Contradiction (Arumugam Aerospace DPO)**:
   - `platform_hybrid/sem 3 work/group6-original-report.tex`, Table 8.1, line 1117:
     `Arumugam keywords | 0.5B model | DPO | Keyword generation | Complete external | --- | Positive low-data result; not a broad RL claim.`
   - `platform_hybrid/sem 3 work/CONTRIBUTIONS.md`, line 14:
     `Arumugam Chetty K | Aerospace-domain DPO pipeline and formal analysis. The submitted negative result showed that the small preference set did not improve the chosen keyword metric.`
   - `platform_hybrid/sem 3 work/REVIEW43_ERRATUM.md`, line 9:
     `Arumugam's aerospace DPO outcome is negative in CONTRIBUTIONS.md and positive in the TeX. Neither version is selected as fact without run-level evidence.`

5. **Peer Attribution in Semester 4 Solo Series**:
   - `platform_tinker/reports/esa_phase1/Phase1_Project_Report_ZVF.tex`, lines 394–421:
     Detailed section 1.6 acknowledging inherited Semester 3 Group 6 foundation.
   - `platform_hybrid/paper/sections/_shared_author.tex`:
     Lists only Arvind C R (student) and Ramesh Prakash Guledgudd (guide).
   - Standalone papers P1–P8 in `platform_hybrid/paper/` and `sem 4 work/` re-analyze Semester 3 experimental assets (Sandhya tool-use, Madhu HumanEval) without peer acknowledgment in author blocks or preambles.
   - `platform_hybrid/sem 4 work/claim_lineage_review43.json`:
     Flags `tool_schema_improvement` and `qwen_ppo_grpo_ranking` with `"owners_by_role": {}`.

6. **Premature Publication Claim in CITATION.cff**:
   - `platform_hybrid/sem 3 work/CITATION.cff`, lines 51–56:
     Declares `type: conference-paper` in `Advances in Neural Information Processing Systems 39 (NeurIPS 2026)`.
   - `platform_hybrid/sem 4 work/claim_lineage_review43.json`, line 10:
     Declares `"submission_status": "no_submission_receipt_in_this_inventory"`.

7. **Student Registration Number (SRN) Discordance**:
   - `platform_hybrid/sem 3 work/group6-original-report.tex`, lines 80–87:
     Arvind C R (`PES2PGE24DS006`), Sandhya Jeyaraj (`PES2PGE24DS101`), Arumugam Chetty K (`PES2PGE24DS022`), Dhruva N Murthy (`PES2PGE24DS054`), Mohammad Rafi (`PES2PGE24DS189`).
   - Official records (`Phase1_Project_Report_ZVF.tex`, `mtech-final-review/README.md`, departmental records):
     Arvind C R (`PES2PGE24DS140`), Sandhya Jeyaraj (`PES2PGE24DS144`), Arumugam Chetty K (`PES2PGE24DS137`), Mohammad Rafi (`PES2PGE24DS157`), Dhruva N Murthy (`PES2PGE23DS169`).

---

## 2. Logic Chain

1. **Roster and Namespace Integrity**:
   - Observation 1 establishes that `P08_fraud` was retired into the thesis and forbidden from live independent status, while active ID `P8` was reassigned to the workshop paper.
   - Retaining `P8-fraud.tex` as a standalone document in `sem 4 work/` and advertising it in `README.md` violates `publication_worthiness_check.py` and creates an uncoordinated namespace collision.

2. **Compilation and TeX Hygiene**:
   - Observation 2 demonstrates unanchored `\input` paths and threefold duplicate TikZ figure declarations.
   - Attempting standalone compilation causes missing file errors and 10 multiply-defined label warnings.

3. **Manuscript Artifact Identity**:
   - Observation 3 proves that `sem 3 work/main-track-paper.tex` is byte-for-byte identical to the capstone defense thesis report.
   - It is not the 51-page NeurIPS conference paper recorded in `SUBMISSION_MANIFEST.md`. Mislabelling the file compromises artifact lineage.

4. **Attribution and Academic Integrity**:
   - Observation 4 reveals directly contradictory assertions ("positive" vs "negative") regarding Arumugam's DPO experiment between the capstone report and `CONTRIBUTIONS.md`.
   - Observation 5 shows that while the Phase 1 report handles provenance responsibly, derivative P-series solo papers reuse Group 6 assets without explicit co-author or peer acknowledgments.
   - Observation 6 indicates that `CITATION.cff` asserts published NeurIPS 2026 status despite the absence of verified submission receipts.
   - Observation 7 shows widespread student SRN discrepancies between the capstone report and university records.

---

## 3. Caveats

- We did not re-run primary model training runs on Tinker or Modal; findings are derived from source text, provenance metadata, script assertions, and diff analysis.
- The Git tag `capstone-final-2026-04-25` was inspected via extracted historical files rather than checking out an active worktree.
- We did not evaluate the external student grades awarded by PES University examination committees.

---

## 4. Conclusion

The historical and academic defense manuscripts in Segment 5 show rigorous internal diagnostics (specifically in `Phase1_Project_Report_ZVF.tex`), but contain two Critical defects, five Major defects, and three Minor defects:
1. **Critical**: `sem 4 work/P8-fraud.tex` violates the active 12-paper roster contract (`publication_worthiness_check.py`), colliding with active `paper_P8_workshop.tex`.
2. **Critical**: `P8-fraud.tex` has unresolvable local input paths and duplicates Figures 1–5 three consecutive times.
3. **Major**: `main-track-paper.tex` is an exact duplicate of the capstone thesis report, not the NeurIPS submission paper.
4. **Major**: Arumugam's DPO experiment outcome is contradictory across primary reports.
5. **Major**: Semester 4 solo papers lack formal peer acknowledgments for reused Semester 3 student assets.
6. **Major**: `CITATION.cff` declares unverified NeurIPS publication status without submission receipts.
7. **Major**: Student SRNs in the capstone report diverge from official university records.

The candidate review has been written to:
`/Users/arvind/Developer/agentic_repos/tinker-rl-lab/.agents/teamwork/segment_historical_and_academic_reports/handoff_2.md`.

---

## 5. Verification Method

To independently verify the observations:
1. **Verify Roster and Absorption Contract**:
   ```bash
   python3 platform_hybrid/paper/scripts/publication_worthiness_check.py
   ```
2. **Verify main-track-paper identity duplicate**:
   ```bash
   diff -u "platform_hybrid/sem 3 work/main-track-paper.tex" "platform_hybrid/sem 3 work/group6-original-report.tex"
   ```
3. **Verify figure triplication in P8-fraud.tex**:
   ```bash
   grep -n "\\caption{\\\\textbf{Transaction Textualization Pipeline}}" "platform_hybrid/sem 4 work/P8-fraud.tex"
   ```
4. **Verify DPO contradiction**:
   Inspect line 1117 of `platform_hybrid/sem 3 work/group6-original-report.tex` vs line 14 of `platform_hybrid/sem 3 work/CONTRIBUTIONS.md`.
5. **Verify CITATION.cff vs receipt status**:
   Inspect lines 51–56 of `platform_hybrid/sem 3 work/CITATION.cff` vs line 10 of `platform_hybrid/sem 4 work/claim_lineage_review43.json`.
