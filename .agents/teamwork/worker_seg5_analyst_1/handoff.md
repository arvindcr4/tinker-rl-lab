# Handoff Report — Analyst 1 (Segment 5: Historical and Academic Reports)

## 1. Observation
- **Assigned Scope**: Segment 5 covers historical milestones and academic reports:
  - `platform_tinker/reports/esa_phase1/Phase1_Project_Report_ZVF.tex`
  - `platform_hybrid/sem 3 work/group6-original-report.tex` (points to `source/capstone_final_report.tex`)
  - `platform_hybrid/sem 3 work/main-track-paper.tex` (points to `source/capstone_final_report.tex`)
  - `platform_hybrid/sem 4 work/P8-fraud.tex` (points to `../paper/archive/absorbed/P08_fraud/paper_P8_fraud.tex`)
  - Supporting provenance: `PROVENANCE.md` (Sem 3 & 4), `CONTRIBUTIONS.md`, `REVIEW43_ERRATUM.md`, `claim_lineage_review43.json`, `EXPERIMENTS.md`.
- **Primary Observations**:
  1. *Qwen PPO Discrepancy*: `platform_hybrid/sem 3 work/source/capstone_final_report.tex` line 194 states: "the source-of-truth ledger records PPO at 0.225 last-10 reward, while a statistical summary records 0.350." Table 2.3 (line 551) states: "GRPO 0.344; PPO 0.225 in ledger, 0.350 in statistics summary. Artifact-sensitive comparison; not used as a GRPO-over-PPO claim." However, line 280 asserts: "In the recorded comparisons this stability fails: Qwen3-8B favors GRPO on last-10 reward (0.344 vs. PPO 0.225), while Llama-3.1-8B-Instruct favors PPO (0.975 vs. GRPO 0.844)."
  2. *P8 Semantic Mutation*: In `Phase1_Project_Report_ZVF.tex` line 838, P8 is defined as "Integrity / anomaly. An auditor that uses the per-step telemetry... to detect anomalous / manipulated runs" (`p8_detector.py`, AUROC 0.838). In `P8-fraud.tex` lines 13-14, P8 is "A Cross-Domain Measurement Side Study: LLM as Sensor and Scribe, Not Credit-Card Fraud Scorer" (tabular credit-card transactions). In `P8-fraud.tex` lines 76-379, Figures 1 to 5 are duplicated three times identically.
  3. *Objective Mismatch in Phase 1*: `Phase1_Project_Report_ZVF.tex` lines 853-866 formalizes the training runner as a PPO-clipped surrogate with KL penalty to a frozen reference policy $\pi_{\text{ref}}$, claiming lines 321, 337, 797, 869 that when $\sigma_g = 0$, the model is regularized toward $\pi_{\text{ref}}$. In contrast, `capstone_final_report.tex` Table 2.1 (lines 405-423) proves the runner has no reference policy, no KL penalty, no importance ratio, and no clip.
  4. *Post-Hoc Capstone Deliverable Rewrite*: `platform_hybrid/sem 3 work/deliverables/group6-original-report.pdf` (101 pages, dated April 4, 2026) is a literature survey titled "Fine-Tuning Agentic AI Workflows Using Reinforcement Learning". Automated extraction across all 101 pages finds 0 occurrences of "ZVF" or "zero-variance". The source file `source/capstone_final_report.tex` was rewritten on April 23, 2026 into the ZVF empirical audit with altered student SRNs.
  5. *`main-track-paper.tex` Symlink*: In `platform_hybrid/sem 3 work/`, `main-track-paper.tex` is a symlink to `source/capstone_final_report.tex`, repeating the capstone report verbatim in `DOCUMENT_TEXT_MAP.md` (lines 53695-56424). The actual NeurIPS submission manuscript is archived as a 60-page PDF in `submissions/neurips-main-track/main-track-paper.pdf`.
  6. *Arumugam DPO Conflict*: `CONTRIBUTIONS.md` line 14 states: "The submitted negative result showed that the small preference set did not improve the chosen keyword metric." `capstone_final_report.tex` line 629 states: "Arumugam's DPO keyword experiment shows a large relative improvement under a tiny data regime." Table 8.1 line 1117 records: "Positive low-data result; not a broad RL claim."
  7. *GSM8K Sample Size Contradiction*: `capstone_final_report.tex` (lines 102, 130, 217, 264, 286, 545, 731, 781, 798, 1064, 1073) describes $p=0.539$ as "evaluated on a random 50-problem subset." In `platform_hybrid/experiments/p0_gsm8k_paired.md` line 4, "$n = 200$ paired prompts", and Section 3 computes $t=0.614, p=0.539$ across all 200 prompts. Line 1073 of `source/capstone_final_report.tex` contains duplicate parentheticals.
  8. *Missing Submission Receipts*: `claim_lineage_review43.json` records `"submission_status": "no_submission_receipt_in_this_inventory"`.

## 2. Logic Chain
1. The thesis Argument A2 claims an algorithm ranking reversal between Qwen and Llama. This claim relies on Qwen GRPO (0.344) outperforming Qwen PPO (0.225).
2. Because the statistical summary records Qwen PPO as 0.350, using 0.350 yields PPO outperforming GRPO on Qwen (0.350 > 0.344) as well as on Llama (0.975 > 0.844). Both model families favor PPO. The claimed ranking reversal is therefore unsupported by consistent evidence.
3. The designation "P8" was assigned to an RL telemetry classifier in Phase 1, then reassigned to a credit-card tabular study in Semester 4, and separately used for a NeurIPS workshop paper. The credit-card study carries no connection to GRPO or ZVF and contains triple-duplicated figures.
4. Phase 1 report claims that zero-variance prompts retain regularizing KL gradients toward $\pi_{\text{ref}}$. Because the audited codebase contains no reference policy or KL loss term, the gradient for zero-variance prompts is zero across the entire loss. The Phase 1 claim was a theoretical assumption that misrepresents the actual implementation.
5. The submitted Semester 3 deliverable was a 101-page agentic survey without ZVF. The archived TeX report is a post-hoc rewrite that altered student SRNs and replaced the survey with the ZVF audit. This accounts for the unresolved claim ownership recorded in `claim_lineage_review43.json`.
6. `main-track-paper.tex` symlinks to the capstone report, duplicating 2,729 lines in the text map and bypassing the actual 60-page conference submission.
7. Arumugam's DPO study is reported as negative in `CONTRIBUTIONS.md` and positive in `capstone_final_report.tex`.
8. The GSM8K paired test evaluated all 200 prompts, not a 50-problem subset as inserted by automated text replacement.

## 3. Caveats
- No caveats. All findings were verified directly against checked-in PDF documents, LaTeX sources, Python analysis scripts, JSON/Markdown provenance ledgers, and git commit history.

## 4. Conclusion
Historical and academic manuscripts across ESA Phase 1, Semester 3 Capstone, and Semester 4 exhibit substantive claim lineage drift, artifact discrepancies, and structural symlink errors. The primary issues are:
1. The headline Qwen vs. Llama ranking reversal collapses when using the alternative PPO statistical summary value (0.350 vs. 0.225).
2. Study P8 suffers from semantic identity collision across three unrelated projects.
3. Phase 1 theoretical loss formulation contradicts the audited codebase by asserting a reference policy and KL pull that do not exist in the runner.
4. The frozen Semester 3 TeX source represents a post-hoc rewrite of the original Group 6 deliverable with scrambled student SRNs.
5. `main-track-paper.tex` points to the wrong document via an erroneous symlink.
6. Arumugam's DPO outcome is directly contradictory across files.
7. GSM8K paired test sample size is misdescribed as 50 problems rather than 200 prompts due to mechanical regex substitution.
All candidate findings have been compiled into `/Users/arvind/Developer/agentic_repos/tinker-rl-lab/.agents/teamwork/segment_historical_and_academic_reports/handoff_1.md`.

## 5. Verification Method
1. Inspect Qwen PPO values:
   `grep -n "0.225" "platform_hybrid/sem 3 work/source/capstone_final_report.tex"`
   `grep -n "0.350" "platform_hybrid/sem 3 work/source/capstone_final_report.tex"`
2. Verify P8 triplicate figures:
   `grep -n "begin{tikzpicture}" "platform_hybrid/sem 4 work/P8-fraud.tex"`
3. Verify lack of ZVF in original Group 6 PDF:
   `python3 -c "import pypdf; r = pypdf.PdfReader('platform_hybrid/sem 3 work/deliverables/group6-original-report.pdf'); print([i+1 for i, p in enumerate(r.pages) if 'zvf' in p.extract_text().lower()])"`
4. Verify GSM8K paired test sample size:
   `view_file "platform_hybrid/experiments/p0_gsm8k_paired.md"`
5. Verify symlink targets:
   `ls -la "platform_hybrid/sem 3 work"`
