# Handoff Report: Analyst 4 (Segment 1: platform_hybrid_core)

## 1. Observation
- **Tectonic Compilation Baseline**:
  Executed `/opt/homebrew/bin/tectonic -X compile paper_P4_length_bias.tex --keep-logs --keep-intermediates --untrusted` in `platform_hybrid/paper/`.
  The compilation completed with exit code 0 but logged:
  - `paper_P4_length_bias.log:1062`: `LaTeX Warning: Reference 'sec:frontier-critic-degeneracy' on page 43 undefined`
  - `paper_P4_length_bias.log:1073`: `LaTeX Warning: There were undefined references.`
  - `sections/length_bias_iter36.tex:115`: `Overfull \hbox (9.67932pt too wide)`
  - `sections/length_bias_iter132.tex:113`: `Overfull \hbox (9.34505pt too wide)`
  - `sections/cdh_echo_synthesis.tex:19`: `Overfull \hbox (9.35332pt too wide)`
- **Dangling Draft Markers**:
  `platform_hybrid/paper/sections/length_bias.tex` contained five unexpanded occurrences of `§5.X` at lines 205, 207, 211, 214, and 275 (Table~\ref{tab:length-bias-horizon}).
- **Generation Ceiling Proximity**:
  In `sections/length_bias.tex:38` and `experiments/results/length_bias_summary.tsv`, GSM8K-CoT step-0 mean completion length is $194.4$ tokens with a hard cap of $200$ tokens ($97.2\%$).
  In `sections/length_bias.tex:237` and `experiments/tinker-runs/results/p4uncap_*.json`, Qwen3-8B step-0 mean length is $999$--$1{,}004$ tokens with a cap of $1{,}024$ tokens ($97.6\%$--$98.0\%$).
- **Harness Denominator Discrepancy**:
  The thesis audit record in `reports/project_finish_2026-10-11/thesis/ch06_results_core.md:145` notes:
  `The historically adjacent live_zvf_probe.py source at commit 1959effe sums full-sequence log probabilities, supplies an extra final token-zero target and refreshes the sampler only at save intervals; --loss drgrpo changes reward standardisation, without introducing canonical fixed-token loss normalisation.`
  Artifacts also preserve contaminated runs under `p4uncap_drgrpo_*.invalid_actually_grpo.json`.
- **ZVF & Scaling Corrections**:
  `paper_P2_zvf_falsification_note.tex:33` explicitly states: `An earlier version of this note claimed that the i.i.d. Bernoulli model ZVF_iid is "sign-wrong"... We withdraw that claim.`
  `paper_P1_identifiability_note.tex:37` states: `An earlier MoE-vs-dense positive gap (+0.338, one-sided p=0.023) is WITHDRAWN`.

## 2. Logic Chain
1. **Compilation Cleanliness**: From Observation 1, `sec:frontier-critic-degeneracy` was defined in `critic_degeneracy_hypothesis.tex` (included in P3) but missing when P4 was compiled standalone. Applying `\ifcsname r@sec:frontier-critic-degeneracy\endcsname` resolved the undefined reference while preserving cross-paper compatibility.
2. **Layout Compliance**: From Observation 1, table and equation formatting produced overfull boxes. Adjusting column separation, math alignment, and text mode formatting eliminated all warnings.
3. **Drafting Integrity**: From Observation 2, `§5.X` was a residual marker from the monolithic compendium. Replacing it with explicit references restored readability for external reviewers.
4. **Censoring as a Confound**: From Observation 3, initial completions were generated within $2\%$--$3\%$ of the hard truncation limit. In an autoregressive model, trajectories expanding beyond the cap are forcibly truncated, invalidating syntax and forfeiting reward. Therefore, observed length reductions cannot be unambiguously attributed to genuine policy compression under RL; they are heavily confounded by truncation boundary avoidance.
5. **Loss Formulation Fidelity**: From Observation 4, Dr.\,GRPO relies fundamentally on replacing the per-sequence length divisor $1/|o_i|$ with a constant token denominator. Because the execution script only omitted $\sigma_r$ reward division, the empirical comparison did not test the core mathematical contribution of Dr.\,GRPO.

## 3. Caveats
- No new GPU training was conducted (computational artifacts are frozen). Findings are derived from analytical verification of equations, execution code inspection, and offline analysis of existing TSV/JSON logs.
- The 200-token and 1024-token caps were acknowledged as bounds by the authors, but the degree to which initial token distributions sat against the ceiling was not adequately highlighted as a confounding threat to the compression claim.

## 4. Conclusion
Paper P4 provides a well-documented bounded negative result regarding short-horizon length debiasing, but its claims of intrinsic length compression must be tempered by the severe ceiling censoring confound. Furthermore, harness discrepancies in `--loss drgrpo` mean the token-denominator normalization remains unvalidated. Source files in `platform_hybrid/paper/` have been remediated to ensure clean Tectonic compilation (0 errors, 0 undefined references).

## 5. Verification Method
1. Re-test Tectonic compilation:
   ```bash
   cd /Users/arvind/Developer/agentic_repos/tinker-rl-lab/platform_hybrid/paper
   /opt/homebrew/bin/tectonic -X compile paper_P4_length_bias.tex --keep-logs --keep-intermediates --untrusted
   ```
   Inspect `paper_P4_length_bias.log` to confirm 0 errors and 0 warnings.
2. Inspect generated review reports:
   - `reports/teamwork_document_review/review_paper_P4_length_bias.md`
   - `.agents/teamwork/segment_platform_hybrid_core/handoff_4.md`
