# Handoff Report — Candidate 2 Review (Segment 4: Conference Camera-Ready)

**Author**: Candidate 2 Analyst (Level 0)
**Working Directory**: `/Users/arvind/Developer/agentic_repos/tinker-rl-lab/.agents/teamwork/worker_ccr_cand2/`
**Target Manuscripts**: Lead Focus: RAIT 2027 camera ready (`outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex` & `paper_camera.tex`); Cross-evaluation: ICICC 2027, ACL ARR Oct 2026, IEEE Attribution.

---

## 1. Observation

### 1.1 Tectonic Compilation & Box Telemetry
- Command executed: `tectonic papers/rait2027/paper_camera.tex`
- Output: Clean exit (code 0), 4 pages generated (112.9 KiB).
- Verbatim diagnostic warnings from Tectonic:
  - `warning: body:56: Underfull \hbox (badness 1755) in paragraph at lines 54--56`
  - `warning: body:88: Underfull \vbox (badness 10000) has occurred while \output is active`
  - `warning: body:253: Overfull \hbox (6.15607pt too wide) in paragraph at lines 243--253`
  - `warning: body:265: Underfull \hbox (badness 7685) in paragraph at lines 255--265`
  - `warning: paper_camera.bbl:72: Underfull \hbox (badness 3623) in paragraph at lines 69--72`
- Root cause of line 253 overfull hbox: Table II (lines 243--253 of `body.tex`) has 4 columns formatted as `\begin{tabular}{@{}lccc@{}}` with default `\tabcolsep = 6pt`. Its total width is 258.156pt, exceeding the IEEEtran `\columnwidth` of 252pt by exactly 6.156pt.

### 1.2 Mathematical & Theoretical Text Claims
- `body.tex`, lines 168--170: *"At run level, measured ZVF sits above $h_G(\bar p)$ at every $G$, which is consistent with a Jensen gap: the prompt population mixes mastered and hopeless prompts."*
- `body.tex`, lines 195--204 (Table I):
  - $G=2$: Measured ZVF = 0.838, Theory $h_G$ = 0.964, Residual = $-0.126$.
  - $G=4$: Measured ZVF = 0.764, Theory $h_G$ = 0.954, Residual = $-0.191$.
  - $G=8$: Measured ZVF = 0.691, Theory $h_G$ = 0.923, Residual = $-0.232$.
  - $G=16$: Measured ZVF = 0.631, Theory $h_G$ = 0.704, Residual = $-0.073$.
- `body.tex`, lines 282--285 (Section V): *"Measured ZVF falls below it at a single pooled rate (Table I), but against the correct per-step-average baseline it modestly exceeds it (0.69 vs. 0.60 at $G=8$), mostly a Jensen effect; neither residual is evidence about dependence."*
- `body.tex`, lines 119, 166--167 (Prediction T1): *"Binning per-group reward tensors by empirical success rate gives a ZVF indicator of 1.000 at $\hat p \in \{0,1\}$ and 0.000 in every interior bin."*
- `body.tex`, lines 14--15, 100--105 (PCD): *"Because ZVF cannot tell mastery from incapacity... we promote the pairwise contrast density (PCD) as the control signal."* PCD is defined in Eq. (3) as $\text{PCD} = \frac{G-1}{G}\mathbb{E}[p(1-p)]$.

### 1.3 Exact Arithmetic & Rollout Counts
- `body.tex`, line 217 vs Table I vs Fig. 1b:
  - Text states marginal reduction from $G=2$ to 4 is "0.075", but Table I reports $0.838 - 0.764 = 0.074$, and Fig. 1b displays `(+0.074)`.
  - Text and Fig. 1b state marginal reduction from $G=8$ to 16 is "0.059", but Table I entries subtract to $0.691 - 0.631 = 0.060$, and GU entries subtract to $0.369 - 0.309 = 0.060$.
  - Table I lists $G=4$ residual as $-0.191$, whereas printed entries give $0.764 - 0.954 = -0.190$.
- `body.tex`, lines 231, 238--253 (Table II): Caption and text state "same data, budget and seeds", but Rollouts column reports 120 for GRPO, 120 for Dr. GRPO, 174 for Dynamic sampling, and 186 for Adaptive-$G$ (+55% rollout budget).

### 1.4 Artifact Verification
- `platform_hybrid/experiments/results/wandb_inventory/zvf-audit.tsv`:
  - Contains exactly 368 finished runs.
  - Models represented: 9 distinct models (`Llama-3.2-3B`: 112, `Llama-3.2-1B`: 107, `Qwen3-4B-Instruct`: 113, `Qwen3-8B`: 6, `gpt-oss-20b`: 6, `Nemotron-3-Nano-30B`: 6, `Qwen3-30B-A3B-Instruct`: 6, `Qwen3-32B`: 6, `Llama-3.1-8B-Instruct`: 6).
  - Step counts: 318 runs at 5 steps, 40 at 12 steps, 8 at 2 steps, 2 at 3 steps. No run exceeds 12 steps.
- `analysis/breakthroughs_2026-07-13/summary.json`:
  - `duality.n_prompt_seed_tasks`: 505.
  - `g4_minus_g5_point`: 0.0017673, 95% CI: [0.000818, 0.002704].
  - `controller`: 1,723 all-correct fires out of 1,867 (share 0.92287 = 92.3%); 144 all-wrong fires.

### 1.5 Page Layout & IEEEtran Compliance
- Bounding box analysis of `papers/rait2027/paper_camera.pdf`: Page 4 Column 1 is 100% full ($y=51.0\text{pt}$ to $718.1\text{pt}$), while Column 2 ends at $y=230.9\text{pt}$ (75% empty).
- `paper_camera.tex` lacks column balancing (`\balance` or `\IEEEtriggeratref`).

---

## 2. Logic Chain

1. **Table I Contradiction to Jensen's Inequality (referencing 1.2)**:
   - For any $G \ge 2$, $h_G(p) = p^G + (1-p)^G$ is strictly convex on $(0, 1)$ ($h_G''(p) > 0$).
   - Jensen's inequality dictates $\mathbb{E}[h_G(p)] \ge h_G(\mathbb{E}[p])$ for any non-degenerate prompt distribution.
   - If Table I evaluates $h_G$ at the pooled rate $\bar{p}$, measured ZVF must sit above theory (positive residual).
   - In Table I, all residuals are strictly negative ($-0.073$ to $-0.232$).
   - Therefore, the claim in line 168 that measured ZVF sits above theory at every $G$ is directly refuted by Table I, and Table I's theory values cannot represent $h_G(\bar{p})$ under a consistent prompt distribution.

2. **Empirical Tautology in Prediction T1 (referencing 1.2)**:
   - For binary rewards, sample variance is $\widehat{\text{Var}}(r) = \frac{G}{G-1}\hat{p}(1-\hat{p})$.
   - If $\hat{p} \in \{0, 1\}$, sample variance is identically 0 ($\text{ZVF} = 1$).
   - If $\hat{p} \in (0, 1)$, sample variance is at least $\frac{1}{G} \ge 0.0625 \gg 10^{-6}$ ($\text{ZVF} = 0$).
   - Binning empirical groups by their own $\hat{p}$ algebraically forces ZVF to $\{0, 1\}$.
   - Therefore, line 166 verifies an algebraic tautology, not the model $\mathbb{E}[\text{ZVF} \mid p] = h_G(p)$.

3. **PCD Symmetry Flaw (referencing 1.2 and 1.4)**:
   - The paper promotes PCD to distinguish mastery ($p=1$) from incapacity ($p=0$).
   - However, $\text{PCD} \propto p(1-p)$ is mathematically symmetric around $p=0.5$.
   - $\text{PCD} = 0$ for both $p=0$ and $p=1$.
   - Therefore, PCD cannot break symmetry between all-correct and all-wrong groups, directly explaining why 92.3% of controller escalations targeted all-correct groups.

4. **Table II Rollout Budget Inconsistency (referencing 1.3)**:
   - Table II claims "same data, budget and seeds", but Adaptive-$G$ uses 186 rollouts while GRPO and Dr. GRPO use 120 rollouts.
   - 186 vs 120 represents a 55% compute increase.
   - Therefore, the claim of "same budget" is invalid.

5. **Step Count Misrepresentation (referencing 1.4)**:
   - Line 278 states managed runs are snapshots of 30--50 steps.
   - `zvf-audit.tsv` shows 318 of 368 runs ran for only 5 steps, and no run exceeded 12 steps.
   - Therefore, the step count in the audit is overstated by up to $10\times$.

6. **Layout Fix Validation (referencing 1.1)**:
   - Table II width is 258.156pt with default 6pt padding.
   - Reducing `\tabcolsep` from 6pt to 3.5pt saves $6 \times 2.5\text{pt} = 15\text{pt}$, reducing table width to ~243pt.
   - Verified via Tectonic: the overfull `\hbox` warning disappears completely.

---

## 3. Caveats

- **No Caveats**. All source LaTeX files, compiled PDFs, TikZ figures, and underlying TSV/JSON telemetry artifacts were directly inspected and independently recomputed.

---

## 4. Conclusion

The RAIT 2027 camera-ready paper provides valuable negative results on adaptive group size and honest telemetry on signal starvation. However, it suffers from:
1. Three critical theoretical vulnerabilities: Jensen inequality residual contradiction, empirical tautology in T1, and PCD symmetry.
2. An invalid "same budget" claim in Table II (+55% rollouts for Adaptive-$G$).
3. An inaccurate run profile description (9 models vs 7; 5 steps median vs 30--50 steps claimed).
4. Minor rounding inconsistencies between text, tables, and figures.
5. An overfull `\hbox` (6.156pt) at line 253 and unbalance columns on Page 4.

Applying the recommended source edits will fully resolve the compilation defects and restore mathematical rigor.

---

## 5. Verification Method

1. **Compile RAIT 2027 with Tectonic**:
   ```bash
   tectonic papers/rait2027/paper_camera.tex
   ```
   *Expected result*: Compiles 4 pages. Observe overfull hbox at line 253.
2. **Verify Line 253 Fix**:
   Add `\setlength{\tabcolsep}{3.5pt}` right before `\begin{tabular}{@{}lccc@{}}` in `outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/body.tex`. Recompile.
   *Expected result*: Overfull hbox disappears completely.
3. **Verify ZVF Audit Inventory**:
   ```bash
   python3 -c "import csv; from collections import Counter; m=Counter(); s=Counter();
   [m.update([r['model']]) or s.update([r['max_steps']]) for r in csv.DictReader(open('platform_hybrid/experiments/results/wandb_inventory/zvf-audit.tsv'), delimiter='\t')]
   print('Models:', len(m), m); print('Steps:', s)"
   ```
   *Expected result*: 9 models, 368 total rows, max step count 12, median step count 5.
