**Segment scope**: Review of theoretical derivations, reproducibility audit protocols, and flagship manuscripts: P10 ZVF formal theory (`zvf-program/theory/paper_P10_zvf_theory.tex`), P11 reproducibility audit protocol (`zvf-program/audit/paper_P11_reproducibility_audit.tex`), Flagship main manuscript (`zvf-program/flagship/paper/main.tex` / `paper/main.tex`), TMLR submission variant (`zvf-program/flagship/paper/tmlr_submission/main.tex` / `paper/tmlr/main.tex`), Next submission roadmap (`zvf-program/next-submission/paper/main.tex` / `paper/next_submission/main.tex`), and Spectral entropy paper (`zvf-program/flagship/paper/spectral_entropy_paper.tex` / `papers/spectral_entropy_grpo/spectral_entropy_paper.tex`).

# Potential Mistakes and Improvements

### 1. [Critical] Fatal XeTeX / Tectonic Compilation Failure Due to Unguarded pdfTeX Primitives
- **Location**:
  - `zvf-program/flagship/paper/main.tex`: lines 3--5
  - `zvf-program/flagship/paper/tmlr_submission/main.tex`: lines 3--5
  - `zvf-program/flagship/paper/spectral_entropy_paper_kdense_revision.tex`: lines 3--5 (invoked by `spectral_entropy_paper.tex`: line 3)
  - `zvf-program/flagship/paper/spectral_entropy_paper.tex`: lines 6--8 (in historical body)
- **Observation**:
  Compiling these files with `/opt/homebrew/bin/tectonic -X compile <file>.tex --keep-logs --keep-intermediates --untrusted` terminates with return code 1 and fatal error:
  ```text
  ! Undefined control sequence.
  l.3 \pdfsuppressptexinfo
                          =-1
  error: the XeTeX engine had an unrecoverable error
  ```
- **Analysis**:
  The primitives `\pdfsuppressptexinfo`, `\pdfinfoomitdate`, and `\pdftrailerid` belong specifically to pdfTeX. The Tectonic compiler uses the XeTeX engine. XeTeX does not define these primitives without conditional guards.
- **Remedy**:
  Wrap all pdfTeX primitive assignments in conditional guards across all affected files:
  ```latex
  \ifdefined\pdfsuppressptexinfo
    \pdfsuppressptexinfo=-1
  \fi
  \ifdefined\pdfinfoomitdate
    \pdfinfoomitdate=1
  \fi
  \ifdefined\pdftrailerid
    \pdftrailerid{}
  \fi
  ```
  Verification confirms that applying this guard allows `main.tex`, `tmlr_submission/main.tex`, and `spectral_entropy_paper_kdense_revision.tex` to compile cleanly to PDF with exit code 0.

---

### 2. [Critical] Broken Symlinks and Missing Dependent Files in Canonical Symlink Build Paths
- **Location**:
  - `paper/references.bib` (symlinked to non-existent `../zvf-program/flagship/paper/references.bib`)
  - `papers/spectral_entropy_grpo/references.bib` (symlinked to non-existent `/Users/arvind/Developer/agentic_repos/tinker-rl-lab/zvf-program/flagship/paper/references.bib`)
  - `papers/spectral_entropy_grpo/spectral_entropy_paper.tex`: line 3
- **Observation**:
  Running Tectonic from `papers/spectral_entropy_grpo/` fails immediately:
  ```text
  ! LaTeX Error: File `spectral_entropy_paper_kdense_revision.tex' not found.
  l.3 \input{spectral_entropy_paper_kdense_revision.tex}
  ```
  Furthermore, `paper/references.bib` and `papers/spectral_entropy_grpo/references.bib` point to `zvf-program/flagship/paper/references.bib`. That file does not exist. The actual bibliography file is `flagship.bib`.
- **Analysis**:
  `spectral_entropy_paper.tex` forwards compilation to `spectral_entropy_paper_kdense_revision.tex`. In `papers/spectral_entropy_grpo/`, no symlink exists for `spectral_entropy_paper_kdense_revision.tex`. Also, `flagship.bib` is missing from both directories. Compiling `paper/main.tex` or `papers/spectral_entropy_grpo/spectral_entropy_paper.tex` from their respective symlinked directories fails.
- **Remedy**:
  1. Add a symlink in `papers/spectral_entropy_grpo/` pointing to `zvf-program/flagship/paper/spectral_entropy_paper_kdense_revision.tex`.
  2. In `paper/` and `papers/spectral_entropy_grpo/`, replace broken symlinks `references.bib` with valid symlinks pointing to `flagship.bib`. Alternatively, create symlinks named `flagship.bib` in those directories.

---

### 3. [Major] Statistical Methodology Contradiction: Normal Approximation vs. Exact Noncentral-$t$ Power
- **Location**:
  - `zvf-program/flagship/paper/spectral_entropy_paper_kdense_revision.tex`: line 429, Eq. (429)
  - Contrast with `zvf-program/audit/paper_P11_reproducibility_audit.tex`: lines 330--338
  - Contrast with `zvf-program/next-submission/paper/main.tex`: lines 186--190, 200 (Amendment A003)
- **Observation**:
  `spectral_entropy_paper_kdense_revision.tex` specifies sample size expansion using an asymptotic normal approximation:
  \begin{equation*}
  n \ge \frac{(z_{1-\alpha/2} + z_{1-\beta})^2 s_d^2}{\delta^2} + 2
  \end{equation*}
  It asserts that with five paired seeds, $\alpha=0.05$, and $80\%$ power, one can detect effects of size $1.62 s_d$.
  Conversely, P11 explicitly repudiates the large-sample normal approximation:
  "The first aggregator used the large-sample normal critical value for MDE... Those choices were unsafe at eight seeds. The corrected aggregator evaluates exact noncentral-$t$ power... This correction changes DAPO from DISAPPEARS to INCONCLUSIVE."
  Next-submission Amendment A003 also mandates exact noncentral-$t$ power and rejects normal approximations.
- **Analysis**:
  At small degrees of freedom ($df=4$ for $n=5$), the Student-$t$ distribution has heavy tails ($t_{0.025, 4} = 2.776$ vs. $z_{0.025} = 1.960$). Normal approximations underestimate required sample sizes. Retaining the normal approximation formula in the spectral entropy manuscript contradicts the program-wide statistical standard established in P11 and Next-Submission.
- **Remedy**:
  Update Eq. (429) in `spectral_entropy_paper_kdense_revision.tex` to specify exact noncentral-$t$ power matching `zvf-program/audit/aggregate_audit.py` and Next-Submission Amendment A003.

---

### 4. [Major] Unreconciled Mechanistic Discrepancy in AERO Specification Across Manuscripts
- **Location**:
  - `zvf-program/flagship/paper/main.tex`: lines 237--245, Eq. (240--244), Table 5 (line 787)
  - `zvf-program/audit/paper_P11_reproducibility_audit.tex`: lines 219--221, 450--453
- **Observation**:
  In Flagship `main.tex`, AERO is specified and tested as an advantage-reshaping rule on homogeneous groups:
  \begin{equation*}
  A_i = \frac{R_i - \tilde p_g}{\sqrt{\tilde p_g(1-\tilde p_g)}}, \quad \tilde p_g = \frac{k_g+1}{n_g+2} \quad \text{when } s_g \le 10^{-8}
  \end{equation*}
  In P11, AERO is instead evaluated as a dynamic rollout allocation policy:
  "AERO: adaptive rollout allocation, selective rejection, and posterior-guided avoidance of zero-advantage groups" with a "frozen three-initial-plus-one-rescue design generates 12--16 real rollouts per step."
- **Analysis**:
  The Flagship manuscript models AERO as scalar advantage modification. P11 evaluates AERO as an adaptive multi-rollout sampling controller. The papers do not clarify whether AERO combines both mechanisms or whether P11 evaluated only dynamic allocation without advantage reshaping.
- **Remedy**:
  Explicitly harmonize the AERO description across both manuscripts. State clearly in P11 whether the executed single-stack hook incorporates the Beta-smoothed advantage modification from Flagship Eq. (240) in addition to the 3+1 dynamic rollout schedule.

---

### 5. [Major] Critical Boundary Omissions in TMLR Submission Manuscript
- **Location**:
  - `zvf-program/flagship/paper/tmlr_submission/main.tex`: lines 632--658
  - Contrast with `zvf-program/flagship/paper/main.tex`: lines 638--658
- **Observation**:
  In `main.tex`, Section 6 (Discussion) contains two essential boundary paragraphs:
  1. `\paragraph{Contribution and verification boundary.}`
  2. `\paragraph{Prospective controller comparison (not executed here).}`
  Both paragraphs are completely missing from `tmlr_submission/main.tex`.
- **Analysis**:
  The missing paragraphs define the core scope boundary. They state that the study does not claim controller utility and that negative feasibility is not a causal negative result. Without these paragraphs, the TMLR manuscript leaves readers without explicit guidance regarding the unexecuted prospective controller comparison.
- **Remedy**:
  Restore the two scoping paragraphs in `zvf-program/flagship/paper/tmlr_submission/main.tex` with appropriate anonymized phrasing.

---

### 6. [Major] Semantic Ambiguity of Baseline GRPO Stack in Next-Submission Manuscript
- **Location**:
  - `zvf-program/next-submission/paper/main.tex`: lines 110--125
  - Contrast with Flagship `main.tex`: lines 262--274, 587--598
- **Observation**:
  `next-submission/paper/main.tex` states:
  "Both arms train Qwen3-8B with a pinned open canonical GRPO stack built on TRL... on the same objective, with no modification."
  However, Flagship `main.tex` proved that native TRL (`native_trl`) differs materially from the canonical reference (`intended_full`) across 4 objective cases. In native TRL, rewards are standardized across all 8 rows before row filtering, using an additive $\epsilon = 10^{-4}$ and global token reduction. In contrast, `intended_full` standardizes only active rows with no additive $\epsilon$ and averages completion means.
- **Analysis**:
  The next-submission manuscript does not specify whether its baseline uses `native_trl` or `intended_full`. Because Flagship demonstrated that this choice alters gradient alignment on active subsets, leaving this unstated threatens single-stack reproducibility.
- **Remedy**:
  Clarify in `next-submission/paper/main.tex` Section 3.1 whether the pinned TRL runner incorporates the `intended_full` active-row standardization or native TRL standardization. Bind the configuration to the corresponding S1 hash.

---

### 7. [Major] Theoretical Tension Between P10 Theorem 3 and Controller Escalation Rules
- **Location**:
  - `zvf-program/theory/paper_P10_zvf_theory.tex`: lines 519--537 (Theorem 3), lines 602--609 (Section 5, Step 3)
- **Observation**:
  Theorem 3 proves that under the signal-per-rollout proxy $J(G) = \frac{1-h_G(p)}{G}p(1-p)$, the optimal group size is universally $G^\star \in \{2, 3\}$ for all priors $\phi$. Thus, increasing $G$ strictly decreases expected signal per generated rollout.
  However, Section 5 prescribes: "raise $G$ when the current $G$'s budget-failure probability exceeds $\delta$."
- **Analysis**:
  Raising $G$ decreases group-level ZVF ($p^G + (1-p)^G$), making individual groups more likely to contain reward contrast. However, each group costs $G$ rollouts.
  Analytical evaluation of $N(G) = G \lceil \frac{\ln(1/\delta)}{-\ln \ZVF} \rceil$ reveals that for small success probability $p \le 0.05$, total rollouts to observe a contrast remain constant or increase as $G$ increases (e.g. at $p=0.01, \delta=0.05$, $N=300$ for $G \in \{2, 3, 4\}$ and $N=304$ for $G=8, 16$).
  Raising $G$ reduces group count but does not reduce required rollout tokens. The manuscript should state clearly that escalating $G$ trades token efficiency for per-step batch reliability.
- **Remedy**:
  Add an explicit note in P10 Section 5 clarifying that escalating $G$ does not increase signal-per-rollout efficiency $J(G)$, but rather reduces the probability of a zero-update optimizer step under a constrained batch count $m$.

---

# Minor Corrections and Typos

### 1. [Minor] BibTeX Formatting Warning in P11
- **File**: `zvf-program/audit/paper_P11_reproducibility_audit.tex` (via `platform_hybrid/paper/references.bib`)
- **Observation**: BibTeX emits warning: `Warning--can't use both volume and number fields in henderson2018deep`.
- **Remedy**: Remove either the volume or number field from entry `henderson2018deep` in `platform_hybrid/paper/references.bib`.

### 2. [Minor] Overfull and Underfull Hboxes Across Manuscripts
- **Files**:
  - `zvf-program/theory/paper_P10_zvf_theory.tex`: line 319 (overfull hbox 3.95pt), line 345 (overfull hbox 1.65pt), line 629 (overfull hbox 7.81pt).
  - `zvf-program/next-submission/paper/main.tex`: line 310 (overfull hbox 13.62pt), Table 1 lines 87--96 (multiple underfull hboxes with badness 10000).
- **Remedy**: Adjust line breaks with `\sloppy`, `\raggedright`, or microtype adjustments. In `next-submission` Table 1, replace fixed column widths with `X` columns in `tabularx`.

### 3. [Minor] Macro and Notation Variance Across Manuscripts
- **Observation**:
  - P10 uses $\ZVF$ (`\newcommand{\ZVF}{\ensuremath{\mathrm{ZVF}}}`) and $h_K(p) = p^K + (1-p)^K$.
  - P11 uses $\zvf$ (`\textsc{Zvf}`) and $\gu$ (`\textsc{Gu}`).
  - Flagship `main.tex` uses $\zvf$ (`\textsc{ZVF}`) and $f_G(p) = p^G + (1-p)^G$.
  - Next-submission uses raw text `ZVF` and `GU`.
- **Remedy**: Standardize macro naming across the program's LaTeX shared style sheet.

### 4. [Minor] Missing Trailing Bracket in Clopper-Pearson Corollary Notation
- **File**: `zvf-program/theory/paper_P10_zvf_theory.tex`: line 454
- **Observation**: Formula split across lines:
  ```latex
  \Prob_{\theta_K}\!\left\{N(\theta_K)\ge
  N\big(L_\alpha(X;m)\big)\right\}\ge1-\alpha.
  ```
  While parsed correctly by TeX, ensure delimiter scaling matches across linebreak.

---

# 5-Component Handoff Report

### 1. Observation
- Built 6 manuscripts using `/opt/homebrew/bin/tectonic -X compile <file>.tex --keep-logs --keep-intermediates --untrusted`.
- P10 (`paper_P10_zvf_theory.tex`), P11 (`paper_P11_reproducibility_audit.tex`), and Next-Submission (`main.tex`) compiled cleanly with return code 0.
- Flagship `main.tex`, Flagship `tmlr_submission/main.tex`, and `spectral_entropy_paper.tex` failed with return code 1:
  `! Undefined control sequence. l.3 \pdfsuppressptexinfo=-1`.
- In `papers/spectral_entropy_grpo/`, compilation aborted with:
  `! LaTeX Error: File 'spectral_entropy_paper_kdense_revision.tex' not found.`
- In `paper/` and `papers/spectral_entropy_grpo/`, symlinks `references.bib` pointed to non-existent targets.
- Inspected all proofs, lemmas, and derivations in P10 (T1, T2, T3), Flagship (Props 1, 2, 3), and Spectral Entropy (Parseval, Givens isometry, floor bound). All core identities are algebraically exact.
- Verified exact numerical witness in Flagship Appendix B: $q=0.1, m=8, c=0.02, B=1 \implies \Delta=0.40953279, \text{minimax regret}=0.115050876$.
- Identified discrepancies in power calculation (Eq. 429 in spectral entropy vs P11/A003 exact noncentral-$t$), AERO definition (Flagship advantage reshaping vs P11 rollout allocation), and scoping text deletion in TMLR.

### 2. Logic Chain
1. Tectonic runs XeTeX. XeTeX rejects pdfTeX-only primitives when unguarded, causing immediate build failure for three manuscripts.
2. The symlinked directories omit dependent TeX inputs and reference incorrect BibTeX filenames, causing clean-checkout builds to fail.
3. The program previously corrected P11 and Next-Submission from normal approximations to exact noncentral-$t$ calculations because $n \le 8$ is susceptible to type-I and type-II error inflation. Eq. (429) in `spectral_entropy_paper_kdense_revision.tex` was not updated to reflect this correction.
4. Flagship S1 testing evaluates an advantage-level equation for AERO, whereas P11 tests a sampler hook with dynamic rollout allocation. Without explicit reconciliation, readers encounter conflicting definitions of AERO.
5. In P10, Theorem 3's universal optimum $G^\star \in \{2, 3\}$ demonstrates that increasing $G$ decreases signal-per-rollout. Reconciling this with Section 5's escalation policy requires stating that escalating $G$ buys step reliability, not rollout efficiency.

### 3. Caveats
- No model weights were retrained during this document review.
- Telemetry numbers in P10, P11, and Flagship were verified against checked-in JSON artifacts and Python verification scripts; raw GPU backward passes were not re-executed.

### 4. Conclusion
The theoretical proofs across the manuscripts are mathematically sound and verifiable. However, the manuscripts have critical TeX engine portability defects (`\pdfsuppressptexinfo`), broken symlinks in top-level directories, and cross-manuscript inconsistencies in statistical power methodology, AERO algorithmic definitions, and scope boundaries. Addressing these issues will make the repository fully reproducible and publication-ready.

### 5. Verification Method
1. Compile P10:
   `cd zvf-program/theory && /opt/homebrew/bin/tectonic -X compile paper_P10_zvf_theory.tex --keep-logs --keep-intermediates --untrusted`
2. Compile P11:
   `cd zvf-program/audit && /opt/homebrew/bin/tectonic -X compile paper_P11_reproducibility_audit.tex --keep-logs --keep-intermediates --untrusted`
3. Compile Next-Submission:
   `cd zvf-program/next-submission/paper && /opt/homebrew/bin/tectonic -X compile main.tex --keep-logs --keep-intermediates --untrusted`
4. Verify compilation failure and guard fix for Flagship:
   `cd zvf-program/flagship/paper && /opt/homebrew/bin/tectonic -X compile main.tex --keep-logs --keep-intermediates --untrusted`
5. Verify broken symlinks:
   `ls -la paper/references.bib papers/spectral_entropy_grpo/references.bib`
