**Segment scope**: Segment 3 (zvf_program_flagship_theory): 6 manuscripts across formal theory (P10), reproducibility audit (P11), flagship main (NeurIPS 2026), TMLR submission, next-submission pre-results skeleton, and trajectory-spectral entropy GRPO.

# Potential Mistakes and Improvements

### 1. **[Critical]** Unconditional pdfTeX Primitives Crash XeTeX/Tectonic Compilation
- **File Paths & Line Numbers**:
  - `zvf-program/flagship/paper/main.tex`: lines 3--5
  - `zvf-program/flagship/paper/tmlr_submission/main.tex`: lines 3--5
  - `zvf-program/flagship/paper/spectral_entropy_paper_kdense_revision.tex`: lines 3--5
  - `zvf-program/flagship/paper/spectral_entropy_paper.tex`: lines 6--8
- **Error Log**:
  ```text
  Running TeX ...
  error: main.tex:3: Undefined control sequence
  Writing `main.log` (185 B)
  error: something bad happened inside XeTeX; its output follows:
  ===============================================================================
  (main.tex
  LaTeX2e <2021-11-15> patch level 1
  L3 programming layer <2022-02-24>
  ! Undefined control sequence.
  l.3 \pdfsuppressptexinfo
                          =-1
  No pages of output.
  Transcript written on main.log.
  ===============================================================================
  error: the XeTeX engine had an unrecoverable error
  ```
- **Description**:
  The commands `\pdfsuppressptexinfo=-1`, `\pdfinfoomitdate=1`, and `\pdftrailerid{}` are pdfTeX engine primitives. They are placed before `\documentclass` without an engine existence check. Tectonic uses XeTeX as its backend engine. XeTeX does not define these primitives. Compilation halts immediately with an unrecoverable syntax error on line 3.
- **Code Modification**:
  Wrap the pdfTeX metadata suppression block in an `\ifdefined` guard across all affected manuscripts:
  ```tex
  \ifdefined\pdfsuppressptexinfo
    \pdfsuppressptexinfo=-1
    \pdfinfoomitdate=1
    \pdftrailerid{}
  \fi
  ```

---

### 2. **[Critical]** Broken Symlinks and Missing Style Files in Symlink Mirrors `paper/` and `papers/spectral_entropy_grpo/`
- **File Paths & Line Numbers**:
  - `paper/main.tex`: line 12 (`\usepackage[preprint,nonatbib]{neurips_2026}`)
  - `paper/references.bib`: symlink target `../zvf-program/flagship/paper/references.bib`
  - `papers/spectral_entropy_grpo/spectral_entropy_paper.tex`: line 3 (`\input{spectral_entropy_paper_kdense_revision.tex}`)
  - `papers/spectral_entropy_grpo/references.bib`: symlink target `.../zvf-program/flagship/paper/references.bib`
- **Error Logs**:
  When executing `/opt/homebrew/bin/tectonic -X compile main.tex --keep-logs --keep-intermediates --untrusted` in `paper/`:
  ```text
  error: main.tex:12: ! LaTeX Error: File `neurips_2026.sty' not found.
  ```
  When executing `/opt/homebrew/bin/tectonic -X compile spectral_entropy_paper.tex --keep-logs --keep-intermediates --untrusted` in `papers/spectral_entropy_grpo/`:
  ```text
  error: spectral_entropy_paper.tex:3: ! LaTeX Error: File `spectral_entropy_paper_kdense_revision.tex' not found.
  ```
- **Description**:
  The project root contains symlink trees `paper/` and `papers/spectral_entropy_grpo/`.
  In `paper/`:
  1. `neurips_2026.sty` is missing. TeX cannot locate the style file.
  2. `paper/references.bib` points to `../zvf-program/flagship/paper/references.bib`, which does not exist (`flagship.bib` exists instead).
  3. `main.tex` calls `\bibliography{flagship}`, but `paper/flagship.bib` is missing.
  In `papers/spectral_entropy_grpo/`:
  1. `spectral_entropy_paper.tex` calls `\input{spectral_entropy_paper_kdense_revision.tex}`, but that file is not symlinked or present in `papers/spectral_entropy_grpo/`.
  2. `papers/spectral_entropy_grpo/references.bib` points to the nonexistent `zvf-program/flagship/paper/references.bib`.
- **Code Modification**:
  Fix symlinks and link missing dependencies:
  ```bash
  # In paper/:
  ln -s ../zvf-program/flagship/paper/neurips_2026.sty paper/neurips_2026.sty
  ln -s ../zvf-program/flagship/paper/flagship.bib paper/flagship.bib
  rm paper/references.bib
  ln -s ../zvf-program/flagship/paper/flagship.bib paper/references.bib

  # In papers/spectral_entropy_grpo/:
  ln -s /Users/arvind/Developer/agentic_repos/tinker-rl-lab/zvf-program/flagship/paper/spectral_entropy_paper_kdense_revision.tex \
       papers/spectral_entropy_grpo/spectral_entropy_paper_kdense_revision.tex
  ln -s /Users/arvind/Developer/agentic_repos/tinker-rl-lab/zvf-program/flagship/paper/neurips_2026.sty \
       papers/spectral_entropy_grpo/neurips_2026.sty
  ln -s /Users/arvind/Developer/agentic_repos/tinker-rl-lab/zvf-program/flagship/paper/flagship.bib \
       papers/spectral_entropy_grpo/flagship.bib
  rm papers/spectral_entropy_grpo/references.bib
  ln -s /Users/arvind/Developer/agentic_repos/tinker-rl-lab/zvf-program/flagship/paper/flagship.bib \
       papers/spectral_entropy_grpo/references.bib
  ```

---

### 3. **[Major]** Claim Verifier Checksum Failure in Flagship Audit Protocol
- **File Path & Line Number**:
  - `zvf-program/flagship/paper/verify_claims.py`: lines 248--249
- **Error Log**:
  ```text
  Traceback (most recent call last):
    File ".../zvf-program/flagship/paper/verify_claims.py", line 546, in <module>
      main()
    File ".../zvf-program/flagship/paper/verify_claims.py", line 534, in main
      "S1_RECEIPTS": verify_s1(root),
    File ".../zvf-program/flagship/paper/verify_claims.py", line 249, in verify_s1
      assert sha256(s1 / name) == expected_hash
  AssertionError
  ```
- **Description**:
  Manuscript `zvf-program/flagship/paper/main.tex` asserts in lines 147--152 and 714--728 that all empirical statements and receipt hashes are verified by `verify_claims.py`. However, running `verify_claims.py` fails on an `AssertionError` at line 249. The recorded hashes in `zvf-program/flagship/s1/results/implementation_freeze.json` for `receipt.py`, `reference.py`, and `test_receipts.py` do not match the current files in `zvf-program/flagship/s1/`:
  - `receipt.py`: got `cf640f04...`, expected `d2f03654...`
  - `reference.py`: got `3a484542...`, expected `52c7e6fb...`
  - `test_receipts.py`: got `efcd0954...`, expected `0edc00ab...`
  This invalidates the claim that `verify_claims.py` provides an auditable, passing end-to-end receipt verification.
- **Code Modification**:
  Recompute and reconcile the SHA-256 hashes in `zvf-program/flagship/s1/results/implementation_freeze.json` for the S1 source fixtures, or revert post-freeze edits in `zvf-program/flagship/s1/` so files match the frozen receipt hashes.

---

# Minor Corrections and Typos

### 1. **[Minor]** Overfull Hbox in P10 Theory Paper (Artifact Path)
- **File Path & Line Numbers**: `zvf-program/theory/paper_P10_zvf_theory.tex`: lines 317--319
- **Warning Log**: `warning: paper_P10_zvf_theory.tex:319: Overfull \hbox (3.95457pt too wide) in paragraph at lines 306--319`
- **Description**: The unhyphenated string `\texttt{experiments-next/results/t1\_ci\_coverage\_*.json}` exceeds the text boundary by 3.95pt.
- **Code Modification**: Use `\path` from `url`/`hyperref` or insert `\allowbreak`:
  ```tex
  Artifacts: \path{experiments-next/results/t1_ci_coverage_*.json},
  \path{t1_correlated_fix_*.json}.
  ```

---

### 2. **[Minor]** Overfull Hbox in P10 Theory Paper (Inline Path)
- **File Path & Line Numbers**: `zvf-program/theory/paper_P10_zvf_theory.tex`: lines 627--629
- **Warning Log**: `warning: paper_P10_zvf_theory.tex:629: Overfull \hbox (7.80998pt too wide) in paragraph at lines 624--629`
- **Description**: `\path{experiments-next/README.md}` at the end of the line extends 7.81pt into the right margin.
- **Code Modification**: Rephrase or adjust line breaking:
  ```tex
  under a pre-registered protocol (decision rules fixed before scoring;
  see \path{experiments-next/README.md}). The measurements test assumptions and
  ```

---

### 3. **[Minor]** Underfull Hbox Badness 10000 in P11 Reproducibility Audit Table
- **File Path & Line Numbers**: `zvf-program/audit/paper_P11_reproducibility_audit.tex`: lines 280--293
- **Warning Log**: `warning: paper_P11_reproducibility_audit.tex:286: Underfull \hbox (badness 10000) in paragraph at lines 284--286`
- **Description**: Narrow paragraph column `p{0.22\linewidth}` forces awkward full justification on single short words (`Disappears`, `Inconclusive`).
- **Code Modification**: Use `>{\raggedright\arraybackslash}` on the first column:
  ```tex
  \begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.22\linewidth}p{0.74\linewidth}@{}}
  ```

---

### 4. **[Minor]** Overfull Hbox in Next-Submission Skeleton `\todo` Macro
- **File Path & Line Numbers**: `zvf-program/next-submission/paper/main.tex`: lines 309--310
- **Warning Log**: `warning: main.tex:310: Overfull \hbox (13.61726pt too wide) in paragraph at lines 309--310`
- **Description**: `\todo{...}` produces an overfull box of 13.62pt due to long unhyphenated compound terms (`model/tokenizer/stack/objective` and `protocol\_sha256`) in bold text.
- **Code Modification**: Add `\allowbreak` or define `\todo` with `\sloppy`:
  ```tex
  \newcommand{\todo}[1]{\textcolor{red}{\textbf{\sloppy [TODO: #1]}}}
  ```

---

### 5. **[Minor]** Underfull Hboxes in Next-Submission Table 1
- **File Path & Line Numbers**: `zvf-program/next-submission/paper/main.tex`: lines 83--97
- **Warning Log**: `warning: main.tex:88: Underfull \hbox (badness 10000) in paragraph at lines 87--88`
- **Description**: Hard-coded fixed-width columns (`p{3.2cm}p{3.6cm}p{2.2cm}p{5.2cm}`) contain citations and justified prose causing excessive inter-word spacing.
- **Code Modification**: Use `ragged2e` package with `>{\RaggedRight}p{...}` or `tabularx` with `>{\raggedright\arraybackslash}X`.

---

### 6. **[Minor]** Underfull Hboxes in Flagship Main and TMLR Submission Appendix Tables
- **File Path & Line Numbers**:
  - `zvf-program/flagship/paper/main.tex`: line 790
  - `zvf-program/flagship/paper/tmlr_submission/main.tex`: line 767
  - `zvf-program/flagship/paper/spectral_entropy_paper_kdense_revision.tex`: line 492, 535
- **Warning Log**: `warning: main.tex:790: Underfull \hbox (badness 10000) in paragraph at lines 790--790`
- **Description**: In `\begin{tabularx}{\linewidth}{lXl}`, cell line wrapping in the flexible `X` column creates high badness underfull boxes.
- **Code Modification**: Specify `>{\raggedright\arraybackslash}X` to disable full justification in table descriptions.

---

# Verification Protocol & Reproduction Steps

To independently verify these findings:

1. **Verify Unconditional pdfTeX Primitive Failure**:
   ```bash
   cd /Users/arvind/Developer/agentic_repos/tinker-rl-lab/zvf-program/flagship/paper
   /opt/homebrew/bin/tectonic -X compile main.tex --keep-logs --keep-intermediates --untrusted
   ```
   *Expected Result*: Exits with code 1, `Undefined control sequence. l.3 \pdfsuppressptexinfo=-1`.

2. **Verify Engine Guard Resolution**:
   Apply the `\ifdefined\pdfsuppressptexinfo` guard to lines 3--5 of `zvf-program/flagship/paper/main.tex`.
   Re-run the command above.
   *Expected Result*: Exits with code 0, generates `main.pdf` (104 KiB).

3. **Verify Broken Symlink Failure in `paper/`**:
   ```bash
   cd /Users/arvind/Developer/agentic_repos/tinker-rl-lab/paper
   /opt/homebrew/bin/tectonic -X compile main.tex --keep-logs --keep-intermediates --untrusted
   ```
   *Expected Result*: Exits with code 1, `LaTeX Error: File 'neurips_2026.sty' not found.`

4. **Verify Claim Verification Checksum Failure**:
   ```bash
   cd /Users/arvind/Developer/agentic_repos/tinker-rl-lab/zvf-program/flagship/paper
   python3 verify_claims.py --repo-root ../../../
   ```
   *Expected Result*: Exits with code 1, `AssertionError` at line 249 in `verify_s1`.
