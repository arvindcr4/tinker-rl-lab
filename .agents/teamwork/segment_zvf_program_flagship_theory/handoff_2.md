**Segment scope**: Review of Segment 3 manuscripts (zvf_program_flagship_theory): P10 ZVF formal theory, P11 reproducibility audit protocol, Flagship main manuscript, TMLR submission variant, next submission roadmap, and spectral entropy paper.

# Potential Mistakes and Improvements

- **[Critical]** **P11 Audit Aggregator Rejects All 40 Frozen Units Due to Schema Validation Mismatch**
  - **File & Line**: `zvf-program/audit/paper_P11_reproducibility_audit.tex` (lines 60, 181--186, 368--384, 593--598); `zvf-program/audit/aggregate_audit.py` (lines 281--300); `zvf-program/audit/audit_evidence_contract.py` (lines 13--23, 65--96); `zvf-program/audit/STATISTICAL_REANALYSIS.md` (lines 40--47).
  - **Reproducibility Discrepancy**:
    The manuscript asserts that all 40 confirmatory units passed all fail-closed gates (lines 60, 181, 593), and that the aggregator reports `COMPLETE` with four fail-closed paired verdicts (line 382). In `STATISTICAL_REANALYSIS.md`, the authors instruct evaluators to run:
    ```bash
    python3 zvf-program/audit/aggregate_audit.py \
      --input-dir zvf-program/audit/results/full \
      --output zvf-program/audit/results/audit.json \
      --tex-output zvf-program/audit/results/audit_results.tex
    ```
    When this command executes against the repository artifacts, it exits with return code 2. The aggregator emits status `"PREREGISTERED-NOT-RUN"`, records `0` validated units, and lists all 40 units as missing with errors such as:
    `manifest run_config task differs from registered execution contract`
    `manifest run_config batch_prompts differs from registered execution contract`
    `manifest run_config arm mismatch`
    `manifest run_config seed mismatch`.
  - **Root Cause**:
    In commit `d6664175`, `audit_evidence_contract.py` added strict dictionary validation requiring `manifest["run_config"]` to contain keys `"task": "GSM8K"`, `"batch_prompts": 4`, `"arm"`, and `"seed"`. However, the 40 frozen execution manifests in `zvf-program/audit/results/full/manifests/*.json` use `"dataset": "openai/gsm8k"` instead of `"task"`, omit `"batch_prompts"`, and store `"arm"` and `"seed"` inside `"audit_record"` rather than `"run_config"`.
  - **Recommended Fix**:
    Update `audit_evidence_contract.py` to inspect legacy and aliased manifest keys (e.g. check `manifest["run_config"].get("task") or manifest["run_config"].get("dataset")`, check `audit_record` for arm and seed if missing from `run_config`, or make `batch_prompts` optional if captured in trainer configurations). Verify that `aggregate_audit.py` reproduces `results/audit_results.tex` with exit code 0.

- **[Major]** **Unguarded `\pdfsuppressptexinfo` Halts Tectonic/XeTeX Compilation in Three Manuscripts**
  - **File & Line**:
    1. `zvf-program/flagship/paper/main.tex` (lines 3--5) / `paper/main.tex`
    2. `zvf-program/flagship/paper/tmlr_submission/main.tex` (lines 3--5) / `paper/tmlr/main.tex`
    3. `zvf-program/flagship/paper/spectral_entropy_paper_kdense_revision.tex` (lines 3--5) / `zvf-program/flagship/paper/spectral_entropy_paper.tex` (line 3 & line 6)
  - **Reproducibility Discrepancy**:
    Compiling these manuscripts with `/opt/homebrew/bin/tectonic -X compile <file>.tex --keep-logs --keep-intermediates --untrusted` fails immediately with exit code 1:
    `error: main.tex:3: Undefined control sequence`
    `l.3 \pdfsuppressptexinfo=-1`
  - **Root Cause**:
    `\pdfsuppressptexinfo`, `\pdfinfoomitdate`, and `\pdftrailerid` are pdfTeX engine primitives. They are undefined in XeTeX and Tectonic. Other manuscripts in the repository (e.g., `paper_P12_signal_starvation.tex` line 3, `paper_P9_dnb.tex` line 8) guard these commands.
  - **Recommended Fix**:
    Replace unguarded primitive assignments with conditional definitions across all affected files:
    ```tex
    \ifdefined\pdfsuppressptexinfo\pdfsuppressptexinfo=-1\fi
    \ifdefined\pdfinfoomitdate\pdfinfoomitdate=1\fi
    \ifdefined\pdftrailerid\pdftrailerid{}\fi
    ```

- **[Major]** **Disconnected Artifact and Code Paths in P10 Theory Paper**
  - **File & Line**: `zvf-program/theory/paper_P10_zvf_theory.tex` (lines 317--318, 627, 636, 717).
  - **Reproducibility Discrepancy**:
    P10 references non-existent relative file paths:
    - Line 317--318: `\texttt{experiments-next/results/t1\_ci\_coverage\_*.json}` and `\texttt{t1\_correlated\_fix\_*.json}`
    - Line 627: `\path{experiments-next/README.md}`
    - Line 636: `\texttt{experiments-next/results/*qwen3-8b\_train\_n512\_r32\_s42*.json}`
    - Line 717: `\texttt{tinker-runs/results/er2b\_*.json}`
    These paths fail to resolve from the repository root or from the manuscript directory.
  - **Root Cause**:
    The true paths are `zvf-program/experiments-next/results/`, `zvf-program/experiments-next/README.md`, and `platform_hybrid/experiments/tinker-runs/results/`.
  - **Recommended Fix**:
    Update path references in P10 to use repo-consistent paths (e.g., prefixing `zvf-program/` or `platform_hybrid/experiments/`).

- **[Major]** **Contradiction of "stdlib-only" Claim and Undeclared SciPy Dependency in Audit Suite**
  - **File & Line**: `zvf-program/audit/aggregate_audit.py` (lines 2--4, 171--210); `zvf-program/audit/paper_P11_reproducibility_audit.tex` (lines 330--338); `zvf-program/audit/requirements-analysis.txt`.
  - **Reproducibility Discrepancy**:
    `aggregate_audit.py` declares in its module docstring: "The program is deliberately stdlib-only." However, lines 171, 176, 183, 189, 194, and 207 import `scipy.integrate.quad`, `scipy.stats.chi`, `scipy.stats.t`, and `scipy.stats.nct`. In an environment without SciPy, both the script and `test_aggregate_audit.py` crash with `ModuleNotFoundError`.
  - **Root Cause**:
    The aggregator originally used adaptive Simpson integration, but post-correction added SciPy statistical distributions without updating the module docstring.
  - **Recommended Fix**:
    Update the docstring of `aggregate_audit.py` to state that it requires Python with SciPy (as specified in `requirements-analysis.txt`). Add a fallback or an explicit error message directing users to install `requirements-analysis.txt`.

- **[Major]** **Restricted Scope of Proposition 3 (Decision-Insufficiency) Relative to Dynamic Allocation Rules**
  - **File & Line**: `zvf-program/flagship/paper/main.tex` (lines 453--482); `zvf-program/flagship/paper/tmlr_submission/main.tex` (lines 442--471).
  - **Clarity / Validity Concern**:
    Proposition 3 models a static choice: either stop immediately or commit in advance to $m$ rollouts. This two-action abstraction proves decision-insufficiency for terminal reward outcomes in a stylized two-point setting. However, it does not analyze sequential stopping rules or dynamic probe expansion (such as the 2-to-8 rollout expansion studied in `next-submission`).
  - **Recommended Fix**:
    Clarify in Section 4.3 that Proposition 3 serves as an idealized decision-theoretic witness against naive static retry/stop heuristics, and explicitly connect it to the multi-stage sequential allocation rules analyzed in adjacent manuscripts.

- **[Major]** **Evaluator Replay Variance Exceeds Controlled Treatment Deltas**
  - **File & Line**: `zvf-program/audit/paper_P11_reproducibility_audit.tex` (lines 561--567).
  - **Empirical Audit Concern**:
    Line 564 discloses that replaying GRPO seed 11 shifted its held-out exact match from 0.646 to 0.650 (+0.004) due to parser classification differences across two rows. This replay drift (+0.004) is 4x larger than DAPO's controlled point difference (+0.00100).
  - **Recommended Fix**:
    Highlight in the abstract and results table of P11 that evaluator replay instability ($\pm 0.004$) establishes an empirical noise floor that prevents resolving effect sizes smaller than 0.005, reinforcing the `INCONCLUSIVE` verdict.

# Minor Corrections and Typos

- **[Minor]** **Duplicate Volume and Number Fields in BibTeX Entry**
  - **File & Line**: `zvf-program/audit/paper_P11_reproducibility_audit.blg` (line 6); `platform_hybrid/paper/references.bib`.
  - **Issue**: BibTeX generates a warning: `can't use both volume and number fields in henderson2018deep`.
  - **Recommended Fix**: Remove the redundant field in `references.bib`.

- **[Minor]** **Overfull and Underfull Boxes in Compilation**
  - **File & Line**:
    - `zvf-program/theory/paper_P10_zvf_theory.tex` (lines 319, 345, 629): Overfull `\hbox` up to 7.8pt in paragraph at lines 624--629.
    - `zvf-program/next-submission/paper/main.tex` (lines 87--96, 310): Overfull `\hbox` of 13.6pt at line 310 and repeated underfull `\hbox` warnings in Table 1.
  - **Recommended Fix**:
    Add `\sloppy` or adjust table column specifications (`p{...}` widths) in `next-submission/paper/main.tex` Table 1 to eliminate badness warnings.
