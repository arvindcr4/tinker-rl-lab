# Document Analysis Partition

input_format: latex
text_map_path: /Users/arvind/Developer/agentic_repos/tinker-rl-lab/.agents/teamwork/teamwork_preview_document_orch/DOCUMENT_TEXT_MAP.md
total_sections: 1305

## Segment 1: platform_hybrid_core
- name: platform_hybrid_core
- category: Methodology
- section_ranges:
  - "platform_hybrid/paper/paper_P1_scaling.tex"
  - "platform_hybrid/paper/paper_P1_identifiability_note.tex"
  - "platform_hybrid/paper/paper_P2_zvf.tex"
  - "platform_hybrid/paper/paper_P2_zvf_falsification_note.tex"
  - "platform_hybrid/paper/paper_P3_group_size.tex"
  - "platform_hybrid/paper/paper_P4_length_bias.tex"
- context_instruction: >
    Review the foundational hybrid platform papers (P1 scaling laws, P1 identifiability note,
    P2 Zero Variance Fraction / ZVF, P2 falsification note, P3 group size sensitivity, and P4 length bias).
    Evaluate mathematical formulations, empirical claims regarding GRPO vs PPO stability,
    statistical significance of variance metrics, denominator hygiene, citation accuracy,
    and compilation cleanliness under tectonic. Directly verify source integrity and identify any overclaims.

## Segment 2: platform_hybrid_artifacts_position
- name: platform_hybrid_artifacts_position
- category: Experiments
- section_ranges:
  - "platform_hybrid/paper/paper_P5_minreport.tex"
  - "platform_hybrid/paper/paper_P6_registry.tex"
  - "platform_hybrid/paper/paper_P6_submission.tex"
  - "platform_hybrid/paper/paper_P7_zvf_controller.tex"
  - "platform_hybrid/paper/neurips_2026_variants/paper_P8_workshop.tex"
  - "platform_hybrid/paper/neurips_2026_variants/paper_P9_dnb.tex"
  - "platform_hybrid/paper/unified_signal_starvation/paper_P12_signal_starvation.tex"
- context_instruction: >
    Review platform position and artifact manuscripts: P5 minimum reporting guidelines,
    P6 GRPO algorithm registry and submission versions, P7 ZVF controller mechanics,
    P8 workshop artifact, P9 DNB position paper, and P12 unified signal starvation.
    Check registry completeness, experimental claims, controller convergence properties,
    and reproducibility documentation. Ensure clean LaTeX compilation with zero unresolved citations.

## Segment 3: zvf_program_flagship_theory
- name: zvf_program_flagship_theory
- category: Theory / Math
- section_ranges:
  - "zvf-program/theory/paper_P10_zvf_theory.tex"
  - "zvf-program/audit/paper_P11_reproducibility_audit.tex"
  - "paper/main.tex"
  - "paper/tmlr/main.tex"
  - "paper/next_submission/main.tex"
  - "papers/spectral_entropy_grpo/spectral_entropy_paper.tex"
- context_instruction: >
    Review theoretical derivations and flagship manuscripts: P10 ZVF formal theory,
    P11 reproducibility audit protocol, Flagship main manuscript, TMLR submission variant,
    next submission roadmap, and spectral entropy GRPO paper.
    Scrutinize mathematical proofs, lemma chains, bounds, spectral entropy equations,
    and TeX syntax (e.g. XeTeX/Tectonic compatibility such as pdfsuppressptexinfo guards).

## Segment 4: conference_camera_ready
- name: conference_camera_ready
- category: Results & Discussion
- section_ranges:
  - "papers/icicc2027/paper_camera.tex"
  - "papers/rait2027/paper_camera.tex"
  - "papers/acl_arr_oct2026/paper_camera.tex"
  - "papers/pes_ieee_attribution/ArvindCR_GRPO_Attribution_IEEE.tex"
- context_instruction: >
    Review external conference camera-ready manuscripts: ICICC 2027 camera ready,
    RAIT 2027 camera ready, ACL ARR October 2026 submission, and IEEE Attribution paper.
    Verify claim-to-artifact alignment, exact arithmetic verification, table formatting,
    underfull/overfull box hygiene, bibliography formatting (IEEEtran / splncs04 / acl_natbib),
    and adherence to the respective conference layout contracts.

## Segment 5: historical_and_academic_reports
- name: historical_and_academic_reports
- category: Background & Context
- section_ranges:
  - "platform_tinker/reports/esa_phase1/Phase1_Project_Report_ZVF.tex"
  - "platform_hybrid/sem 3 work/group6-original-report.tex"
  - "platform_hybrid/sem 3 work/main-track-paper.tex"
  - "platform_hybrid/sem 4 work/P8-fraud.tex"
- context_instruction: >
    Review historical milestones and academic defense reports: ESA Phase 1 project report,
    Semester 3 Group 6 report, Semester 3 NeurIPS main track manuscript, and Semester 4 P8 fraud paper.
    Examine lineage of claims, attribution of student vs project contributions, historical
    consistency, and correct reference linkages across research phases.

## Segment 6: capstone_mtech_thesis
- name: capstone_mtech_thesis
- category: Argument & Analysis
- section_ranges:
  - "reports/project_finish_2026-10-11/thesis/thesis_master.tex"
  - "reports/project_finish_2026-10-11/thesis/"
  - "reports/public_revision_2026-10-03/C1_Research_Addendum_2026-10-03_PUBLIC.md"
- context_instruction: >
    Review the full 86,000+ word M.Tech Capstone Thesis and C1 research addendum.
    Verify structural coherence, figure compilation (all 24 TikZ/PGF figures),
    table formatting, page bounds (check_pdf.py), byte-locked provisional block integrity,
    evidence map accuracy, and end-to-end portable build execution (build_portable.sh).
