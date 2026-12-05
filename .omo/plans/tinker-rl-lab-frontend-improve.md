# Ultrawork Notepad — Tinker RL Lab Frontend Test & Improvement (mass-ulw)
Started: 2026-10-17T11:42:52.363Z
RUN_TMP: /var/folders/yp/3vqv_j_967l8r6rmn_60jf740000gn/T/ulw-run-oDUhn2
NOTE_PATH: /var/folders/yp/3vqv_j_967l8r6rmn_60jf740000gn/T/ulw-20261017113829.-r3vk8d.md
PLAN_PATH: /Users/arvind/Developer/tinker-rl-lab/.omo/plans/tinker-rl-lab-frontend-improve.md

## Skills Surveyed & Selected
- `mass-ulw` (+ `references/planning.md`): Required by user prompt ("mass ulw") to drive each phase's dependency-ordered child waves through the workflow SDK.
- `bun-1-4`: Required for JS eval kernel execution with Bun builtins.
- `frontend` (+ `design/README.md`, `design/redesign-skill.md`, `design/design-system-architecture.md`, `design/layout-skill.md`, `perfection/README.md`): Required for Design System Gate (`DESIGN.md`), layout mechanics, anti-slop compliance, and UI polish.
- `impeccable` (+ `reference/craft-floor.md`): Required for Operate/Read mode craft floor, browser surface theming, and anti-pattern elimination.
- `visual-qa`: Required for 390px/1440px light/dark capture matrix across all 8 views and dual-oracle (Pass A + Pass B) verification.
- `browser`: Required for real-browser verification and screenshot capture.

## Tier Triage
- **Tier**: HEAVY
- **Justification**: Cross-cutting frontend upgrade across `submission/demo/web/` (codifying `DESIGN.md`, upgrading shell + CSS + all 8 views + rebuilding single-file production bundle + expanding Playwright test suite + dual-oracle Visual QA).

## Delegation Topology (mass-ulw)
- **Phase 1 Run (`tinkerrl-fe-discovery`)**: 4 parallel `quick` audit nodes (`audit-shell-css`, `audit-views-1to4`, `audit-views-5to8`, `audit-tests-build`) -> 1 `quick` synthesis node (`synthesize-discovery`).
- **Phase 2 Run (`tinkerrl-fe-implement`)**: 4 parallel producer nodes with strictly disjoint write scopes:
  1. `write-design-md` (`writing`): writes `submission/demo/web/DESIGN.md`.
  2. `upgrade-shell-and-styles` (`visual-engineering`): edits `index.html`, `src/App.jsx`, `src/styles.css`.
  3. `upgrade-views-core` (`visual-engineering`): edits `src/views/Overview.jsx`, `src/views/AdvantageLab.jsx`, `src/views/Zvf.jsx`, `src/views/SameStack.jsx`.
  4. `upgrade-views-evidence` (`visual-engineering`): edits `src/views/RealAnswers.jsx`, `src/views/StackDiff.jsx`, `src/views/Audit.jsx`, `src/views/Viva.jsx`.
  -> 1 dependent verification node `build-and-verify` (`unspecified-low`, dependsOn all 4 producers): runs `npm run build`, updates `tests/test_demo.py`, runs `npm test`.
- **Phase 3 (Visual QA & Cleanup)**: Capture fresh 390px/1440px light/dark screenshots across all 8 views + interactive states, run dual-oracle Visual QA Pass A & Pass B in parallel, resolve any findings, and clean up `$RUN_TMP` and temporary plan/QA artifacts.

## Plan (exhaustively detailed)
1. Run Phase 1 mass-ulw discovery DAG (`tinkerrl-fe-discovery`) and inspect synthesized report.
2. Run Phase 2 mass-ulw implementation & verification DAG (`tinkerrl-fe-implement`) across the 4 disjoint write scopes + build/test verification node.
3. Capture full 8-view × {390px, 1440px} × {light, dark} + scrolled-end + interactive state screenshot matrix.
4. Dispatch Visual QA Pass A and Pass B read-only oracle subagents in parallel; fix any findings and re-verify if needed.
5. Tear down all QA resources and `$RUN_TMP`, verify with read-back receipt.

## Success criteria + QA scenarios
- **Criterion 1**: `node tests/grade_all.mjs` (71,226 completions, 0 disagreements) and `python3 tests/test_demo.py` (all 32 baseline + new UI/accessibility/interaction checks) pass with exit code 0.
- **Criterion 2**: `submission/demo/web/DESIGN.md` exists with all 8 sections; zero `.callout` >1px colored `border-left`; overflow-safe `.grid2`/`.grid3`; mobile coins wrap cleanly for G=2,4,8,16; touch targets >=44px on mobile.
- **Criterion 3**: Dual-oracle Visual QA Pass A & Pass B return PASS on fresh 390px and 1440px light/dark captures of all 8 views.
- **Criterion 4**: `$RUN_TMP` and temporary QA artifacts removed and verified absent via `test ! -e`.

## Now
Run Phase 1 mass-ulw discovery DAG (`tinkerrl-fe-discovery`)

## Todo
- [ ] Run Phase 1 mass-ulw discovery DAG (`tinkerrl-fe-discovery`)
- [ ] Run Phase 2 mass-ulw implementation DAG (`tinkerrl-fe-implement`)
- [ ] Capture 8-view visual QA matrix and run dual-oracle review
- [ ] Clean up RUN_TMP and temporary QA artifacts with receipt

## Findings
- Repo located at `/Users/arvind/Developer/tinker-rl-lab` (real path `/Users/arvind/Developer/agentic_repos/tinker-rl-lab`).
- Frontend app is in `submission/demo/web/` (added in commit `baaeae72f`).
- Baseline `node tests/grade_all.mjs` (71,226 completions, 0 disagreements) and `python3 tests/test_demo.py` (32/32 checks) pass.
- Baseline DOM audit found:
  - `nav.tabs .wrap` overflows horizontally by 22-110px at 1440px desktop and 752px at 390px mobile with no scroll continuation cue.
  - Touch targets are <44px across all 8 views (buttons 27-34px high, summary 20px high, selects 42px high, table rows 37px high).
  - `AdvantageLab.jsx:53` sets inline `gridTemplateColumns: repeat(Math.min(G, 8), minmax(0, 64px))` which overrides `@media (max-width: 520px)` and squishes coins to ~33px on 390px screens.
  - `styles.css:9-19` defines `:root[data-theme="dark"]` and `:root:not([data-theme="light"])`, but `App.jsx` has no theme switcher control.
  - `styles.css:54` uses `border-left: 4px solid var(--warn)` on `.callout`.
  - No `DESIGN.md` exists in `submission/demo/web/`.

## Learnings
- `tests/test_demo.py` checks specific DOM selectors and text strings (e.g. `.finding dl.stat dt`, `.finding dl.stat dd`, `Mean difference`, `95% t interval`, `TOST p, margin ±0.02`, `Exact sign-flip p`, `.pill` with `re-graded`, `#probe-text`, `#probe-gold`, `.panel` with `Try the grader`, `All correct` button, `.callout` with `zero-variance group`, and keys `ArrowRight`, `8`, `p`). All improvements MUST preserve these exact selectors and texts so every existing check remains green!
