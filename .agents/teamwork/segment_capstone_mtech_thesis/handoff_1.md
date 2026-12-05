# Review Candidate 1: Capstone M.Tech Thesis & C1 Addendum (Theory & Math Rigor)

## Summary Assessment

This review evaluates the theoretical and mathematical rigor of the M.Tech Capstone Thesis (*Tinker RL Lab: Post-Training of Large Language Models*, revision dated 18 October 2026) and the accompanying C1 Research Addendum (*C1 frozen policy diagnostic and reference review: PUBLIC revision*, dated 3 October 2026).

The manuscript exhibits commendable self-correction and evidentiary restraint. It systematically audits, bounds, and frequently retracts inflated empirical and theoretical claims found in earlier internal project milestones (P1–P8). Specifically, it withdraws ungrounded scaling-law extrapolations, synthetic variance mitigation panels, post-hoc risk indices, and flawed "anti-herding" metrics. 

However, several critical mathematical inconsistencies, unstated assumptions, denominator vulnerabilities, and notation collisions persist in the active text. While the thesis admirably documents historical errors in Appendix E, active chapters (specifically Chapters 1, 4, 5, 6, and 7) still harbor theoretical friction points that require formal remediation:
1. **Objective and Indexing Formulation**: The custom-loss REINFORCE policy-gradient objective in Chapter 5 omits prompt-specific conditioning indexing across multi-prompt batches, conflating batch size $N$ with group size $G$.
2. **Notation Collisions**: Unresolved collisions remain between group rollout size $K$ and success count $K$ within the same paragraph in Section 4.3, as well as overloaded semantics for $\varepsilon$ across advantage standardisation, optimization, and clipping.
3. **Denominator Hygiene**: Zero-division risks exist in candidate advantage standardization formulas lacking numerical stabilizers, in the P7 controller efficiency metric $1000R/(8F)$ for shrink-only rules ($F=0$), and in the instability index $\sigma/|\mu|$ under zero-reward failure trajectories.
4. **C1 Methodological Completeness**: Section 4.6 of the thesis omits the linear congruential PRNG formula (affine multiplier 15485863 modulo 2147483648) and deterministic question-sorting specification explicitly detailed in the C1 Addendum, weakening mathematical reproducibility.
5. **Statistical and Testing Boundaries**: The Two-One-Sided-Tests (TOST) equivalence analysis in Table 6.2 applies an overly permissive equivalence margin ($\pm 0.02$) relative to observed treatment effect sizes ($\sim 0.04$) on an incomplete interim sample without an alpha-spending schedule.

---

## Critical Issues

### 1. [Critical] Policy Objective Prompt Indexing Conflation in Equation (5.1)
- **Location**: `ch05_implementation.md`, line 25; `thesis_master.tex`, line 4065 (Section 5.3).
- **Observed Text**:
  $$L(\theta) = -\frac{1}{N} \sum_i A_i \sum_t \log \pi_\theta(y_{i,t} \mid x, y_{i,<t})$$
  "averaged over the $N$ completions in the batch, with no importance ratio, no clipping, no KL term and no reference policy."
- **Mathematical Root Cause**:
  In a standard training batch $B_t$, there are $|B_t|$ distinct prompts $x_g$ ($g \in \{1, \dots, |B_t|\}$), each producing $G$ completions, yielding total completions $N = |B_t| \cdot G$. In Equation (5.1), the completion index $i \in \{1, \dots, N\}$ runs over the entire batch, but the prompt is written as an unindexed scalar $x$. This mathematically implies that all $N$ completions in the batch were sampled conditionally on the *same* prompt $x$. If $i$ indexes completions across distinct prompts, then $x$ must be indexed as $x_{g(i)}$ (the prompt from which completion $i$ was drawn). Furthermore, the advantage $A_i$ is computed relative to completion $i$'s group $g(i)$:
  $$A_i = \frac{r_i - \mu_{g(i)}}{\sigma_{g(i)} + \varepsilon_A}$$
  Writing a single flat sum $\frac{1}{N}\sum_i A_i \sum_t \log \pi_\theta(y_{i,t} \mid x, y_{i,<t})$ obscures the two-level hierarchical structure of group-relative policy optimization (outer expectation over prompts $x \sim \mathcal{D}$, inner expectation over rollouts $y \sim \pi(Y \mid x)$).
- **Impact**: Inaccurate formal definition of the primary policy objective implemented in the repository's reference runner (`platform_tinker/tinkerrl/grpo.py`).
- **Recommended Fix**:
  Express the objective hierarchically:
  $$L(\theta) = -\frac{1}{|B_t|} \sum_{g \in B_t} \frac{1}{G} \sum_{i=1}^G A_{g,i} \sum_{t=1}^{|y_{g,i}|} \log \pi_\theta(y_{g,i,t} \mid x_g, y_{g,i,<t})$$
  Explicitly state that $N = |B_t| \cdot G$, and clarify that advantage standardisation occurs strictly over index $i \in \{1, \dots, G\}$ within group $g$.

---

### 2. [Critical] Denominator Singularity in P7 Controller Cost-Efficiency Metric
- **Location**: `ch07_results_infra.md`, line 92; `ch_back_errata.md`, line 73 (Section 7.3 & Appendix E).
- **Observed Text**:
  "The latter script computes $1000R/(8F)$, where R is model-predicted restored contrast and F counts fired prompts, assigning eight extra completions to each G = 8 → 16 fire... This denominator is gross positive escalation expenditure, not a signed net rollout change. It supplies no valid efficiency ranking for a rule whose net expenditure decreases..."
- **Mathematical Root Cause**:
  The metric $1000R/(8F)$ defines cost efficiency by normalizing restored contrast $R$ by the count of escalation events $F$. For any adaptive allocation rule that is shrink-only (e.g. contracting group size from $G=8$ to $G=2$ or $G=4$ upon detecting high certainty), the number of escalation events is identically zero ($F = 0$). The formula evaluates to $1000R / 0$, an undefined mathematical singularity. 
  While Appendix E notes that "the cross-axis ranking is withdrawn", Section 7.3 continues to discuss the metric without formally defining the quotient domain restrictions or introducing a denominator stabilizer $\varepsilon_F$.
- **Impact**: Theoretical invalidity of the efficiency metric used to compare adaptive controllers against fixed-G baselines.
- **Recommended Fix**:
  Formally define the allocation trade-off using net rollout difference:
  $$\Delta C = \sum_{g \in B_t} (G_g - G_{\text{baseline}})$$
  State explicitly that contrast yield per unit compute must be formulated as a signed marginal ratio $\frac{\Delta \mathrm{PCD}}{\Delta C / C_{\text{baseline}}}$ defined only when $\Delta C \neq 0$, rather than an escalation-only quotient with singular points.

---

## Major Issues

### 1. [Major] Active Notation Collision Between Rollouts $K$ and Successes $K$
- **Location**: `ch04_methodology.md`, line 173; `ch_back_notation.md`, line 12 & 36.
- **Observed Text**:
  - `ch04_methodology.md:173`: "if completions were independent Bernoulli draws with per-prompt success probability $p_g$, then $\mathbb{E}[\mathrm{ZVF}_t] = \mathbb{E}_{p_g}[p_g^K + (1-p_g)^K]$... The identity $\mathrm{pass@}G - p^G = 1 - h_G(p)$ follows algebraically..."
  - `ch06_results_core.md:67`: "an all-wrong group ($K_x = 0$) and an all-correct group ($K_x = G$) score identically."
  - `ch_back_notation.md:36`: "$K$ is used two ways: in the formal treatment of ZVF it denotes the rollouts in a group, a synonym for the group size elsewhere called $G$, whereas in the derivations appendix $G$ is the group size and $K$ is the number of successes..."
- **Mathematical Root Cause**:
  In `ch04_methodology.md` line 173, within two adjacent sentences, the rollout group size is denoted by $K$ in $\mathbb{E}[p_g^K + (1-p_g)^K]$ and then immediately denoted by $G$ in $\mathrm{pass@}G - p^G = 1 - h_G(p)$. Later in line 175, it mentions "boundary conditions... $K=1$". But in `ch06_results_core.md:67`, $K_x$ denotes the random variable of successes in group $x$ ($K_x \sim \mathrm{Binomial}(G, p_x)$).
  Appendix C flags this as a collision present across underlying historical sources, but the author has allowed this collision to persist within the newly revised main text of Chapter 4.
- **Impact**: Causes severe cognitive friction and ambiguity for readers tracing the Bernoulli null derivation.
- **Recommended Fix**:
  Enforce a strict notation invariant across Chapters 1–10:
  - Use $G$ exclusively for group size ($G \ge 2$).
  - Replace $p_g^K + (1-p_g)^K$ with $p_g^G + (1-p_g)^G = h_G(p_g)$ in `ch04_methodology.md:173` and line 175 ($G=1$).
  - Reserve $K_g = \sum_{i=1}^G R_{g,i}$ exclusively for the integer count of successes within group $g$.

---

### 2. [Major] Omission of Deterministic Question PRNG and Selection Math in Chapter 4
- **Location**: `ch04_methodology.md`, Section 4.6 (lines 226–247) vs. `C1_Research_Addendum_2026-10-03_PUBLIC.md`, lines 21–22.
- **Observed Text**:
  - `C1 Addendum:21-22`: "The ordering seed was 20261002. Questions were ordered by ascending SHA-256 of the seed, the literal `order` and the SHA-256 of each whitespace-normalized question. The seed scheme used affine multiplier 15485863 modulo 2147483648 and generation-slot offset 262144. Follow-up slots use the original screening-cohort index, not the selected position."
  - `ch04_methodology.md:226-247`: Omits all details of the linear congruential generator (LCG) and deterministic SHA-256 sorting mechanism entirely.
- **Mathematical Root Cause**:
  Chapter 4 purports to present the definitive formal methodology of the C1 study within the thesis. However, it completely omits the exact algebraic specification of the sorting bijection and the pseudorandom seed derivation scheme ($s_{i+1} = (a \cdot s_i) \pmod m$ with $a = 15485863, m = 2^{31}$).
- **Impact**: A reader attempting to mathematically audit or reproduce the deterministic truncation from 87 eligible questions to the 64 selected cases from the thesis text alone cannot do so without external addendum documentation.
- **Recommended Fix**:
  Transcribe the exact question-sorting formula and affine PRNG parameters into Section 4.6 of Chapter 4, harmonizing it completely with the C1 Public Addendum.

---

### 3. [Major] Interim TOST Equivalence Testing with Disproportionate Margin
- **Location**: `ch06_results_core.md`, lines 170–185 (Section 6.5.5, Table 6.2).
- **Observed Text**:
  "GRPO G8 − PPO is +0.76 percentage points (+0.0076; 95% CI [−0.34, +1.85] points), interim TOST at ±2 points (±0.02) (p = 0.016), not a final equivalence claim... provisional while three PPO seeds and the pre-specified exposure-matched PPO arm complete."
- **Mathematical Root Cause**:
  1. **Disproportionate Equivalence Boundary**: The observed training gains across all arms range between 3.6 and 4.4 percentage points (base accuracy 0.654 rising to 0.690–0.699). Setting the equivalence bound to $\delta = \pm 0.020$ ($\pm 2.0$ percentage points) establishes an equivalence zone that spans nearly 50% of the entire observed learning effect. Declaring equivalence within $\pm 2$ points is biologically/empirically coarse when the true effect of training is only ~4 points.
  2. **Alpha-Spending and Interim Inflation**: Conducting an interim TOST evaluation on a partial sample (7 of 10 seeds) without a formal alpha-spending function (e.g. Pocock or O'Brien-Fleming boundary) inflates the Type I error rate (falsely claiming equivalence).
  3. **Confidence Level Correspondence**: The report displays a 95% two-sided difference interval $[-0.0034, +0.0185]$, while the TOST $p = 0.016$ corresponds to two one-sided tests at $\alpha = 0.05$, which mathematically maps to a 90% confidence interval $(1 - 2\alpha)$, not 95%.
- **Impact**: Risk of premature or misleading equivalence conclusions between GRPO and PPO.
- **Recommended Fix**:
  In Section 6.5.5 and Table 6.2:
  - Add explicit justification for why $\delta = \pm 0.02$ was selected, comparing it to the standard error ($\mathrm{SE} \approx 0.0045$) and total treatment gain.
  - State that an interim TOST with $n=7$ without pre-specified stopping boundaries is strictly exploratory.
  - Report the 90% equivalence interval $[-0.0016, +0.0168]$ alongside the 95% estimation interval.

---

### 4. [Major] Severe Right-Censoring in Length-Bias Estimations
- **Location**: `ch06_results_core.md`, Section 6.5 (lines 115–120, 143–146).
- **Observed Text**:
  "Initial mean completions are about 194 of the allowed 200 tokens, leaving little upward range... First-five-step to last-ten-step mean lengths are, in seed order, GRPO 1004.05 → 904.98... under a 1,024-token cap."
- **Mathematical Root Cause**:
  The theoretical premise of Dr. GRPO (Liu et al., 2025) is that length normalization induces an unconstrained positive drift in completion length for incorrect responses. To test this hypothesis, the action space must have sufficient upward headroom.
  In the thesis:
  - In the 200-token experiment, baseline completions already average 194 tokens (97% of ceiling).
  - In the 1,024-token experiment, initial completions average 1,004 tokens (98% of ceiling).
  Because the exact-match verifier awards reward $r=0$ whenever a generation is truncated before emitting the final boxed scalar, token-cap truncation introduces an intense artificial penalty on longer responses. This induces an exogenous downward drift in length that masks and overrides any endogenous algorithmic length bias.
- **Impact**: The observed negative length correlations (lengths decreasing by 10–100 tokens) are artifacts of truncation censoring rather than evidence falsifying Dr. GRPO's theoretical mechanism.
- **Recommended Fix**:
  Explicitly formalize the censoring mechanism: Define the observed length as $L_{\text{obs}} = \min(L^*, L_{\text{cap}})$, where $L^*$ is the latent completion length. Note that when $P(L^* > L_{\text{cap}}) > 0$, the gradient of the truncated objective $\nabla_\theta \mathbb{E}[\mathbf{1}_{L^* \le L_{\text{cap}}} r]$ introduces an unmodelled penalty against long reasoning chains, rendering the experiment structurally incapable of identifying latent length bias.

---

## Minor Issues & Nits

### 1. [Minor] Notation Collision of Epsilon ($\varepsilon$) in Equation (1.1) vs (4.1)
- **Location**: `ch01_introduction.md:11` vs `ch04_methodology.md:38`.
- **Description**: In Chapter 1, advantage standardisation is written with denominator $\sigma_g + \varepsilon$. In Chapter 4, it is written as $\sigma_g + \varepsilon_A$. Using $\varepsilon$ without subscript in Chapter 1 directly collides with the PPO clipping parameter $\varepsilon = 0.2$ and Adam optimizer parameter $\varepsilon = 10^{-8}$.
- **Fix**: Update Chapter 1 line 11 to use $\varepsilon_A$ consistently.

### 2. [Minor] Division-by-Zero Risk in Candidate Standardization Formulas
- **Location**: `ch04_methodology.md`, Table 4.2 (rows M02, M07).
- **Description**: Row M02 lists advantage as `(r - \mu)/\sigma, 1/G in candidate source` without $\varepsilon_A$. When all rewards in a group are tied, $\sigma = 0$, resulting in an IEEE 754 division-by-zero (`0/0 = NaN`). Row M07 handles this by skipping zero-variance groups, but M02's candidate source lacked this guard.
- **Fix**: Add an explicit note in Table 4.2 highlighting that candidate row M02 represents an unstable implementation that produces NaNs upon encountering exact ties unless an unrecorded epsilon was present in the underlying library.

### 3. [Minor] Pathological Behavior of Instability Index under Zero-Reward Trajectories
- **Location**: `ch06_results_core.md`, lines 123–127.
- **Description**: The instability index is defined as $\mathrm{SI} = \sigma(r_{\text{tail}}) / |\mu(r_{\text{tail}})|$. When training completely fails (as in the classic-RL runs where $r \approx 0$), the denominator $|\mu(r_{\text{tail}})| \to 0$, causing $\mathrm{SI}$ to diverge arbitrarily regardless of stability.
- **Fix**: Formally state that $\mathrm{SI}$ is a variation coefficient requiring $\mu(r_{\text{tail}}) > \tau > 0$ to be defined, and explicitly note that the high PPO instability reported historically (0.785) was an arithmetic artifact of zero-reward division.

### 4. [Nit] Punctuation Hygiene in LaTeX Display Math
- **Location**: `ch04_methodology.md`, lines 38, 50, 54, 98.
- **Description**: Several display math environments in markdown end without trailing punctuation or commas, causing minor grammatical discontinuities in the compiled LaTeX document.
- **Fix**: Ensure standard mathematical punctuation (periods or commas) at the end of display math blocks.

---

## Mathematical & Theoretical Analysis

### 1. Derivation of the Advantage Ratio Under Variance Conventions
In Section 4.3 (line 98), the thesis examines the impact of switching from population variance ($v_{0,g} = \frac{1}{G}\sum (r_{g,i}-\mu_g)^2$, `ddof=0`) to sample variance ($v_{1,g} = \frac{1}{G-1}\sum (r_{g,i}-\mu_g)^2$, `ddof=1`):

Let $S_g = \sum_{i=1}^G (r_{g,i} - \mu_g)^2$. Then:
$$v_{0,g} = \frac{S_g}{G}, \qquad v_{1,g} = \frac{S_g}{G-1} = \frac{G}{G-1} v_{0,g}$$
Taking square roots:
$$\sigma_{1,g} = \sqrt{\frac{G}{G-1}} \sqrt{v_{0,g}} = \sqrt{\frac{G}{G-1}} \sigma_{0,g}$$
The respective standardized advantages with denominator stabilizer $\varepsilon_A$ are:
$$A_i^{(0)} = \frac{r_{g,i} - \mu_g}{\sqrt{v_{0,g}} + \varepsilon_A}, \qquad A_i^{(1)} = \frac{r_{g,i} - \mu_g}{\sqrt{v_{1,g}} + \varepsilon_A} = \frac{r_{g,i} - \mu_g}{\sqrt{\frac{G}{G-1}}\sqrt{v_{0,g}} + \varepsilon_A}$$
Taking the ratio for any completion with non-zero numerator ($r_{g,i} \neq \mu_g$):
$$\frac{A_i^{(1)}}{A_i^{(0)}} = \frac{\sqrt{v_{0,g}} + \varepsilon_A}{\sqrt{\frac{G}{G-1}}\sqrt{v_{0,g}} + \varepsilon_A}$$
In the asymptotic limit where the stabilizer is negligible ($\varepsilon_A \ll \sqrt{v_{0,g}}$):
$$\lim_{\varepsilon_A \to 0} \frac{A_i^{(1)}}{A_i^{(0)}} = \sqrt{\frac{G-1}{G}}$$
For group sizes $G \in \{2, 4, 8, 16\}$:
- $G = 2$: $\sqrt{1/2} \approx 0.7071$ (a 29.29% reduction in advantage scale).
- $G = 4$: $\sqrt{3/4} \approx 0.8660$ (a 13.40% reduction).
- $G = 8$: $\sqrt{7/8} \approx 0.9354$ (a 6.46% reduction).
- $G = 16$: $\sqrt{15/16} \approx 0.9682$ (a 3.18% reduction).

**Significance**: This derivation confirms that switching variance conventions is equivalent to scaling the effective policy gradient learning rate by $\sqrt{(G-1)/G}$. Because Adam updates are scale-invariant only for pure coordinate-wise rescale of historical moments, advantage scaling shifts the signal relative to the Adam $\varepsilon_{\text{Adam}}$ floor. The thesis's assertion that this cannot be treated as an uncompensated drop-in substitution is mathematically verified.

---

### 2. Pairwise-Contrast Density (PCD) Expectation
In Section 2.2 and Section 4.3, Pairwise-Contrast Density is defined as:
$$\widehat{\mathrm{PCD}} = \frac{1}{|B_t|} \sum_{g \in B_t} \hat{p}_g (1 - \hat{p}_g)$$
where $\hat{p}_g = \frac{K_g}{G}$ and $K_g = \sum_{i=1}^G R_{g,i}$.
Assuming $R_{g,i} \sim \mathrm{Bernoulli}(p)$ conditionally independent given prompt success probability $p$:
$$K_g \sim \mathrm{Binomial}(G, p)$$
$$\mathbb{E}[K_g \mid p] = Gp, \qquad \mathrm{Var}(K_g \mid p) = Gp(1-p)$$
$$\mathbb{E}[K_g^2 \mid p] = \mathrm{Var}(K_g \mid p) + (\mathbb{E}[K_g \mid p])^2 = Gp(1-p) + G^2 p^2$$
Now compute the expectation of $\hat{p}_g(1 - \hat{p}_g)$:
$$\mathbb{E}[\hat{p}_g(1 - \hat{p}_g) \mid p] = \mathbb{E}\left[ \frac{K_g}{G} - \frac{K_g^2}{G^2} \;\middle|\; p \right] = p - \left( \frac{p(1-p)}{G} + p^2 \right)$$
$$= (p - p^2) - \frac{p(1-p)}{G} = p(1-p) \left( 1 - \frac{1}{G} \right) = \frac{G-1}{G} p(1-p)$$
Integrating over the distribution of prompt difficulty $p \sim \mathcal{D}_P$:
$$\mathbb{E}[\widehat{\mathrm{PCD}}] = \frac{G-1}{G} \mathbb{E}_{p \sim \mathcal{D}_P}[p(1-p)]$$
Furthermore, note that for binary rewards $r_i \in \{0, 1\}$:
$$v_{0,g} = \frac{1}{G}\sum_{i=1}^G (r_i - \hat{p}_g)^2 = \frac{1}{G}\sum_{i=1}^G r_i^2 - \hat{p}_g^2 = \hat{p}_g - \hat{p}_g^2 = \hat{p}_g(1 - \hat{p}_g)$$
Therefore, $\widehat{\mathrm{PCD}}$ is identical to the mean population variance across the batch. The factor $\frac{G-1}{G}$ is the standard Bessel-correction ratio. The thesis's statement is exact.

---

### 3. Falsification of the P7 Heuristic Allocation Score
In Section 7.3 (line 82), the thesis critiques the historical P7 heuristic objective:
$$S(p, G) = p(1-p)(1 - h_G(p))$$
Let us evaluate the true expected mean absolute advantage $M_G = \frac{1}{G}\sum_{i=1}^G |A_i|$ for unnormalized centered binary advantages $A_i = r_i - \hat{p}_g$:
For $K_g$ successes ($r_i=1$) and $G-K_g$ failures ($r_i=0$):
$$M_G = \frac{1}{G}\left[ K_g(1 - \hat{p}_g) + (G - K_g)\hat{p}_g \right] = \frac{1}{G}\left[ G\hat{p}_g(1-\hat{p}_g) + G(1-\hat{p}_g)\hat{p}_g \right] = 2\hat{p}_g(1 - \hat{p}_g)$$
Taking expectation:
$$\mathbb{E}[M_G \mid p] = 2\,\mathbb{E}[\hat{p}_g(1 - \hat{p}_g) \mid p] = 2 \left( \frac{G-1}{G} \right) p(1-p)$$
Note that this unconditional expectation *already* accounts for all-zero and all-one groups, since when $K_g = 0$ or $K_g = G$, $\hat{p}_g(1-\hat{p}_g) = 0$.
Now consider the conditional expectation given that the group is informative (mixed), which occurs with probability $P(\text{mixed}) = 1 - h_G(p)$:
$$\mathbb{E}[M_G \mid p] = \mathbb{E}[M_G \mid p, \text{mixed}] \cdot P(\text{mixed}) + 0 \cdot P(\text{homogeneous})$$
$$\implies \mathbb{E}[M_G \mid p, \text{mixed}] = \frac{\mathbb{E}[M_G \mid p]}{1 - h_G(p)} = \frac{2\frac{G-1}{G}p(1-p)}{1 - h_G(p)}$$
**Theoretical Conclusion**: The historical P7 formulation multiplied by $(1 - h_G(p))$, whereas the true conditional expectation requires *dividing* by $(1 - h_G(p))$. The historical score $S(p, G)$ was an ungrounded heuristic with no formal basis in advantage expectation. The thesis's critique is mathematically verified.

---

### 4. Mathematical Inevitability of Positive "Anti-Herding" Residuals
In Section 7.2 (line 74), the thesis withdraws the historical "anti-herding" residual:
$$\delta_{\mathrm{div}} = \mathrm{ZVF}^{\mathrm{iid}} - \mathrm{ZVF}^{\mathrm{obs}}$$
where $\mathrm{ZVF}^{\mathrm{obs}} = \mathbf{1}[K_g \in \{0, G\}]$ and $\mathrm{ZVF}^{\mathrm{iid}} = h_G(\hat{p}_g) = \hat{p}_g^G + (1 - \hat{p}_g)^G$ with $\hat{p}_g = K_g / G$.

Let us evaluate $\delta_{\mathrm{div}}$ for any realizable group outcome $K_g \in \{0, 1, \dots, G\}$:
1. Case 1: Homogeneous group ($K_g = 0$).
   $\hat{p}_g = 0 \implies h_G(0) = 0^G + 1^G = 1$.
   $\mathrm{ZVF}^{\mathrm{obs}} = 1$.
   $$\delta_{\mathrm{div}} = 1 - 1 = 0$$
2. Case 2: Homogeneous group ($K_g = G$).
   $\hat{p}_g = 1 \implies h_G(1) = 1^G + 0^G = 1$.
   $\mathrm{ZVF}^{\mathrm{obs}} = 1$.
   $$\delta_{\mathrm{div}} = 1 - 1 = 0$$
3. Case 3: Mixed group ($1 \le K_g \le G-1$).
   $\hat{p}_g \in (0, 1)$.
   Since $G \ge 2$, $\hat{p}_g^G > 0$ and $(1 - \hat{p}_g)^G > 0$, so $h_G(\hat{p}_g) > 0$.
   Meanwhile, by definition, a mixed group has $\mathrm{ZVF}^{\mathrm{obs}} = 0$.
   $$\delta_{\mathrm{div}} = h_G(\hat{p}_g) - 0 = \hat{p}_g^G + (1 - \hat{p}_g)^G > 0$$

**Mathematical Proof**:
For every possible empirical group outcome, $\delta_{\mathrm{div}} \ge 0$ identically!
It is mathematically impossible for $\delta_{\mathrm{div}}$ to ever be negative on any single group.
Therefore, for any dataset containing at least one mixed group, the sample mean $\bar{\delta}_{\mathrm{div}} > 0$ strictly!
Under an i.i.d. Bernoulli model with $p = 0.5$ and $G = 8$:
$$\mathbb{E}[\delta_{\mathrm{div}}] = \sum_{k=1}^7 \binom{8}{k} (0.5)^8 \left[ \left(\frac{k}{8}\right)^8 + \left(\frac{8-k}{8}\right)^8 \right] \approx +0.1054$$
Interpreting a positive observed $\bar{\delta}_{\mathrm{div}}$ as empirical evidence of "diversity" or "anti-herding" was completely invalid. The thesis correctly identifies this mathematical artifact and withdraws the metric.

---

## Denominator & Notation Hygiene

The following matrix summarizes the denominator hygiene audit across all mathematical definitions in the thesis and C1 addendum:

| Location | Mathematical Expression | Denominator | Singularity / Boundary Condition | Status & Hygiene Safeguard |
|---|---|---|---|---|
| `ch04:38` | $A_i = \frac{r_i - \mu_g}{\sigma_g + \varepsilon_A}$ | $\sigma_g + \varepsilon_A$ | $\sigma_g = 0 \implies \text{denom} = \varepsilon_A > 0$ | **Protected**: stabilized by $\varepsilon_A > 0$. |
| `ch04:50` | $\mathrm{ZVF} = \frac{1}{\|B_t\|} \sum \mathbf{1}[\dots]$ | $\|B_t\|$ | Empty batch $\|B_t\| = 0$ | **Protected**: Code asserts $\|B_t\| \ge 1, G \ge 2$. |
| `ch04:98` | $\frac{A_i^{(1)}}{A_i^{(0)}} = \frac{\sqrt{v_{0,g}}+\varepsilon_A}{\sqrt{G/(G-1)}\sqrt{v_{0,g}}+\varepsilon_A}$ | $G - 1$ | $G = 1$ | **Protected**: Restricted to $G \ge 2$. |
| `ch05:25` | $L(\theta) = -\frac{1}{N}\sum_i A_i \sum_t \dots$ | $N = \|B_t\| \cdot G$ | $N = 0$ | **Protected**: Batch must be non-empty. |
| `ch06:123` | $\mathrm{SI} = \sigma(r_{\text{tail}}) / \|\mu(r_{\text{tail}})\|$ | $\|\mu(r_{\text{tail}})\|$ | Training failure $\mu \to 0$ | **Vulnerable**: Diverges under zero reward; needs guard $|\mu| > \tau$. |
| `ch07:92` | $\text{CostEff} = 1000R / (8F)$ | $8F$ | Shrink-only rules $F = 0$ | **Vulnerable**: Division by zero; withdrawn in errata. |
| `ch_back_errata:29`| Stack-to-seed ratio $\frac{\sigma^2_{\text{stack}}}{\sigma^2_{\text{seed}}}$ | $\sigma^2_{\text{seed}}$ | Seed variance $\sigma^2_{\text{seed}} \to 0$ | **Vulnerable**: Yields artifactual $96,128\times$; excluded. |
| `C1:9` | Primary endpoint $11 / 64$ | 64 | Truncated screen $n = 64$ | **Protected**: Fixed integer denominator. |
| `ch09:25` | Omni-MATH accuracy $2,271 / 4,426$ | 4,426 vs 4,428 | 2 missing-verdict rows | **Protected**: Explicitly distinguished (native vs diagnostic). |

---

## Alignment with C1 Research Addendum

A line-by-line verification between `reports/public_revision_2026-10-03/addendum/C1_Research_Addendum_2026-10-03_PUBLIC.md` and the thesis chapters (`ch04_methodology.md:226`, `ch07_results_infra.md:117`, `ch10_synthesis_conclusions.md:94`, and `ch_back_c1_evidence.md`) confirms strong numerical alignment:

1. **Endpoint Alignment**:
   - Both documents consistently report the frozen parser-defined result as **11/64 (17.19%)** with Wilson 95% interval **9.88%–28.21%**.
   - Both documents report the conservative numeric witness count as **3/64 (4.69%)**, with identical case identification: C00 (Santana presents, rank 676), C07 (Suzanne bread, rank 912), and C38 (Hank reading, rank 2699).
2. **Arithmetic Verification of Recovery Cases**:
   - C00: $(4 + 7) - 3 = 8$ (verified).
   - C07: $3 \times 2 \times 52 / 12 = 26$ (verified).
   - C38: $5(30+60) + 2 \times 2(30+60) = 450 + 360 = 810$ (verified).
3. **Partition of Non-Corroborated Events (8 cases)**:
   - 3 Convention-dependent / review disagreement: C08 (citations, gold 4), C20 (raft capacity, gold 17), C29 (fundraiser, gold 475).
   - 4 Materially ambiguous: C19 (pet owners, gold 100), C37 (walking distance, gold 36), C47 (cake and ham, gold 12), C50 (Reggie marbles, gold 1).
   - 1 Wrong reference: C35 (checkpoints, gold 6 vs correct 8).
   Sum: $3 + 3 + 4 + 1 = 11$ events. Total cohort: $11 + 53 = 64$.
4. **22-Case Disjoint Reference Defect Union**:
   - 15 Wrong final value: C06, C11, C12, C13, C15, C17, C18, C22, C26, C30, C33, C35, C53, C54, C57.
   - 2 Inconsistent premises: C09, C51.
   - 3 Correct final with explanation defect: C28, C38, C45.
   - 2 Material ambiguity with explicit reference fault: C42, C50.
   Sum: $15 + 2 + 3 + 2 = 22$. Exact match between C1 Addendum and Appendix G.
5. **Observed Divergence**:
   As identified in Major Issue 2, the Thesis Chapter 4 (§4.6) omits the deterministic PRNG affine formula ($s_{i+1} = (15485863 \cdot s_i) \pmod{2147483648}$) and whitespace SHA-256 sorting mechanism present in C1 Addendum lines 21–22.

---

## Concrete Source Recommendations

To resolve the identified theoretical and mathematical issues, apply the following edits to the thesis source files:

1. **Fix Objective Prompt Indexing in `ch05_implementation.md`**:
   Replace line 25:
   ```latex
   $$L(\theta) = -\frac{1}{|B_t|} \sum_{g \in B_t} \frac{1}{G} \sum_{i=1}^G A_{g,i} \sum_{t=1}^{|y_{g,i}|} \log \pi_\theta(y_{g,i,t} \mid x_g, y_{g,i,<t})$$
   ```
   Add explanatory text defining $N = |B_t| \cdot G$ and stating that advantages $A_{g,i}$ are standardized across completions $i \in \{1, \dots, G\}$ within prompt group $g$.

2. **Standardize Group Size Notation in `ch04_methodology.md`**:
   At line 173, replace $p_g^K + (1-p_g)^K$ with $p_g^G + (1-p_g)^G$. In line 175, replace $K=1$ with $G=1$. Reserve $K$ strictly for random success counts $K_g \sim \mathrm{Binomial}(G, p_g)$.

3. **Incorporate Deterministic Selection Math into `ch04_methodology.md`**:
   In Section 4.6 (after line 232), insert the explicit PRNG parameters:
   > "Questions were ordered by ascending SHA-256 of seed 20261002, the string literal `order`, and the SHA-256 digest of each whitespace-normalized question. Generation seeds were generated via affine congruential mapping $s_{i+1} = (15485863 \cdot s_i) \pmod{2147483648}$ with generation-slot offset 262144."

4. **Add Denominator Guard to Instability Index in `ch06_results_core.md`**:
   At line 123, amend the definition:
   $$\mathrm{SI} = \begin{cases} \frac{\sigma(r_{\text{tail}})}{|\mu(r_{\text{tail}})|}, & \text{if } |\mu(r_{\text{tail}})| \ge \tau_{\mu} \\ \text{undefined}, & \text{otherwise} \end{cases}$$
   Clarifying that near-zero reward trajectories mechanically produce degenerate values.

5. **Clarify Equivalence Bounds and Confidence Levels in `ch06_results_core.md`**:
   In Table 6.2 and lines 182–186:
   - State that $\delta = \pm 0.02$ represents a broad margin relative to treatment gains ($\sim 0.04$).
   - Report the 90% confidence interval $[-0.0016, +0.0168]$ corresponding directly to the two-one-sided-tests at $\alpha = 0.05$.
   - Explicitly label the interim nature of the $n=7$ test without pre-specified alpha-spending.

6. **Harmonize Advantage Epsilon Subscripts in `ch01_introduction.md`**:
   In line 11, change $A_i = \frac{r_i - \mu_g}{\sigma_g + \varepsilon}$ to $A_i = \frac{r_i - \mu_g}{\sigma_g + \varepsilon_A}$, maintaining strict distinction from clipping parameter $\varepsilon$ and Adam optimizer parameter $\varepsilon_{\text{Adam}}$.
