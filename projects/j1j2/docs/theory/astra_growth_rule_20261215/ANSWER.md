# Growth from the missing correction, and the fixed-node slope

**The constructive variational rule exists:** add the pair products obtained by transposing the endpoints of Hamiltonian bonds. Equivalently, add their specific second derivatives of the pairing determinant. Their complete span contains the missing variational correction exactly. Random products of tangent scores do not implement this rule.

**Changing to the fixed-node objective does not, by itself, make growth easier.** In the restricted 4×4 test, the unresolved fixed-node slope is more concentrated at small amplitudes and is less well captured by the tested inexpensive features than the variational residual. Descent inside that form recovers about 4.5% of its initial fixed-node error before approaching a guide zero. A general, unoptimized 4×6 point gives a different concentration comparison but the same warning about transferring variational growth directions to the fixed-node objective.

This file is the report for `PROTOCOL.md` and `PROTOCOL_addendum.md`. **[exact]** denotes an algebraic identity; **[conditional]** names necessary assumptions; **[numerical]** denotes deterministic configuration sums or explicitly identified stochastic observations; **[conjecture, p=…]** denotes a subjective extrapolation. Energies in tables are per site unless explicitly labelled total. The supplied 8×8 measurements are input evidence from the addendum, not measurements repeated here.

## 1. What the 8×8 evidence does and does not establish

The held-out variational tangent share has fallen from 0.70 to 0.30. The tested two-body Jastrow, local environment and random score-product additions have no useful demonstrated residual capture: several are below their random-feature controls. The residual is concentrated on low-amplitude sampled configurations. These facts argue against adding more of those same features on the strength of training scores. They do not measure correlations with the fixed-node slope. The measured worsening of the `c=1` stored round is consistent with the earlier conclusion that a fixed-node factor used as a copy target is not the fixed-node gradient.

Neither a null result for random score products nor a null result for tied local environments tests the exact bond-selected second-derivative construction below. Conversely, its exact completeness is not evidence that a *small* subset will be enough at 8×8.

## 2. A1: the algebraic structure and an exact growth rule

Let the raw singlet pair state be

\[
D_f(x)=\eta(x)\det M_f(x),\quad M_{ab}=f_{u_a d_b},\quad
\Psi=\mathcal P D_f,\quad \psi=\Psi/\|\Psi\|.
\]

Here \(\eta\) includes fermion ordering, and the numerical implementation also uses the Marshall gauge. \(\mathcal P\) projects onto the full lattice space group and spin flip. All symmetric off-diagonal entries of \(f\) are free in the unrestricted form; the diagonal never enters a singly occupied amplitude. Symmetry projection of the state does **not** require tying the entries of \(f\) by displacement. This is the projected pair-product setting of [Tahara and Imada](https://arxiv.org/abs/0805.4457).

Write \(G=M^{-1}\), where it exists. **[exact]**

\[
 D'_f[\delta f]/D_f=\operatorname{tr}(G\delta M),\qquad
 D''_f[\delta f,\delta f]/D_f=
 [\operatorname{tr}(G\delta M)]^2-\operatorname{tr}(G\delta M G\delta M).
 \tag{1}
\]

At a singular pairing submatrix, use the determinant's cofactor polynomials; the inverse formula is only a convenient representation. For the projected state, sum raw amplitudes and raw derivatives before division. Products of projected log derivatives omit both the negative trace contraction in (1) and the signed component weights in the projection.

For a physical spin exchange \(T_{ij}\), canonical fermion ordering gives
\(T_{ij}D_f=-D_{Q_{ij}fQ_{ij}^T}\), where \(Q\) transposes sites. Since
\(\mathbf S_i\cdot\mathbf S_j=T_{ij}/2-1/4\), **[exact]**

\[
 H\psi=-\frac14\Big(\sum_b J_b\Big)\psi
 -\frac{1}{2\|\Psi\|}\sum_b J_b\mathcal P D_{Q_b fQ_b^T}.
 \tag{2}
\]

Thus the new pair matrices are read directly from the Hamiltonian and current \(f\); there is no hand-built menu. The minus sign in (2) matters: changing it fails the existing 4×4 check by relative error 0.838, whereas the correct identity agrees to approximately \(5\times10^{-16}\).

There is a stronger statement. Set \(v=e_i-e_j\), \(Q=I-vv^T\), and
\(w=-fv+(v^Tfv)v/2\). Then

\[
 \Delta f_b=Q_bfQ_b^T-f=vw^T+wv^T,
 \qquad \operatorname{rank}\Delta f_b\le2.
\]

Every configuration's submatrix change also has rank at most two. Therefore
\(D_{f+\Delta f}=D_f+D'_f[\Delta f]+D''_f[\Delta f,\Delta f]/2\)
has **no Taylor remainder**. Let \(Q_T\) project onto the old normalized tangent and the state. With every symmetric pair entry active, **[exact]**

\[
 \boxed{r_\perp=-\frac{1}{4\|\Psi\|}
 \sum_bJ_b(1-Q_T)\mathcal P D''_f[\Delta f_b,\Delta f_b].}
 \tag{3}
\]

For a restricted pair matrix, its missing first-derivative directions remain as well. Equation (3) sharpens the original `THEORY_BEFORE_RUN.md`: tangent subtraction leaves only these specific quadratic terms for the *unrestricted* pair matrix, although it need not do so in an occupation-wise exchange representation or a restricted tangent. This clarification was recorded in `ADDENDUM_THEORY_BEFORE_RUN.md` before the new closure checks.

### Smallest enlargement and cheaper approximations

| Enlargement | What it contains | Can move existing zeros? | Size consistency |
|---|---|---|---|
| One scalar gate multiplying the additive vector \(r_\perp\), or the equivalent \(H\psi\) with old-tangent relaxation | Entire residual, exactly | Yes | A truncated global Krylov factor is not generally size consistent |
| All bond-transposed PP seeds, with free linear coefficients | Entire residual modulo old tangent, exactly; at most one seed per bond | Yes | A fixed global number of terms is not generally size consistent; disconnected fragments require Cartesian products of component lists |
| Greedily selected bond seeds; optionally optimize each new pair matrix | Measured projected portion; no guaranteed small number | Yes | Same qualification as above |
| Environment-dependent pairing, with systematically enlarged local spin features | The component inside its cofactor-weighted feature space | Generally yes | Conditional on fragment-local features, factorizing base state and compatible projection |
| A bounded, finite exponential correlator after projection | Its residual-feature component; cannot represent a finite additive change at an existing zero | No | Factorizes if its exponent is a sum of fragment-local terms; a globally generated residual feature need not |
| An unrestricted configuration multiplier | Entire residual on nonzero support if its feature is \(r_\perp/\psi\) | Not at exact zeros with a regular multiplier | No automatic locality or separability |

A single arbitrary extra PP is not guaranteed to equal the residual. The one-dimensional exact enlargement is an additive *state direction*, potentially expensive to evaluate. Generic diagonal spin correlators and configuration-dependent singlet pairing matrices need not preserve total spin, even when they preserve spin flip and the lattice symmetries; the original unrestricted PP and bond-transposed PP seeds are singlets.

## 3. A2 and A5: selecting parameters for the correct objective

For new amplitude columns \(Z\), set \(W=(1-Q_T)Z\). On full guide support, use Born sampling and centered scores to remove the old tangent. If \(z=W/\psi\),

\[
 K=\langle zz^T\rangle_{\psi^2},\quad
 b_V=\langle z\,r_\perp/\psi\rangle_{\psi^2},\quad
 \|P_Wr_\perp\|^2=b_V^TK^+b_V.
 \tag{4}
\]

**[exact]** For one coordinate the gain in captured squared norm is \(b_k^2/K_{kk}\); sequentially recompute it after removing already selected columns. This is a physical-norm first-order criterion, invariant under nonsingular reparameterization. It does not rank fully reoptimized finite energy gains by theorem. The latter also depend on curvature, parameter bounds, nodes and distant minima.

For the fixed-node objective, inside a nonzero sign chamber with a simple FN eigenstate, set

\[
 g_F(x)=\gamma_x/\psi_x,\quad q_F(x)=\gamma_x/\psi_x^2,
 \quad b_F=\langle zq_F\rangle_{\psi^2}.
\]

**[exact under those differentiability assumptions]**

\[
 s_F=\frac{b_F^TK^+b_F}{\|g_F\|^2},\qquad
 s_{F|\perp}=\frac{b_F^TK^+b_F}{\|(1-Q_T)g_F\|^2}.
 \tag{5}
\]

Both denominators are reported in `restricted_scores.tsv`. The variational residual is replaced by \(q_F\), not by the fixed-node energy or an uncorrected mixed-walker residual. Obtaining it requires pure-density information or a controlled estimator of the actual FN derivative.

For more PPs, evaluate (4) or (5) on the bond seeds from (2), then select or optimize a seed. At a zero coefficient, the new PP's internal parameters are inactive: only its amplitude gate is an ordinary new tangent. For backflow, expand \(\delta f_{ij}(x)\) in a complete hierarchy of local spin monomials, contract each with cofactors, project, then apply (4). For correlators, use the corresponding spin-monomial scores. A finite radius or degree is an approximation, not an exact closure. A bounded rule used here is \(b(x)=\tanh[q(x)/\sqrt{\langle q^2\rangle}]\), frozen when the new gate is introduced. Its actual capture must be measured, especially near zeros.

In sampled applications, fit the old tangent and new Gram matrix on training data, control numerical rank, and evaluate the achieved residual reduction on independent held-out rows. The addendum's random-feature controls are essential. A single residual is one vector; "lower dimensional" only has content relative to specified feature families or an ensemble of successive directions.

## 4. A3', A5 and A6: deterministic 4×4 results

### Why the original unrestricted test is empty

The first-pass calculation is retained, not repeated. In the 107-dimensional lattice/spin-flip-invariant space, the singlet sector has dimension 31 and the general PP tangent has rank 30. Three independent 120-parameter optimizations reached
\(E_0/16=-0.528620209462178\), with residual norms below \(4.1\times10^{-15}\). The FN state equals the guide to roundoff. Residual-growth fractions and zero-gradient cosines are therefore undefined, not zero-percent evidence against growth. `verification.json`, `pair_optimization.tsv`, `growth_at_minimum.tsv` and `growth_stages.tsv` retain the checks and this degeneracy.

### The restricted test authorized by the addendum

For repeated nonlinear growth tests I use the permitted restricted 4×4 fallback:

\[
 f=f_{\rm NN}+0.2\,\Xi+\sum_{d^2\in\{2,4,5,8\}}t_{d^2}\,1_{d^2(i,j)=d^2},
 \qquad t_{d^2}\in[-4,4].
\]

\(\Xi\) is the fixed seeded symmetric Gaussian matrix in `restricted_growth_check.py`; its diagonal is zero. A purely displacement-tied matrix had symmetry-enforced zeros on many configurations, so this fixed general part is intentional. All four allowed coefficients are optimized; the resulting state is still fully projected and singlet. It is an artificial restricted family, not a model of the trained 8×8 network. Seven of eight starts reached the reported minimum; one reached a higher local minimum. `restricted_multistart.tsv` records them. The reported endpoint is the best converged local minimum found, with no general global-optimization certificate.

At the best variational endpoint, **[numerical]**

| Quantity | Value |
|---|---:|
| \(E_{\rm var}/16\) | -0.436825095036 |
| \(E_{\rm FN}/16\) | -0.455509313771 |
| Variance \(\|r\|^2\), total units | 1.422995064 |
| FN squared slope norm \(\|g_F\|^2\), total units | 14.94912655 |
| Old tangent's share of FN squared slope | 0.00995915 |
| Lowest-amplitude Born decile: share of unresolved variational norm | 0.55029 |
| Same decile: share of unresolved FN norm | 0.88364 |

The decile is defined by sorting the **physical configuration probability** and accumulating 10% of Born probability, with a fractional boundary orbit. It matches the addendum's sampled-row definition, rather than the lowest tenth of configurations under counting measure.

At this endpoint the incremental captures are:

| New block | New rank | Share of unresolved variational residual | Share of total FN slope | Share of unresolved FN slope |
|---|---:|---:|---:|---:|
| Five two-body distance-shell Jastrows | 4 | 0.27412 | 0.02195 | 0.02217 |
| All 64 bond-transposed PP gates | 26 | 1.00000 | 0.47292 | 0.47768 |
| Five shell-tied nearest-neighbour environment pairings | 5 | 0.29448 | 0.04646 | 0.04692 |
| Bounded factor generated from the variational residual | 1 | 0.71236 | 0.07699 | 0.07776 |
| Bounded factor generated from the FN slope | 1 | 0.52670 | 0.20115 | 0.20317 |

Thus the FN-specific bounded feature helps its own objective relative to the variationally selected feature, but captures only about one fifth of the unresolved slope. These results do **not** support the proposed general simplification of the FN slope. The full PP block cannot span arbitrary nonsinglet FN derivatives; its 100% variational closure does not extend to \(g_F\).

`restricted_scores.tsv` repeats the comparison after FN iterations 1, 3, 10 and 30 and at the attained endpoint. `restricted_fn_descent.tsv` reports both energies and the concentration measures. FN concentration stays approximately 88–91%, while the unresolved variational concentration is about 39–41% after the first step.

### In-form fixed-node headroom

**[numerical, attained descent rather than certified unrestricted minimum]** Exact differentiation and fresh FN diagonalization inside the four-parameter form improve \(E_{\rm FN}/16\) from -0.455509314 to -0.458806038. This recovers **4.509%** of its initial FN error relative to \(E_0\). The stored variational energy becomes **-0.429144321**, worse than its variational optimum. By iteration 10 the recovered fraction is already 4.234% and the guide remains away from the eventual near-zero configuration. The final guide approaches a sign-chamber boundary; a nonzero parameter-gradient norm remains, so an optimizer success flag is not a smooth-stationarity certificate.

The mechanism is objective mismatch: the variational optimum has zero in-form variational force but a nonzero FN force. The small local FN share, and later the near-node boundary, constrain this particular descent. Neither predicts a universal 4.5% headroom. There is no theorem that changing the objective alone recovers most of an ansatz's FN error.

### Repeated growth and finite-gain ranking

The final growth tables are `restricted_growth.tsv` and `restricted_candidate_fits.tsv`. Each family starts at the same four-parameter variational endpoint. All currently active parameters are refitted after each of three additions. Pair-product growth here means a new **fixed bond-transposed PP seed with a free coefficient**, while the original four parameters remain free; it is not an unrestricted optimization of 120 new pair entries. The environment additions are five shell-tied nearest-neighbour features, and the bounded feature is regenerated from the current residual each round. New scalar coefficients lie in [-8,8]; bound hits are reported.

**[numerical]** The table shows each selected coordinate's fraction of the *current* unresolved variational norm before refitting, followed by the two refitted energies:

| Growth family | Stage | Selected share | Evar/site | EFN/site |
|---|---:|---:|---:|---:|
| Two-body Jastrow | 1 | 0.06908 | -0.438939331 | -0.455671450 |
| | 2 | 0.11671 | -0.442990393 | -0.459165532 |
| | 3 | 0.04738 | -0.444736290 | -0.461500796 |
| Bond-seeded PP | 1 | 0.37267 | -0.446849860 | -0.465199918 |
| | 2 | 0.42385 | -0.466287332 | -0.490338994 |
| | 3 | 0.35730 | -0.493260338 | -0.513803536 |
| Environment pairing | 1 | 0.16655 | -0.442751808 | -0.459807234 |
| | 2 | 0.03260 | -0.443519728 | -0.461070967 |
| | 3 | 0.00681 | -0.443639947 | -0.460740750 |
| Bounded residual factor | 1 | 0.71236 | -0.461562416 | -0.472586886 |
| | 2 | 0.46360 | -0.472542164 | -0.480017200 |
| | 3 | 0.24644 | -0.477883666 | -0.483546773 |

The bond-seeded sequence sustains capture and improvement over these three stages. The local-environment sequence rapidly loses useful single-coordinate capture; its third variational improvement actually worsens EFN. The bounded-factor gains persist but shrink. No stage hits the new coefficient bounds.

**The statistic does not always choose the best finite addition.** All first-stage candidates were separately refitted: five Jastrows, all 64 bond seeds and five environment features. The score selects the best environment coordinate, but selects Jastrow shell 1 where shell 5 gives a slightly larger finite variational gain (0.002114 versus 0.002192 per site). More decisively, its selected bond seed gains 0.010025 per site, while another seed gains 0.028959. The bond-score/finite-gain rank correlation is 0.977, yet the top choice is different. See `selection_ranking.tsv`; no finite-gain guarantee is inferred from the first-order theorem.

The complete block can hold more than the best coordinate. For example, at environment stage 3 the block holds 22.37%, whereas its best single coordinate holds 0.681%. A new gate along the Gram-solved linear combination can recover the block score at first order; this is a distinct implementation from the tested one-coordinate-at-a-time growth. More PP components also require applying the bond rule to every existing component to retain exact closure on larger systems.

## 5. A4: one exact 4×6 point

**[numerical]** The general unoptimized 4×6 PP uses all 276 symmetric pair entries as tangent variables. Exact sums cover 2,704,156 zero-magnetization configurations and 15,578 rectangular-space-group/spin-flip orbits. The normalized tangent rank is 228. The exact ground reference is \(E_0/24=-0.522524935367450\); the tested guide has \(E_{\rm var}/24=-0.272927200274405\). This is a closure and size-control point, not a variationally optimized larger-lattice comparison.

| Quantity | 4×6 result |
|---|---:|
| Old tangent share of variational residual | 0.937052 |
| Unresolved variational variance, total units | 0.486063 |
| All 96 bond seeds: share of unresolved variational residual | 1.000000 |
| Bond identity relative error | \(6.97\times10^{-16}\) |
| Old tangent share of FN slope | 0.167933 |
| All bond seeds: share of unresolved FN slope | 0.051795 |
| Lowest-amplitude Born decile: unresolved variational / FN norm | 0.63503 / 0.62196 |
| Natural-direction mixed per-sample signal-to-noise | 0.001276 |

The FN eigenvector residual is \(5.4\times10^{-9}\) in total-energy units. `rectangle_point.tsv` and `rectangle_point.json` contain all quantities and solver checks. Greedy bond selection captures 16.51%, 44.06%, 60.82% and 76.63% of the missing variational norm with 1, 4, 8 and 16 gates; the corresponding FN-selected captures are 2.06%, 3.19%, 3.72% and 4.26%. Full curves are in `bond_greedy_shares.tsv`.

This point confirms that unrestricted 4×4 local completeness is a small-size accident: a nonzero missing variational direction exists at 4×6, and the constructive bond closure recovers it. The comparison does not establish size scaling at matched optimization quality. In particular, the similar concentration fractions here prevent extrapolating the restricted 4×4 concentration ordering as a theorem. The permitted restricted 4×4 fallback was used for repeated optimizations; no optimized unrestricted 4×6 growth campaign was performed.

## 6. B1: what walkers must estimate

For a fixed direction \(d\), write \(O_d=\partial_d\log|\psi|\), and let \(C\) retain sign-violating off-diagonal bonds. Within a fixed, nonzero sign chamber, **[exact]**

\[
 A_d(x)=\sum_y C_{xy}\frac{\psi_y}{\psi_x}[O_d(y)-O_d(x)],\qquad
 \partial_d E_{\rm FN}=\langle A_d\rangle_{\phi^2}.
 \tag{6}
\]

This follows by differentiating the diagonal sign-flip potential and applying Hellmann–Feynman; it is equivalent to the supplied \(\gamma\) formula. The lattice FN bound and amplitude-ratio dependence are established by [ten Haaf et al.](https://arxiv.org/abs/cond-mat/9412037). Exact signs alone do not generally remove amplitude-dependent lattice FN error.

In the positive sign frame, let \(a=|\psi|\), \(\varphi=|\phi|\),
\(Z=\langle a,\varphi\rangle\), and \(m=a\varphi/Z\). Ordinary importance-sampled walkers have distribution \(m\), not \(\varphi^2\).

| Estimator | Bias and projection requirement | Variance and cost limitations |
|---|---|---|
| Forward walking: ancestor \(A_d\) weighted by future descendants | Pure limit as forward time \(T\to\infty\); generic finite-time bias \(O(e^{-\Delta T})\), plus finite-population error | Longer time reduces projection bias but lowers ancestry ESS. Weighted ratio variance involves descendant second moments, not just the gap |
| Two-sided/reptation path midpoint | Pure limit when both ends are far from midpoint; leading corrections decay with each end's spectral distance | No branching population bias in an exact path sampler, but path autocorrelation, poor mixing and near-node weights can dominate |
| Correlated central finite differences of FN energies | \(O(h^2)\) inside a smooth sign chamber; each FN solve must converge | Variance \([\operatorname{Var}E_++\operatorname{Var}E_--2\operatorname{Cov}(E_+,E_-)]/(4h^2)\). Shared paths require proper changed-rate likelihoods; small \(h\) and long projection can cause overlap collapse |
| Mixed plus exact correction | \(g=\langle A_d\rangle_m+\operatorname{Cov}_m(A_d,\varphi/a)/\langle\varphi/a\rangle_m\) | Exact, but estimating the correction needs the same pure-state information; it is not free |
| Twice the mixed estimate | Correct to first order in guide-state error under regularity assumptions; generally biased | Cheap directional diagnostic, but the raw observable can have enormous variance near guide zeros |

The forward-walking identity is particularly explicit:

\[
 h_T(x)=\frac{[e^{-T(H_{\rm FN}-E_{\rm FN})}a]_x}{a_x},\qquad
 g_T=\frac{\langle A_d h_T\rangle_m}{\langle h_T\rangle_m}
 \longrightarrow\langle A_d\rangle_{\varphi^2}.
 \tag{7}
\]

This is the standard pure-estimator mechanism; see [Casulleras and Boronat](https://arxiv.org/abs/cond-mat/9501078). An equilibrium ancestor sampled from a stochastic population has an additional random descendant weight \(D_T\). Its independent-contribution ratio variance is
\(\operatorname{Var}[D_T(A_d-g_T)]/[n\langle D_T\rangle^2]\); correlated populations require an effective independent sample count. The gap controls convergence of the *mean*. The second moment is governed by a tilted branching generator and can grow exponentially with time. These are different spectral problems. Small gap, extensive branching fluctuations and poor guide overlap can therefore combine badly.

For disconnected independent fragments, the limiting weight ratio \(R=\varphi/a\) factorizes. **[exact for that product setting]** its ideal importance-sampling ESS fraction is
\(\langle R\rangle_m^2/\langle R^2\rangle_m
=\prod_c\langle R_c\rangle_{m_c}^2/\langle R_c^2\rangle_{m_c}\).
It therefore decays exponentially in the number of imperfect fragments. With weakly correlated extensive branching, the finite-time weight second moment can similarly behave as \(e^{\kappa N T}\); that scaling is conditional, not universal. The relevant projection gap is the lowest one coupling to the guide and measured observable. The numerical orbit calculation uses that symmetry sector; an unrestricted full-space gap gives a conservative bound.

At a guide zero, the ratios in \(H_{\rm FN}\), \(O_d\), and \(\varphi/a\) need separate limits. For a direction that moves a zero, \(A_d\) can behave as \(1/a_x^2\). Even if pure or mixed probability suppresses that configuration as \(a_x^2\), its second moment can still grow as \(1/a_x^2\). There is no universal finite-variance guarantee. Clipping changes the estimator unless its bias is controlled.

## 7. B2/B3: the directional mixed estimator, its bias and sample cost

For the natural direction, use the physical tangent metric

\[
 S=J^TJ,\quad g=J^Tg_F,\quad
 d=-\frac{S^+g}{\sqrt{g^TS^+g}},\qquad \|Jd\|=1.
 \tag{8}
\]

**[exact]** Symmetry of every bad edge gives \(\langle A_d\rangle_{a^2}=0\).
Thus the usual extrapolated pure estimator is exactly \(2\langle A_d\rangle_m\), without a separately estimated variational term. It is not unbiased. With normalized \(a,\varphi\),

\[
 g_d-2\langle A_d\rangle_m
 =\sum_x(\varphi_x-a_x)^2 A_d(x)
 +2(Z-1)\langle A_d\rangle_m.
 \tag{9}
\]

The right side is quadratic in state error only when its weighted moments remain regular. A cosine close to one does not detect a factor-of-two error in an uncorrected mixed estimate.

At the restricted variational optimum, exact full sums give:

| Directional quantity, total-energy units | Value |
|---|---:|
| Pure FN derivative along normalized natural direction | -0.385850474 |
| Twice mixed derivative | -0.338314975 |
| Relative bias of twice mixed derivative | 12.32% |
| Standard deviation of twice mixed observable | 28.300512 |
| Independent-sample signal-to-noise | 0.0119544 |
| Mixed local-energy variance | 1.630470 |
| Mean sign-violating bond weight | 1.733290 |

The **uncorrected** mixed four-parameter gradient has cosine 0.9842 but relative error 0.5674. This is the deliberately broken estimator. The pure formula is independently checked against the 12,870-dimensional FN solve; its gradient differs by \(4.2\times10^{-14}\). Exact moments and reference checks are in `directional_reference.tsv`.

### Actual branching-walker check

`walker_gradient_check.py` and `gfmc_kernel.cpp` implement a discrete importance-sampled GFMC with stochastic moves and systematic branching/reconfiguration. Walkers are on exact symmetry orbits; this is an exact lumping of the requested invariant observables, not sampling from the exact pure distribution. They start from opposite configurations and undergo stochastic burn-in. The exact FN energy is used only as a reference shift; the exact eigenvector is not used to initialize or reweight walkers. The linear positive propagator has the same ground eigenvector as \(H_{\rm FN}\); finite forward length and population effects remain.

`restricted_walker_errors.tsv` records complete-vector cosine/error versus walker-generations, populations 1024 and 4096, four independent seeds, and forward lengths 0, 25, 100, 400 and 1200. At length 400 the deterministic projection bias is 0.493%; at 1200 it is below \(10^{-6}\), but descendant ESS is much worse. The zero-length mixed estimator retains its approximately 57% systematic vector error as sample count increases. The longer production check and its statistical assessment are tabulated separately below.

Four longer runs used 4096 walkers, 512 ancestor blocks per run, and forward lengths up to 400 (time 2.2343). They contain **3,414,114,304 walker-generations**, including burn-in, and **8,388,608 ancestor observations**. These are lookup-table CPU checks, not cost measurements of neural-network evaluation at 8×8.

| Forward steps | Pooled full-vector cosine | Pooled vector relative error | Directional estimate |
|---:|---:|---:|---:|
| 0, uncorrected mixed vector | 0.98664 | 0.55739 | twice mixed: -0.3453 ± 0.0118 |
| 25 | 0.94490 | 0.41226 | -0.2770 ± 0.0076 |
| 100 | 0.99605 | 0.14892 | -0.3465 ± 0.0088 |
| 400 | 0.99980 | 0.02046 | -0.3870 ± 0.0121 |

The exact directional derivative is -0.385850474. The vector columns at zero length use the deliberately broken **uncorrected** mixed estimator; the directional column separately uses twice mixed, as requested in the addendum. The broken vector's error persists with increasing sample count. Forward walking removes its systematic bias within statistical precision. At length 400 the pooled vector errors for 16, 64, 256 and 512 blocks per seed were 6.0%, 18.3%, 6.2% and 2.0%; stochastic convergence need not be monotone. `stochastic_convergence.tsv` gives the corresponding walker-generation counts.

The exact gate lines are:

```text
QUOTABLE: mixed2_direction = -0.345311 +- 0.012 (4 chains, series mode, chain agreement p 0.34)
QUOTABLE: forward_400_direction = -0.386955 +- 0.012 (4 chains, series mode, chain agreement p 0.58)
```

`stochastic_gradient_summary.tsv` contains the pooled table. `statistics_gate.txt` includes blocking, fifths and chain-agreement diagnostics; the inspected raw-series summaries are `mixed2_direction_traces.png` and `forward_400_direction_traces.png`. The statistical gate does not certify zero population bias. Populations 1024 and 4096 were checked in the shorter runs, but no zero-population-bias extrapolation is claimed. At length 1200, four short 4096-walker runs had only approximately 370–398 effective descendants per ancestor block: removing the remaining tiny projection bias increased their sampling noise.

### Distance from a fixed point and the 8×8 estimate

**[conditional]** Close to a smooth FN fixed point, let \(\varphi/a=1+\chi\). To leading order,

\[
 \mathrm{SNR}_{1}=
 \frac{|\langle A_d\rangle_m|}{\sqrt{\operatorname{Var}_m A_d}}
 \simeq |\rho(A_d,\chi)|\,\sigma_\chi
 \simeq |\rho|\frac{\sigma_{E_L}}{\Delta_{\rm eff}},
 \qquad \Delta_{\rm eff}\ge\Delta.
 \tag{10}
\]

The gap gives an upper bound on this signal-to-noise through the reduced resolvent, not a lower bound or an actual sample budget. If the directional observable has a nonzero limiting variance, its signal vanishes linearly with distance and the required independent samples grow as inverse squared distance. At larger deformations, near-zero configurations can make the variance strongly nonmonotone.

Exact moments along small deformations of the **unrestricted optimized 4×4 PP**, with the normalized natural direction recomputed at each point, give:

| Distance \(\|\phi-\psi\|\) | Pure directional slope | SD of twice-mixed observable | Per-sample SNR | Twice-mixed relative bias |
|---:|---:|---:|---:|---:|
| 0.0002172 | -0.0013066 | 127.83 | \(1.02\times10^{-5}\) | 0.0350% |
| 0.0004341 | -0.0026141 | 120.12 | \(2.17\times10^{-5}\) | 0.0705% |
| 0.0008670 | -0.0052324 | 108.10 | \(4.83\times10^{-5}\) | 0.1430% |
| 0.0017291 | -0.0104836 | 92.84 | \(1.13\times10^{-4}\) | 0.2944% |

The shrinking signal and persistent variance support the conditional near-fixed-point mechanism. Larger deformations are nonmonotone: at distance 0.00846 a small guide amplitude drives the SD to 819 and the SNR back down to \(6.44\times10^{-5}\). These full-sum diagnostics, not walker fits, are in `directional_snr_distance.tsv`. At 4×6 the SNR is 0.001276, but its much worse and unoptimized guide makes a size exponent from these numbers invalid.

Under finite correlation length and a normalized collective direction \(O_d\propto N^{-1/2}\sum_i o_i\), local force contributions can have variance of order one and signal of order \(\sqrt N\) times the local guide error. That estimate requires the globally perturbative regime \(N\delta_{\rm local}^2\ll1\); fixed per-site error as N grows need not remain in it. A closing gap, critical correlations or near-node tails invalidate that simple scaling. No universal deterioration or improvement with N follows solely from normalization.

For an 8×8 grade, accumulate the frozen directional score on the current and connected configurations, then measure \(\mu_A\), \(\sigma_A^2\), its autocorrelation and ancestry ESS. The number of independent contributions for relative precision \(\epsilon\) on twice the mixed signal is

\[
 n_{\rm eff}=\frac{\sigma_A^2}{\epsilon^2\mu_A^2}
 =\frac{1}{\epsilon^2\mathrm{SNR}_1^2}.
 \tag{11}
\]

For example, the restricted 4×4 exact moments imply approximately **700,000 independent contributions for 10% relative precision**, before population correlations and mixed-estimator bias. This is an exact-moment cost calculation, not an observed 8×8 budget.

The sign-violating weight supplies a useful additional diagnostic. Put
\(w_{xy}=C_{xy}\psi_y/\psi_x\ge0\), \(B_x=\sum_yw_{xy}\). **[exact]**

\[
 A_d(x)^2\le B_x\sum_yw_{xy}[O_d(y)-O_d(x)]^2.
 \tag{12}
\]

A grade can measure this upper second-moment bound if directional neighbour scores are added. **Local-energy variance and mean bad-bond weight alone do not determine the slope SNR**: they omit the directional differences, their correlation with the FN correction, relevant gaps and tail moments. No defensible numerical 8×8 overhead follows from the quantities supplied in the addendum.

One elementary reason is that the same guide and FN Hamiltonian can be embedded in tangent spaces aligned with, or orthogonal to, the FN slope. The energy variance and bad-bond weight remain unchanged while the in-form directional signal changes or vanishes. For implementation, \(A_d=\partial_d V_{\rm sf}\) is one directional derivative of the bad-bond potential, so a directional automatic-differentiation pass can avoid estimating all 2016 force components during the evaluation grade. Its actual evaluation overhead must be measured.

For an energy *difference* of interest \(\delta E\), a meaningful relative-cost comparison is

\[
 \frac{C_{\rm slope}}{C_{\rm energy}}
 \simeq\frac{c_A}{c_E}\frac{\tau_A}{\tau_E}
 \frac{\sigma_A^2/\mu_A^2}{\sigma_{E_L}^2/(\delta E)^2},
 \tag{13}
\]

with additional pure-projection or ancestry overhead if used. Comparing a slope's relative error to the relative error of the large extensive total energy is not comparable statistical quality. At an exact guide, local energy has zero variance while the raw \(A_d\) observable need not; a universal constant overhead is impossible even in principle.

**Recommendation for 8×8:** estimate twice the mixed force along one frozen, normalized direction as a directional diagnostic, with a tail-resolved variance and independent direction-selection/evaluation samples. Use forward-walking length and population checks, or converged correlated energy differences, to verify the sign of a proposed finite FN improvement. Do not treat the twice-mixed estimate as an unbiased objective gradient. The measurements here make raw long-forward-time full-vector estimation an unattractive default.

## 8. Transfer limits and explicit conjectures

1. **[Conjecture, p=0.55]** The first 16 adaptively selected bond-generated Hessian directions will capture at least 20% of the measured 8×8 *unresolved variational* residual. Refutation: independent evaluation with rank, tail and null controls gives an upper confidence bound below 20%. Exact completeness of the full block does not establish this compression claim.
2. **[Conjecture, p=0.25]** At least one of the tested inexpensive local feature blocks will capture at least 20% of the *unresolved FN slope* of the measured 8×8 state. Refutation: pure-validated FN score measurements put every block's upper confidence bound below 20%. The restricted 4×4 result makes this optimistic claim doubtful; the supplied 8×8 data do not measure it.
3. **[Conjecture, p=0.8]** Near the useful 8×8 endpoint, raw diagonal directional-force estimation will be limited by low-amplitude tails before the energy estimator is. Refutation: a grade shows stable force second moments, no low-amplitude dominance and slope cost comparable to the energy-difference cost in (13) over increasing sample sizes. This is not a measured cost multiplier.

The exact bond identity, the FN gradient formula, and the mixed-estimator bias identity do transfer to 8×8 under their stated support assumptions. The restricted family's 4.5% headroom, its concentration fractions, finite-growth rankings, the small-cluster tangent ranks and the stochastic cost numbers do not. The 4×6 guide is deliberately not an optimized size-matched comparison, so no numerical scaling exponent is inferred.

## 9. Artifacts and reproduction

The first pass uses `/scratch/a/A.Otaifi/astra/2026-12-15_j1j2_growth_rule/`; the addendum work uses `/scratch/a/A.Otaifi/astra/20261215_j1j2_growth_rule/`. The latter contains copies of the required first-pass arrays, all new endpoints, traces and logs. No GPU or cluster jobs were used; no files were deleted. Scripts reuse the sibling `saturation_check.py` and its checked Hamiltonian/projection helpers. The rectangular extension streams determinants and uses SciPy eigensolvers. The C++ file is a CPU walker/orbit helper, compiled into scratch; no external Python package was installed.

```bash
python3 restricted_growth_check.py --phase base
python3 restricted_growth_check.py --phase growth
python3 rectangular_point.py
python3 walker_gradient_check.py --guides restricted --prefix restricted_walker
python3 walker_gradient_check.py --guides restricted --prefix walker_long --populations 4096 --seeds 1201 1302 1403 1504 --lags 0 25 100 400 --blocks 512 --checkpoints 16 64 256 512
python3 walker_gradient_check.py --guides scale_0.001 scale_0.002 scale_0.004 scale_0.008 --prepare-only --prefix near_fixed
python3 walker_gradient_check.py --guides scale_0.02 scale_0.04 scale_0.08 scale_0.16 scale_0.32 --prepare-only --prefix distance
python3 review_tables.py
```

`THEORY_BEFORE_RUN.md` and `ADDENDUM_THEORY_BEFORE_RUN.md` record the pre-computation arguments. `addendum_verification.json` checks restricted derivatives, the exact quadratic determinant identity and a two-state stochastic branching control, including deliberately broken alternatives. The nearest prior walker script was `projects/j1j2/experiments/forward_walking_efn_gradient_exact4x4.py`; its branching/descendant method was extended here. `review_tables.py` reuses the project `quotable` helper for gates and plots. `manifest.json` hashes the scripts and tables.

Numerical optimization is not a proof of a global nonlinear minimum. The deliberately broken exchange sign, omitted Hessian contribution and uncorrected mixed-force controls expose load-bearing failures. No conclusion rests on treating a near-zero FN endpoint as a regular stationary point. The requested unrestricted 4×4 nonzero-residual/nonzero-gradient growth experiment is mathematically empty; the addendum's restricted fallback and the independent 4×6 point are explicitly distinguished throughout.
