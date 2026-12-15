# Saturation, identity-preserving growth, and the fixed-node objective

**Conclusion.** The supplied 8x8 rounds do not distinguish a representational limit from an unfinished fit. An exact copy can saturate because the Hamiltonian residual has left the form's tangent space; a truncated copy can approach precisely the same endpoint more slowly. Improving the variational energy and improving the fixed-node energy are different objectives. A fixed-node factor followed by ordinary overlap fitting does not resolve that difference. A target constructed from the actual fixed-node derivative does, locally.

This report answers Q1–Q3 with derivations followed by deterministic 4x4 checks. **Exact** labels an algebraic result or a globally solved linear problem; **conditional** states its assumptions; **numerical** means full configuration sums with finite solver tolerances; **conjecture** marks an extrapolation. The six nonlinear growth tests are explicitly small, specified families, not globally certified searches over arbitrary Jastrows, RBMs, or pair matrices. The fixed-node searches that approach guide zeros are reported as achieved energies, not falsely certified stationary minima.

## Numerical definitions and provenance

The model is exactly the requested periodic 4x4 square, 32 nearest-neighbor and 32 diagonal bonds, J1=1, J2=0.5, all 12870 zero-magnetization configurations. Translation, square point-group, and spin-flip projection reduce the invariant subspace to 107 orthonormal orbit states. Full-space checks independently validate this reduction, including a sign-changing guide. The ground energy is **E0/16 = -0.528620209462**. Unless explicitly marked as total, energies and gains in the tables are **per site**. Squared derivative scores use total-energy units.

The Hamiltonian builder is reused from `../astra_loop_principle_20261214/exact_check.py`; the sign-dependent fixed-node construction is new and independently checked against the full 12870-dimensional matrix. The calculation works in the Marshall gauge. Signs quoted for individual states are therefore relative to that gauge; counts of sign changes along a path are gauge independent after fixing the irrelevant overall phase.

All new calculations come from `saturation_check.py`. Raw small results are `prepare.json`, `loops.json`, `growth.json`, `factor.json`, `verification.json`, and `diagnostics.json`; their tabulations are listed below. Arrays and execution logs are under `/scratch/a/A.Otaifi/astra/2026-12-15_j1j2_saturation/`. `THEORY_BEFORE_RUN.md` contains the derivation written before the new numerical checks. There are no Monte Carlo samples, error bars, GPU runs, or cluster jobs here.

Two forms make the **true global overlap minimum** accessible, rather than confusing an optimizer's stopping flag with exact fitting:

* **Correlator form:** the projective span of `a` and `a C_NN`, where `a(x)=exp[-0.09 sum_NN sigma_i sigma_j]`, `sigma_i=2S_i^z`, and `C_NN=sum_NN sigma_i sigma_j/32`. All linear coefficients are free. This is a linear correlator factor, not an exponential Jastrow with an optimized exponent.
* **Pair-product form:** the symmetry projection of a singlet pairing determinant with `f(q)=f0+q E01`, where `E01` changes only the symmetric bond `(0,1)`. For any configuration, at most one entry of the up/down pairing submatrix changes; its determinant is affine in q. Hence the projected state is `P0+q P1`, including its projective limit at infinity. **This is a sign-moving pair-product family, with one active pair parameter, not a fully optimized pair matrix.** The initial matrix has distance-squared coefficients `(1,.22,-.13,.07,0)` on shells `(1,2,4,5,8)` plus `0.03` times a seeded symmetric normal matrix. The seed and exact ordering are in the script. Its poor energy is intentional evidence of a restricted stress test, not a useful 4x4 benchmark ansatz.

The determinant amplitude includes the fermionic ordering parity `(-1)^sum(up site indices)` before applying the Marshall transformation. All active coefficients are refitted; the frozen entries defining these forms are not training parameters. A normalized basis Q gives the global overlap fit `Q Q^T t / ||Q^T t||` by Cauchy–Schwarz. This certificate applies even when the fitted state changes signs.

The exact physical infidelity is also the protocol's importance-sampled infidelity: with `p=psi_old^2`, `u=t/psi_old`, and `v=psi_new/psi_old`, its overlap is `E_p[uv]^2/(E_p[u^2] E_p[v^2])`. The old weights cancel from the exact sum. This equivalence requires nonzero old-guide support wherever either new vector contributes; exact zeros and finite-pool tails require separate handling. Ordinary p-weighted relative-amplitude fitting is therefore not a different deterministic physical metric in these tests.

## Q1. Why the stored gains stop

### Paper argument

Let the normalized current state be psi, `E=<psi,H psi>`, residual `r=(H-E)psi`, and P the orthogonal projector onto the normalized-state tangent space. For c=0, absorb the irrelevant shift and scale into a target proportional to `psi-tau r`. For a regular, locally selected exact fit,

\[
 \delta\psi=-\tau P r+O(\tau^2),\qquad
 f=\frac{\|Pr\|^2}{\|r\|^2},\qquad
 D=\tau^2\|r\|^2+O(\tau^4),\qquad
 I_{\min}=\tau^2\|(1-P)r\|^2+O(\tau^3).
\]

**Conditional, small step:** the kept variational gain divided by the target gain is `f+O(tau)`. In a linear state subspace, **exactly at any finite tau**, `1-I_min/D=f`; the energy share still need not equal f.

The complete finite-step identity is useful precisely when this approximation fails. Choose the stored state's phase and write it as `(psi+v)/sqrt(1+v.v)` with `v.psi=0`. Then

\[
 E_{\rm stored}-E=
 \frac{2\langle r,v\rangle+\langle v,(H-E)v\rangle}{1+\|v\|^2},
 \qquad
 E_t-E=\frac{-2\tau\|r\|^2+\tau^2\langle r,(H-E)r\rangle}
 {1+\tau^2\|r\|^2}.
\]

**Exact:** their ratio determines the kept share, separating residual alignment from energy curvature. A share above one is possible; it is not an infidelity error.

The mechanisms and discriminating measurements are:

| Mechanism | Kept-share equation or prediction | Measurement that separates it |
|---|---|---|
| Residual outside the form | `K=f+O(tau)`; at regular saturation `Pr=0` while `||r||>0` | Project the residual onto a rank-controlled tangent basis; freeze the target and establish the best attainable overlap, then vary tau. |
| Incomplete fit / poor conditioning | If tangent mode j is learned by fraction l_j, `K=sum_j l_j a_j^2/||r||^2+O(tau)` | Fit-effort sweep on the same target, gradient norm, and overlap-loss Hessian spectrum. For local quadratic gradient descent, `l_j=1-(1-h lambda_j)^m`. |
| Finite-step curvature or nonlinear fitting | Use the exact two-term energy identity above | Measure both terms and repeat at smaller tau; compare the global finite fit with the local tangent prediction. A poor tangent score can miss a nonlinear escape. |
| Sampling, tails, or selection bias | For `v=-tau Pr+e`, the first-order share is `f-<r,e>/(tau||r||^2)`; the curvature term adds the second-order noise cost | Independent target-selection and evaluation pools; increasing sample size; verify rare-node support and effective sample sizes. A held-out overlap alone does not certify fixed-node accuracy. |
| Actual eigenstate approached | Both `||r||^2` and the target energy gain vanish; f need not vanish | Measure the variance separately from D. D also depends on the selected step size. |
| Objective mismatch | `Delta E_FN = g_FN.v+O(||v||^2)`, with no sign fixed by variational gain | Measure the actual FN derivative and independently reproject each stored guide. |

Here `a_j` are residual components in orthonormal tangent directions. For truncated fitting,

\[
 \frac I D=1-f+\frac{\sum_j(1-l_j)^2a_j^2}{\|r\|^2}+O(\tau).
\]

In particular, retaining a fraction eta of the optimal tangent displacement gives **K approximately eta f**, whereas **1-I/D approximately eta(2-eta)f**. Thus `I/D` cannot by itself separate capacity, fit effort, and kept energy. At a local minimum, zero-mean parameter noise also raises the mean energy by `tr(Hessian Cov(delta theta))/2`; near saturation this can hide a small deterministic gain.

**Interpretation of the supplied 8x8 data:** `1-I/D` changes approximately `.94 -> .61 -> .35`, whereas the kept shares are `.99 -> .85 -> .22–.31`. These are neither a proof of insufficient capacity nor a proof that more fitting will work. The growing relative copying error is clear; its cause is not. The decisive comparison is a frozen-target fit-effort curve together with the tangent residual fraction and the finite-step energy decomposition. A positive residual variance with vanishing projected residual identifies a regular variational endpoint. That endpoint need not minimize FN energy.

### Exact 4x4 fit versus truncated fit

The target's full Rayleigh quotient is minimized over tau >= 0, including infinity, by a two-dimensional generalized eigenproblem. Each trajectory starts from the same specified coefficient vector `(0.8,0.6)` in its orthonormal basis. The truncated fit takes one underrelaxed steepest-direction step, moving **20% of the geodesic distance** to the global overlap optimum. This is a controlled finite fit effort, not a claim about a particular neural-network optimizer's learning rate.

<!-- BEGIN q1_endpoints -->
| Form | Fit | Rounds | Evar/N | EFN/N | Absolute Ritz error (total) | Sign changes accumulated |
|---|---|---|---|---|---|---|
| Correlator | exact | 15 | -0.465438476 | -0.492891864 | 2.66e-15 | 74 |
| Correlator | truncated | 102 | -0.465438476 | -0.492891864 | 1.78e-15 | 74 |
| Pair product | exact | 47 | -0.281546633 | -0.417013869 | 1.78e-15 | 8126 |
| Pair product | truncated | 231 | -0.281546633 | -0.417013869 | 2.66e-15 | 8126 |
<!-- END q1_endpoints -->

Both exact and truncated loops converge to the **same globally certified Ritz ground state in their form**. They also cross guide sign boundaries. Finite truncation delays saturation; it does not remove this form's residual. The final projected residuals are below `2e-10` in total-energy units, while the unprojected target remains nontrivial.

<!-- BEGIN q1_rounds -->
| Form | Fit | Round | D | I/D | f | Kept share K |
|---|---|---|---|---|---|---|
| Correlator | exact | 1 | 0.33507 | 0.45357 | 0.54643 | 1.01141 |
| Correlator | exact | 3 | 0.13057 | 0.98211 | 0.01789 | 0.01991 |
| Correlator | exact | 15 | 0.11777 | 1.00000 | 0.00000 | 0.00000 |
| Correlator | truncated | 1 | 0.33507 | 0.81335 | 0.54643 | 0.20670 |
| Correlator | truncated | 3 | 0.30292 | 0.77877 | 0.64838 | 0.23554 |
| Correlator | truncated | 102 | 0.11777 | 1.00000 | 0.00000 | -0.00000 |
| Pair product | exact | 1 | 0.39712 | 0.96339 | 0.03661 | 0.09738 |
| Pair product | exact | 3 | 0.46012 | 0.86456 | 0.13544 | 0.27217 |
| Pair product | exact | 47 | 0.29369 | 1.00000 | 0.00000 | 0.00000 |
| Pair product | truncated | 1 | 0.39712 | 0.98689 | 0.03661 | 0.01556 |
| Pair product | truncated | 3 | 0.41823 | 0.97912 | 0.05852 | 0.02463 |
| Pair product | truncated | 231 | 0.29369 | 1.00000 | 0.00000 | -0.00000 |
<!-- END q1_rounds -->

Here K is the actually kept variational share, and f the tangent residual fraction. Complete trajectories, including optimizer regret, sign changes, the step size, and the two energy terms, are in `q1_rounds.tsv` and `loops.json`.

The following small-step control checks the truncated-fit equation independently of the optimal finite target:

<!-- BEGIN q1_local -->
| Form | eta | Predicted K | Measured K | Predicted 1-I/D | Measured 1-I/D |
|---|---|---|---|---|---|
| Correlator | 1.0 | 0.5464322 | 0.5465012 | 0.5464322 | 0.5464322 |
| Correlator | 0.2 | 0.1092864 | 0.1092956 | 0.1967156 | 0.1967156 |
| Pair product | 1.0 | 0.0366127 | 0.0366170 | 0.0366127 | 0.0366127 |
| Pair product | 0.2 | 0.0073225 | 0.0073229 | 0.0131806 | 0.0131806 |
<!-- END q1_local -->

All rows use tau=`1e-4`. The exact fitting certificate is analytic; numerical tests verify its implementation. The deliberately incorrect identity `K=1-I/D` fails on the truncated control.

## Q2. Growing the form while preserving its current state

### (a) What can actually be ranked on paper?

Let J denote the old normalized-state tangent columns and Z the new columns at the identity embedding. Remove the old tangent and the state itself:

\[
 W=(1-P_{\{\psi,J\}})Z,\qquad
 A_V=\|P_W\,2(H-E)\psi\|^2.
\]

**Exact first-order trust-region theorem, conditional on a regular differentiable embedding:** among new displacements with physical Hilbert norm epsilon, the largest first-order variational decrease is `epsilon sqrt(A_V)`. Proof: minimize the linear functional `g.v` over the radius-epsilon ball in range(W), using Cauchy–Schwarz. Orthogonalizing against old directions prevents scoring a duplicate parameter as new capacity. The score is invariant under nonsingular reparameterization. At a nonstationary old state, the full enlarged tangent score is the old score plus this incremental score.

For fixed-node energy, let `C_xy=H_xy` on sign-violating edges, zero otherwise; `lambda=E_FN`, and phi be the normalized ground state of `H_FN[psi]`. Inside a nonzero-guide sign chamber with a simple ground eigenvalue,

\[
 \gamma_x=\frac{\partial\lambda}{\partial\log|\psi_x|}
 =\psi_x\sum_y C_{xy}\frac{\phi_y^2}{\psi_y}
 -\phi_x^2\sum_y C_{xy}\frac{\psi_y}{\psi_x},\qquad
 g_F(x)=\gamma_x/\psi_x,\qquad A_F=\|P_Wg_F\|^2.
\]

**Conditional:** the same theorem gives a local FN decrease `epsilon sqrt(A_F)`. This requires the FN state, or an unbiased estimate of its **pure** probability phi squared. Standard mixed FN walkers do not directly supply it. At a sign crossing, a node, or an eigenvalue degeneracy, the differentiability assumptions require separate treatment. The lattice FN energy depends on amplitude ratios as well as signs; the underlying variational bound is established by [ten Haaf et al.](https://arxiv.org/abs/cond-mat/9412037).

**There is no general theorem that these local scores rank fully reoptimized finite gains.** Curvature, inactive parameters, sign changes, and different distant minima can change the order. Under a positive local Hessian, the quadratic estimate is `g^T B^{-1}g/2`; after relaxing old parameters B is the appropriate Schur complement. If the enlarged family really is a linear state span, its lowest Ritz eigenvalue gives the exact finite variational optimum. For one added normalized direction and a frozen old vector the gain is `[sqrt((a-E)^2+4b^2)-(a-E)]/2`, with `a=<z,Hz>` and `b=<z,r>`. If all old coefficients relax, diagonalize the entire enlarged block. FN has no analogous fixed Ritz matrix: its operator changes with the guide.

The construction is related to residual-driven Rayleigh–Ritz/Davidson basis enrichment ([numerical eigensolver reference](https://www.netlib.org/utk/people/JackDongarra/etemplates/node402.html)) and gradient-selected adaptive ansätze such as [ADAPT-VQE](https://arxiv.org/abs/1812.11173). Orthogonal matching pursuit has the analogous exact least-squares reduction `|<r,z>|^2/||z||^2` after removing the old span. Those are connections to a mathematical structure; sparse-recovery or quantum-circuit convergence claims do not automatically apply to these nonlinear FN guides. The trust-region statement and its proof above are the precise theorem being used here.

There are two important singular embeddings:

* A real spin-flip-even hidden unit starts as `cosh(w.sigma)=1+(w.sigma)^2/2+...`. At w=0 **every ordinary new derivative vanishes**. Its quadratic tangent cone can nevertheless improve the state. If z is its quadratic direction after removing the old tangent, the feasible score is `max(0,-g.z)^2/||z||^2`: the quadratic coefficient is nonnegative, so replacing this by an unrestricted squared correlation can rank an uphill direction as useful.
* In `psi+lambda P(f)`, f is inactive at lambda=0. One must specify or optimize the seed P(f), or rank its attainable cone; evaluating all derivatives at one arbitrary zero gate is not a family-wide criterion.

### (b) The six specified growth tests

Every row starts at the same pair-product Ritz endpoint. Its energies are given in Q1. Every previously active parameter is reoptimized. The candidate definitions are deliberately explicit so that this comparison is reproducible:

| Candidate | Exact tested family and identity point |
|---|---|
| Longer-range Jastrow | `(P0+q P1) exp(eta C_2)`, `C_2=sum_(distance^2=4) sigma_i sigma_j/16`; eta=0. |
| Plaquette correlator product | `(P0+q P1) exp(eta C_square)`, `C_square=sum_square product_(four corners) sigma/16`; eta=0. This chooses the even plaquette option: a fully spin-flip-projected odd three-spin derivative would vanish. |
| One RBM hidden unit | Space-group projection of `(P0+q P1) cosh(sum_(i in {0,1,4,5}) w_i sigma_i)`; all four w=0. Other visible weights and hidden bias are fixed zero. This is one local hidden unit **before** symmetry projection. |
| Second pair product | `P0+q P1+lambda(P2+r P3)`, represented by linear coordinates `(q,lambda,lambda r)` and their closure; lambda=0. P2/P3 use the specified second pairing seed and one variable bond. |
| Site-dependent backflow | Project the determinant of `A_sigma f(q) A_sigma^T`, where `A=I+beta T`, only row 0 of T is nonzero, and `T_0j=1_(j NN 0) sigma_0 sigma_j/4`; beta=0. This is configuration-dependent orbital backflow, not a mere external scalar factor. |
| Explicit Lanczos | `(1+a H)(P0+q P1)`; a=0, including the projective limit a=infinity. |

Jastrow and plaquette eta are in `[-8,8]`; the four RBM weights are in `[-4,4]`. These bounds define the reported compact tests, and an endpoint at a bound is identified below. Backflow and Lanczos use an angular coordinate spanning their complete projective one-parameter family, including infinity. The original q is eliminated by unrestricted exact two-vector Ritz minimization in the variational profile checks. Scalar profiles use 801 grid points with all detected minima polished; RBM uses multiple profile starts. The second-PP variational optimum has a full four-vector Ritz certificate. Nonlinear profile checks are numerical global-search checks, not mathematical certificates. The additional FN searches restrict q and the two linear second-PP coefficients to `[-50,50]`; a search-box hit is an achieved improvement, not convergence in the unrestricted family.

The next table reports **positive gains** relative to the common old guide. Both energies in the last two columns are evaluated at the **fully reoptimized variational endpoint**. Scores use total energies and physical Hilbert distance, hence have units J1 squared, not per-site energy.

<!-- BEGIN q2_growth -->
| Added piece | A_V (total-energy squared) | A_F (total-energy squared) | Gain Evar/N at Evar fit | Gain EFN/N at Evar fit | Evar endpoint |
|---|---|---|---|---|---|
| Long-range Jastrow | 3.8555 | 0.4430 | 0.0219896 | 0.0064169 | interior |
| Plaquette | 1.2734 | 0.4197 | 0.0440239 | 0.0088044 | interior |
| One RBM unit | 0.0000; cone 20.4196 | 0.0000; cone 0.5673 | 0.0764457 | 0.0118810 | bound |
| Second PP | 13.4393 | 2.2301 | 0.0548638 | 0.0096484 | interior |
| Backflow | 1.3566 | 0.3148 | 0.0084606 | -0.0075575 | interior |
| Lanczos | 32.6326 | 19.2101 | 0.1151266 | 0.0378582 | interior |
<!-- END q2_growth -->

<!-- BEGIN q2_order -->
**Ordinary variational-score order:** Lanczos > Second PP > Long-range Jastrow > Backflow > Plaquette > One RBM unit.

**With the RBM cone score:** Lanczos > One RBM unit > Second PP > Long-range Jastrow > Backflow > Plaquette.

**Measured variational-gain order:** Lanczos > One RBM unit > Second PP > Plaquette > Long-range Jastrow > Backflow. **Neither score orders every finite gain correctly.**

**Ordinary FN-score order:** Lanczos > Second PP > Long-range Jastrow > Plaquette > Backflow > One RBM unit.

**Measured FN-gain order after variational reoptimization:** Lanczos > One RBM unit > Second PP > Plaquette > Long-range Jastrow > Backflow.

**Achieved FN-gain order after FN-directed reoptimization:** Lanczos > Plaquette > Long-range Jastrow > Second PP > One RBM unit > Backflow. This last order concerns achieved energies, with the convergence qualifications in the next table.
<!-- END q2_order -->

A positive real multiplicative factor preserves signs when the old parameters are frozen; optimizing q can still move signs. The backflow row is an explicit counterexample to preserving FN improvements merely by keeping variational improvements. The singular RBM example demonstrates why ordinary identity-point gradients alone are insufficient. Its cone score uses a deterministic direction search, not a certified maximum over every possible hidden unit.

For completeness, all active parameters were also optimized **directly for FN energy**, using the exact Hellmann–Feynman derivative, multiple starts, incumbent-preserving descent, and derivative-free polishing near cusps. These are achieved finite-guide endpoints in the declared domains. `node` means the smallest normalized orbit amplitude is below `1e-7`; such rows are not claimed to be smooth stationary minima. `bound` means an imposed parameter bound is active. The reported projected gradient removes outward derivatives at those bounds.

<!-- BEGIN q2_fn -->
| Added piece | Gain Evar/N at FN fit | Gain EFN/N at FN fit | Projected gradient | Min orbit amplitude | FN search status |
|---|---|---|---|---|---|
| Long-range Jastrow | -0.0236689 | 0.0233377 | 5.72e-10 | 7.33e-08 | bound, node |
| Plaquette | -0.0306465 | 0.0260346 | 4.94e-09 | 1.29e-07 | interior stationary |
| One RBM unit | 0.0761506 | 0.0125298 | 4.33e-09 | 3.13e-10 | bound, node |
| Second PP | 0.0519289 | 0.0134673 | 1.01e+00 | 1.02e-13 | node, not stationary |
| Backflow | -0.0293174 | 0.0059260 | 3.21e-05 | 3.58e-07 | bound, not stationary |
| Lanczos | 0.0910968 | 0.0458934 | 5.07e-02 | 1.26e-13 | node, not stationary |
<!-- END q2_fn -->

Local scores correctly predict infinitesimal decreases under their assumptions; finite directional checks are in `criterion_directions.tsv`. A ranking of the unknown global FN minima is **not established** by the node-limited rows. This is an identified limitation of the stronger FN-minimization comparison, rather than evidence for the wrong fixed-point equation.

### (c) Does greedy growth preserve previous gains, and where does it stop?

**Exact set-inclusion theorem:** if `F_k` is contained in `F_(k+1)`, then the infimum of either selected objective over the enlarged set cannot increase. A practical optimizer inherits this guarantee only if it keeps the old state as an incumbent and accepts by that **same objective**. For a state-preserving embedding, there is no representational cost to retaining the incumbent.

Consequently, Evar-based growth can guarantee monotone Evar, but not monotone EFN. EFN-based acceptance can guarantee monotone EFN, but not monotone Evar. Both can be retained by accepting only candidates that improve both, at the cost of rejecting useful FN-only directions. Infidelity minimization alone supplies neither finite-step energy guarantee.

Greedy tangent growth stops when the residual has no component in any regular available candidate direction, when fitting/estimation fails, or when an eigenstate is reached. Dictionary-stationarity does not prove a global minimum, a ground eigenstate, or exhaustion of singular/finite additions. In a finite Hilbert space, exhaustive nested linear enlargement eventually reaches the ground state if it spans that state and Ritz solves are exact. No such completeness statement has been shown for a fixed number of the nonlinear pieces tested here.

### (d) What is plausible beyond 4x4?

**Conjecture, with structural reasons:** a density of finite-range correlators or local backflow pieces is a more credible route to extensive improvements than keeping only a fixed number of global correction terms. This is not a numerical ranking for the 8x8 guide.

| Piece | Locality, size consistency, and evaluation cost |
|---|---|
| Two-body Jastrow | Finite-range factors can factorize between disconnected subsystems and have cheap local updates; a dense kernel uses O(N squared) pair data. Positive real factors cannot directly repair signs. Long-distance correlations may require a range that grows. |
| Plaquette correlators | A product over O(N) fixed-size neighborhoods is locally extensive; only nearby factors change after a local exchange. It can systematically add higher local correlations. Positive factors retain the base sign structure. [Correlator-product states](https://arxiv.org/abs/0907.4646) provide the established representation, not a guarantee of success here. |
| RBM units | A finite density of local or convolutionally tied hidden units can represent extensive correlations at O(N) factor-evaluation cost for fixed receptive fields. One dense hidden unit coupling disconnected regions does not automatically factorize. The symmetry-projected single local unit tested here is not a tiled thermodynamic ansatz. [Carleo–Troyer](https://arxiv.org/abs/1606.02318) establishes the representation. |
| Pair-product sums | They can change signs and add a qualitatively different global component. Fresh determinant evaluation is O(K N cubed) for K terms, before symmetry factors; cached low-rank updates can be cheaper. A fixed-K sum is not generally size consistent: independent sums on separated fragments require product combinations whose count grows. |
| Local backflow | Configuration-dependent orbitals can change signs; finite-range block-local constructions can factorize on disconnected subsystems. Cheap determinant updates require only finitely many rows/columns to change per exchange, which must be checked for the actual projected implementation. The present one-site example proves no large-system speedup. [Lattice backflow work](https://arxiv.org/abs/1102.3017) is relevant background but treats Hubbard charge configurations, not this exact spin construction. |
| One explicit Lanczos parameter | It supplies the entire current Hamiltonian residual, so it is an excellent local variational direction. A fixed-degree global polynomial is not size consistent: `(1+a(H_A+H_B)) psi_A psi_B` lacks the product term present in separately improved fragments. Evaluating one H action visits O(N) connected configurations; evaluating its energy involves further Hamiltonian actions. Under extensive second and third connected moments, one-step total gain grows only as O(square-root N), not O(N). [Sorella](https://arxiv.org/abs/cond-mat/0009149) explains statistical Lanczos/SR constructions; their success does not remove this fixed-degree limitation. |

## Q3. The fixed-node factor at the c=0 endpoint

### (a) Its paper equation and measured direction

The protocol's verbal Jacobi factor needs a convention. Here it is the earlier consult's convention, with the **actual current FN energy** in the denominator:

\[
 K_x=-\sum_{y:\mathrm{kept}}H_{xy}\psi_y/\psi_x,\quad
 V_x=\sum_{y:\mathrm{sf}}H_{xy}\psi_y/\psi_x,\quad
 j_x=\frac{K_x}{H_{xx}+V_x-\lambda},\quad
 t\propto j^c(1-\tau(E_L-E))\psi.
\]

Both K and the denominator are checked positive. For each c, tau minimizes the **full target's** variational energy. Selection of c includes zero and is restricted to the explicitly stated interval `[0,2]`. Substituting Evar for lambda in the denominator is a different map, potentially with denominator poles; these numerical conclusions concern the specified map.

For logarithmic derivatives `O=partial log|psi|/partial theta`, p=psi squared, and relative target w, the ordinary overlap force is `b=Cov_p(O,w)` with metric `S=Cov_p(O,O)`. Its damped FN slope is

\[
 \left.\frac{dE_{FN}}{d\eta}\right|_{0}
 =\nabla_\theta E_{FN}^{T}S^+b.
\]

**Exact first derivative, conditional on regularity:** its sign is unrestricted. Variational stationarity only sets `Cov_p(O,E_L)=0`. A full-space downhill direction can project uphill; even a projected downhill tangent can overshoot in a finite copy.

For the slope table, fix the irrelevant target scale by `E_p[w]=1`, equivalently use the displacement `t/<psi,t>-psi`. The slopes refer to damping that displacement at zero; the finite-energy column instead uses the complete undamped overlap fit.

<!-- BEGIN q3_factors -->
| Form | c | Full-space FN slope/N | Projected FN slope/N | Finite Delta EFN/N | Sign changes |
|---|---|---|---|---|---|
| Correlator | 0.0 | -0.0219570 | 0.0000000 | -0.0000000 | 0 |
| Correlator | 0.05 | -0.0222868 | 0.0000174 | 0.0000174 | 0 |
| Correlator | 0.2 | -0.0232274 | 0.0000692 | 0.0000694 | 0 |
| Correlator | 0.8 | -0.0261421 | 0.0002665 | 0.0002701 | 0 |
| Correlator | 1.0 | -0.0267795 | 0.0003253 | 0.0003305 | 0 |
| Correlator | 2.0 | -0.0279655 | 0.0004997 | 0.0005115 | 0 |
| Pair product | 0.0 | -0.1766392 | 0.0000000 | -0.0000000 | 0 |
| Pair product | 0.05 | -0.1975427 | -0.0003346 | -0.0002284 | 0 |
| Pair product | 0.2 | -0.2744198 | -0.0014684 | -0.0001371 | 64 |
| Pair product | 0.8 | -0.5217181 | -0.0044375 | 0.0020587 | 224 |
| Pair product | 1.0 | -0.3749874 | -0.0030028 | 0.0008651 | 64 |
| Pair product | 2.0 | -1.8648906 | -0.0109189 | 0.0082822 | 256 |
<!-- END q3_factors -->

Positive Delta EFN means **worse**. The correlator form projects every listed positive-c proposal uphill in FN. The sign-changing PP form initially benefits from sufficiently small c, but its finite c=0.8 round is worse despite a downhill infinitesimal projected direction. The result therefore does not inherit the earlier fixed-sign examples' uniform direction of change.

<!-- BEGIN q3_selected -->
| Form | Selected c in [0,2] | Target Evar/N | Stored Delta Evar/N | Stored Delta EFN/N |
|---|---|---|---|---|
| Correlator | 2.000000 | -0.5027415 | 0.0000779 | 0.0005115 |
| Pair product | 0.472643 | -0.4177278 | 0.0009576 | 0.0014118 |
<!-- END q3_selected -->

The target-energy selection improves the target while **worsening the stored FN energy** in both forms. Selecting c by the target's variational energy is not a selection principle for stored FN improvement.

### (b) Direct FN descent and FN-ranked growth

<!-- BEGIN q3_descent -->
| Form | Method | Evar/N | EFN/N | FN gain/N | FN force norm |
|---|---|---|---|---|---|
| Correlator | c=0 endpoint | -0.465438476 | -0.492891864 | 0.000000000 | — |
| Correlator | Direct HF descent | -0.458520427 | -0.495567776 | 0.002675913 | 1.03e-15 |
| Correlator | HF-target + overlap fit | -0.458520427 | -0.495567776 | 0.002675913 | 1.03e-15 |
| Pair product | c=0 endpoint | -0.281546633 | -0.417013869 | 0.000000000 | — |
| Pair product | Direct HF descent | -0.281507418 | -0.417319775 | 0.000305906 | 8.12e-16 |
| Pair product | HF-target + overlap fit | -0.281507418 | -0.417319775 | 0.000305906 | 8.12e-16 |
<!-- END q3_descent -->

Direct FN descent starts at precisely the same c=0 endpoints used above. Both forms have a lower attainable FN energy than the variational endpoint. Scanning every known sign chamber of these one-dimensional projective forms finds the same lowest energy numerically, with interior minima; this is a numerical global cross-check, not an interval-arithmetic proof. The first-order FN-ranked new piece among the six is explicit Lanczos; its achieved FN gain is shown in Q2 alongside all other pieces. Those enlarged-form gains should be compared with the same-form descent here, not attributed entirely to growth when old FN gradients were already nonzero.

### (c) A copy rule with the correct FN fixed-point equation

**Conditional construction:** use the converged FN state to calculate gamma, then fit the infinitesimal physical target

\[
 t_\eta=\psi-\eta\,\gamma/\psi,
 \qquad w_\eta=1-\eta\,\gamma/p.
\]

Its ordinary p-weighted relative-amplitude overlap force is exactly `-eta grad_theta lambda`, since `sum gamma=0`. Therefore

\[
 \dot\theta=-S^+\nabla_\theta\lambda,\qquad
 \dot\lambda=-\nabla_\theta\lambda^T S^+\nabla_\theta\lambda\le0,
 \qquad \boxed{\sum_x O_k(x)\gamma_x=0\quad\text{for all }k.}
\]

This is the form's **FN stationary equation**, not its variational stationary equation. A finite target/refit needs an FN line search. The construction guarantees a stationary point under ordinary smooth-descent assumptions, **not the global FN minimum of an arbitrary nonlinear form**. At a node one needs a nonsmooth/one-sided or finite-step treatment. On the two regular 4x4 endpoint tests, exact overlap projection of this target and direct projected HF descent reach the same FN minimum, as the preceding table shows.

The useful role of the converged FN state is to supply **phi squared in the derivative**. Copying phi itself into a restricted form gives a different force, as does copying one Jacobi ratio. An approximate positive Jacobi density can provide a proposal, but replacing phi squared changes the stationary equation unless it is accurate enough in the relevant derivative directions. Replacing it by psi squared makes the exact edge-gradient expression vanish identically; the deliberately broken control detects this error. Replacing it by mixed walkers is also not justified by this derivation.

In unrestricted state space, exact replacement by phi has the useful bound `E_FN[phi] <= Evar[phi] <= E_FN[psi] <= Evar[psi]`. An arbitrary approximation to phi stored in a restricted form does not inherit that chain. Thus neither this theorem nor the one-sweep factor supplies the missing restricted FN gradient.

## Verification, reproduction, and what does not transfer

<!-- BEGIN verification -->
| Check | Result |
|---|---|
| Verification gate | PASS |
| Independent full-space ground-energy discrepancy | 1.95e-14 |
| Full-space ground residual | 2.03e-13 |
| Affine pair-product identity error | 3.43e-16 |
| Worst candidate Jacobian finite-difference error | 6.21e-10 |
| Worst exact FN gradient vs five-point derivative | 1.64e-09 |
| Worst full-space FN operator reconstruction error | 3.20e-12 |
| Worst full-space FN eigen residual | 6.97e-15 |
| Worst growth-endpoint FN eigen residual | 6.20e-15 |
| Finite-step energy identity error | 4.32e-15 |
| Exact-fit identity 1-I/D=f error | 7.52e-15 |
| Local score directional slope error at epsilon=1e-6 | 5.54e-05 (finite-step truncation) |
| All reported growth endpoints obey E0 <= EFN <= Evar | PASS |
| Broken frozen sign graph: energy error | -33.24097 |
| Broken guide-density force vs correct force | 2.56e-17 vs 0.630280 |
| Broken K=1-I/D control: discrepancy | 0.020054 |
<!-- END verification -->

The test deliberately breaks three things: it freezes the old sign-violating graph across sign changes, substitutes guide probability for pure FN probability, and equates finite/truncated energy retention with `1-I/D`. Each corresponding check fails on its broken version. A shift-invert dense solve protects small FN eigenvalues from the large positive potentials near guide zeros. Full-space residuals and the independently rebuilt operator, not optimizer success flags, validate the quoted energies.

Reproduce on CPU from this directory:

```bash
python3 saturation_check.py --phase all --scratch /scratch/a/A.Otaifi/astra/2026-12-15_j1j2_saturation
python3 write_tables.py
```

`write_tables.py` updates the marked tables in this answer and writes `q1_endpoints.tsv`, `q1_rounds.tsv`, `q1_local.tsv`, `q2_growth.tsv`, `q2_fn.tsv`, `q2_endpoint_checks.tsv`, `criterion_directions.tsv`, `q3_factors.tsv`, `q3_descent.tsv`, and `manifest.json`. The manifest identifies input and script hashes, environment versions, and the scratch path. Intermediate optimizer attempts and their failures are retained in the JSON/log record. Two implementation issues found before final validation—a missing reloaded normalization scalar and an inadequate near-node eigensolver—were corrected; preliminary outputs are not used as final evidence.

Primary literature records were checked directly. The local paper-search wrapper did not return its tool schema; the cited primary arXiv/publisher records were used instead. No external model or Slurm-backed consultation was invoked.

What **does not transfer** from this check:

1. The endpoint energies, gain sizes, and ordering of six deliberately small candidate families do not predict the full 2016-parameter projected 8x8 pair product. The PP base here is particularly poor.
2. The exact-fit certificates exploit linear-in-state forms. They do not certify a practical nonlinear Pfaffian refit, nor does the RBM identity-point calculation address every useful initialization.
3. Full sums, exact FN states, pure probabilities, and exact new-guide acceptance are available here. Their large-system cost, sampling variance, population bias, and rare-node errors remain untested.
4. Smooth first-order statements are chamber-local. Large-system sign changes, near-zero amplitudes, singular parameterizations, and nonlinear escapes can invalidate a naive tangent ranking. Node-limited optimization results are not global minima.
5. Preserving an incumbent is algebraically easy, but extensive, size-consistent growth and cheap symmetry-projected determinant updates are separate requirements. One added local piece or one global Lanczos correction does not establish them.

**Scientific recommendation:** diagnose the next frozen 8x8 target by projected residual, finite-step energy terms, and a fit-effort curve. If the objective is lower fixed-node energy, use the actual FN derivative to score new directions or to accept finite proposals. Adding an identity-preserving piece is compatible with retaining old gains; selecting it by ordinary copy accuracy or target variational energy is not an FN guarantee.
