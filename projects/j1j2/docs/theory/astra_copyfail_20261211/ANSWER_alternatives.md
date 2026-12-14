# Alternatives to repeated copying: second opinion

2026-12-11. The independent starting position is preserved, unchanged, in [INDEPENDENT_alternatives.md](INDEPENDENT_alternatives.md). This answer incorporates items 57, 59 and 60 and their toys. All new computations were CPU checks in this directory; no production training, 6×6 eigensolve, cluster job, deletion, or external project edit was performed.

**Recommendation:** put an exact-table assessment of the *storable amplitude correction* ahead of repairing the determinant-sum fit. I now agree with that ordering in item 60, but for a stronger reason than its empirical sign-cost estimate. The archived 6×6 numbers imply that unrestricted amplitude optimisation can remove **at least 56.96%** of the network's fixed-node error, and **at least 61.05%** after symmetrisation. These are bounds, not extrapolations from 4×4. What remains unproved is whether a bounded factor of fixed evaluation cost can capture this opportunity, whether the proposed walker-free direction points toward it, and whether training it beats the controls at equal total cost.

I do **not** accept that the surrogate is an asymptotic approximation to the exact ground-state FN gradient merely because it comes from short-time projection; that amplitude optimisation costs nothing; or that exact FN iteration necessarily finds the amplitude-only optimum. The checks below break those stronger claims.

## 1. Fixed signs: what the optimum actually is

Use a real guide \(\psi=S a\), \(a_x>0\), \(S=\operatorname{diag}(s_x)\), and set \(A=SHS\). Amplitudes are normalised unless otherwise stated. Work on a specified Hilbert-space sector; exact guide zeros require an explicit support convention. Write \(F_a=S H_{\rm FN}[\psi]S\). For off-diagonal \(A_{xy}>0\) the edge is blocked, and

\[
(F_a)_{xy}=\min(A_{xy},0),\qquad
(F_a)_{xx}=H_{xx}+\sum_{y:A_{xy}>0}A_{xy}\frac{a_y}{a_x}.
\]

Let \(B_a=F_a-A\). The useful exact identities are

\[
B_a a=0,\qquad
v^TB_av=\sum_{\{x,y\}:A_{xy}>0}A_{xy}a_xa_y
\left(\frac{v_x}{a_x}-\frac{v_y}{a_y}\right)^2\geq0.
\tag{1}
\]

They give \(E_0\leq E_{\rm FN}[Sa]\leq E_{\rm VMC}[Sa]\), the lattice fixed-node variational bound. [ten Haaf et al.](https://arxiv.org/abs/cond-mat/9412037)

Define the **sign-constrained variational optimum**

\[
E_s=\min_{a\geq0,\ \|a\|=1}a^TAa.
\tag{2}
\]

The closed orthant matters: its minimiser may have zeros. If “those signs” requires every amplitude strictly positive, replace the minimum by an infimum; its value is unchanged. My answer to the optimum question is

\[
\boxed{\inf_{a>0}E_{\rm FN}[Sa]=E_s.}
\tag{3}
\]

**Proof.** Choose a nonnegative ground vector \(u\) of \(F_a\). Equation (1) gives
\(E_{\rm FN}[Sa]=u^TF_au\geq u^TAu\geq E_s\).
Conversely, \(E_{\rm FN}[Sa]\leq a^TAa\) for each normalised positive \(a\); approximate any minimiser of (2) by positive vectors. Thus the globally optimal FN value is **equal** to the best variational value with these signs, neither strictly better nor worse. This does not assert equality for an arbitrary guide or an arbitrary fixed point.

Mathematically, (2) is a cone-constrained Rayleigh quotient, or smallest Pareto eigenvalue. Its necessary conditions are

\[
a\geq0,\quad Aa-E_sa\geq0,\quad
a^T(Aa-E_sa)=0,\quad\|a\|=1.
\tag{4}
\]

Equivalently, \(E_s=\sup\{\lambda:A-\lambda I\text{ is copositive}\}\). The minimum exists by compactness, but need not be unique. Complementarity conditions alone do not certify its global optimality. This is a known problem in constrained numerical linear algebra and copositive optimisation; see Hiriart-Urruty–Seeger, equation (1), Theorem 4.3 and Proposition 4.4. [Primary paper](https://www.math.univ-toulouse.fr/~jbhu/Copositivity_SIREV.pdf)

### A self-consistent guide is not automatically this optimum

At a strictly positive self-consistent guide, \(a=u(F_a)\). Therefore

\[
Aa=F_aa=\lambda a.
\tag{5}
\]

It is an eigenvector of the **physical** Hamiltonian in the prescribed sign gauge. Conversely, a positive eigenvector of \(A\) is a ground vector of its stoquastic \(F_a\); with an irreducible retained-edge graph that ground vector is unique.

Consequences:

* A generic sign pattern need not contain any full-support eigenvector: an interior fixed point need not exist.
* Two strictly positive eigenvectors cannot have different eigenvalues, by orthogonality. With a simple physical eigenvalue there is at most one normalised interior fixed point in that sign chamber. Degenerate eigenspaces require qualifications; uniqueness is not unconditional.
* An interior fixed point can be an **excited** physical eigenstate. It is then not the global minimum of (2): sufficiently small admixture of a lower eigenstate preserves positivity and lowers the Rayleigh quotient.
* A global interior minimum must belong to the physical ground eigenspace. For incorrect signs of a nondegenerate, nonzero ground state, the constrained optimum lies on the boundary. The original positive-guide formula is then approached as a limit, not evaluated by dividing by zero.
* Boundary minima and limits can be multiple. Exact descent of the FN iteration does not prove convergence to the global constrained minimum.

The distinction between ground-state fixed points, unstable excited-state fixed points and boundary collapse is also established in Kairon–Clark under stated nondegeneracy and support assumptions. Their analysis concerns exact projection; it does not supply a scalable storage algorithm. This is the relevant part of the C17 prior art. [Geometric View of Iterative Fixed-Node Dynamics](https://arxiv.org/html/2609.16308v1)

Two checks make the distinction concrete. Results are in [alternatives_followup_checks.json](alternatives_followup_checks.json), produced by [check_alternatives_followup.py](check_alternatives_followup.py).

1. **Physical 4×4, all-positive signs.** Every physical off-diagonal element is positive, so (2) equals \(\min_xH_{xx}=-4\), attained by boundary states; there are 30 minimum-diagonal configurations. The uniform state is a physical eigenstate at **+12**, with residual \(1.9\times10^{-15}\). Its FN ground space is degenerate. Positive guides concentrated on a minimum-diagonal row give FN energies −3.84, −3.9984 and −3.999984 as the other amplitudes go to zero. This verifies equality of the infima, not a useful-guide performance claim.
2. **An irreducible three-state counterexample removes the degeneracy loophole.** For

\[
A=\begin{pmatrix}-1/6&5/6&-2/3\\5/6&-1/6&-2/3\\-2/3&-2/3&4/3\end{pmatrix},
\]

the uniform positive vector is self-consistent, with FN spectrum \(0,2/3,2\). Exact iteration started there stays there. Exhaustively checking all faces gives **two** global boundary minima at
\(E_s=(7-\sqrt{145})/12=-0.4201328816\).
Thus a unique interior fixed point and a nondegenerate FN solve do not imply a unique optimum or global convergence.

**Implication for item 60:** call the output of repeated majorisation “the achieved amplitude relaxation”, not “the amplitude-only optimum”, unless a global certificate or sufficiently tight bounds are supplied. A small achieved gain cannot by itself refute a large global opportunity.

## 2. How much amplitude-only improvement is possible, and how should it scale?

Let \(\phi_0\) be the normalised nondegenerate exact ground state, orient the guide globally, and define the wrong-sign set \(W\) and its **exact-ground-state Born mass**

\[
\epsilon=\sum_{x\in W}\phi_0(x)^2\leq\tfrac12.
\]

With spectral gap \(\Delta=E_1-E_0\) and width \(\mathcal W=E_{\max}-E_0\), one has

\[
\boxed{\Delta\epsilon\leq E_s-E_0\leq\mathcal W\epsilon.}
\tag{6}
\]

The lower bound follows because the largest possible squared ground-state overlap in the sign cone is \(1-\epsilon\). For the upper bound, take the feasible boundary state
\(v=(1-P_W)\phi_0/\sqrt{1-\epsilon}\), which has precisely that overlap, and use the spectral width. These bounds use ground-state weights, not the guide's own wrong-sign probability.

A sharper, directly computable upper bound is

\[
E_s-E_0\leq E[v]-E_0
=\frac{\epsilon}{1-\epsilon}(h_W-E_0),\qquad
h_W=\frac{(P_W\phi_0)^TH(P_W\phi_0)}{\epsilon}.
\tag{7}
\]

Equivalently, this is minus the weighted Hamiltonian sum across the cut between correct and incorrect sign configurations, divided by \(1-\epsilon\). The distribution of errors on Hamiltonian edges matters, not just their total mass. The script verifies (7) and the upper bound (6) on the exact 4×4 model.

For this Hamiltonian \(E_{\max}=3N/4\): each Heisenberg bond is bounded above by \(J/4\), and the maximal-spin state in \(S^z=0\) attains their sum. Thus the following deduction requires **no new 6×6 solve**. Using [symK_A.json](/project/theorie/a/A.Otaifi/runs/j1j2/symK_6x6/symK_A.json), including its explicit exact-Born sign-error fields:

| 6×6 guide | \(\epsilon\) | Existing FN error/site | Upper bound on best fixed-sign error/site | Guaranteed removable share, approximately |
|---|---:|---:|---:|---:|
| Network A | 2.08520×10⁻⁵ | 6.07463×10⁻⁵ | 2.614×10⁻⁵ | **57%** |
| Symmetrised A | 1.09482×10⁻⁵ | 3.52494×10⁻⁵ | 1.373×10⁻⁵ | **61%** |

These are bounds for **unrestricted amplitudes**, calculated from archived exact-table summaries. They do not certify a bounded network factor, a particular optimiser, or a particular iteration. They also show that item 60's “optimum removes less than 25%” kill condition cannot fire for the true unrestricted optimum on these inputs. If an implementation returns that result, it has not found the optimum, has imposed additional constraints, or has inconsistent inputs.

This changes my assessment: the proposed prize is credible without the empirical coefficient 0.8. The specific ≥60% prediction is already guaranteed for the symmetrised guide by the coarse bound; for A, measuring (7) would tighten the present approximately 57% guarantee. In particular, \(h_W<23.8123\) in total-energy units suffices to establish ≥60% for A, versus the rigorous upper bound \(h_W\leq27\). The empirical estimate “70% is amplitudes” is not an exact decomposition of FN error into independent sign and amplitude costs.

**Scaling from 4×4 to 6×6 to 8×8.** There is no universal scaling of the *removable fraction*. Write exactly

\[
E_{\rm FN}[\psi]-E_0
=\underbrace{E_s-E_0}_{\text{sign-constrained floor}}
+\underbrace{E_{\rm FN}[\psi]-E_s}_{\text{amplitude opportunity}}.
\tag{8}
\]

The floor is at most \((3/4-e_0)\epsilon\) per site, hence \(O(\epsilon)\) with a size-independent coefficient bound. Its gap-based lower bound is \(\Delta\epsilon/N\), usually much weaker. The actual amplitude opportunity also depends on how well the guide's amplitudes are already relaxed. Even at identical small sign error, a guide arbitrarily close to its cone optimum has almost no amplitude gain, while a poor amplitude choice can have a large one. At larger sizes, \(\epsilon\), the edge-cut energy, FN gaps and fitting errors can all change. The successful 4×4 nearby-coupling guide supplies no 6×6 or 8×8 fraction law.

**Fastest meaningful falsification on the exact 6×6 data:** test the proposed **clipped, storable direction**, not the existence of the unrestricted prize. If its log-factor direction is \(t(x)\), with update \(\psi_\eta=\psi e^{-\eta t}\), measure

\[
\mathcal A(t)=\sum_x\psi_x g_x t_x,
\qquad \left.\frac{dE_{\rm FN}[\psi_\eta]}{d\eta}\right|_0=-\mathcal A(t).
\tag{9}
\]

A negative \(\mathcal A\) rules out descent for sufficiently small positive steps; zero supplies no first-order descent certificate and requires a curvature check. Compute it both before and after clipping/fitting: the latter is the implementable quantity. Positive alignment alone does not establish a useful finite gain. The subsequent deciding number is the actual FN gain per total work of that stored factor, against the controls. For item 60's *iterated* ≥25% prediction, the <10% kill must concern the iterated, budgeted implementation; a weak single step is not its logical falsification.

Existing inputs are documented by `ansatz/code/symK6/run6.py`: `/scratch/a/A.Otaifi/symK_6x6_data/{logpsi_A,gs,n,indptr,idx,d0,pidx}.npy`, with summary above. The full-symmetry tables use `/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz`, `stall6/csr/norb.npy`, and `/scratch/a/A.Otaifi/ansatz_runs/c2_t0b_6x6/tables/nb_J{1,2}.npy`. Preserve orbit multiplicities and use the correct symmetry space: the unsymmetrised A must not be silently evaluated in the fully symmetric space. A stored FN eigenvector is needed for (9); if absent, that solve is additional work, not a free table sum. I did not load these large tables or perform that solve.

## 3. Attempt to break item 57b: Krylov, the extra direction, and the gradient

### What survives

For arbitrary scalar step sizes and shifts, the exact stated loop is

\[
\psi_k=\prod_{j<k}[1+\alpha_j(H-E_j)]\psi_0
\in\mathcal K_k=\operatorname{span}(\psi_0,H\psi_0,\ldots,H^k\psi_0).
\tag{10}
\]

Lanczos/Rayleigh–Ritz minimises the variational energy over this entire space. The loop cannot beat it in variational energy at equal polynomial order and exact coefficient optimisation. Real factorisation does not parameterise every real polynomial. Most importantly here, **Rayleigh–Ritz supplies no ordering of FN energies**: choosing coefficients to minimise FN energy can beat variational Lanczos without introducing any new direction. Fixed-node grading alone does not move a polynomial state outside Krylov. [Saad, Krylov subspace methods](https://epubs.siam.org/doi/10.1137/1.9781611970739.ch6)

In the original sign gauge let \(B=H_{\rm FN}[\psi]-H\). Then \(B\psi=0\), so

\[
H_{\rm FN}^2\psi=H^2\psi+D,\qquad D=BH\psi,
\]
\[
\boxed{D(x)=\sum_{y\in\mathrm{sf}(x)}H_{xy}\psi_y
[E_L(x)-E_L(y)].}
\tag{11}
\]

The equation is correct. The actual extra direction is
\((I-P_{\mathcal K_2})D\), not necessarily all of \(D\); it may vanish. At an eigenstate, for example, \(D=0\). For a frozen guide it first appears in the propagator at order \(\tau^2/2\).

Positive FN propagation preserves the guide's signs, because its sign-gauged propagator is positivity preserving. An isolated \(D\), its perpendicular projection, or an arbitrary finite polynomial extrapolation is **not** separately sign preserving. A multiplicative positive update explicitly enforces this restriction. A physical-H step after an amplitude change can subsequently change signs.

For a normalised, nondegenerate FN ground state \(\phi\), fixed signs and nonzero guide amplitudes, Hellmann–Feynman gives exactly

\[
\boxed{g_z=\frac{\partial E_{\rm FN}}{\partial\psi_z}
=\sum_{y\in\mathrm{sf}(z)}H_{zy}\psi_y(\rho_y^2-\rho_z^2),
\quad\rho=\phi/\psi,\quad g^T\psi=0.}
\tag{12}
\]

For log-amplitude parameters, \(O_i=\partial_i\log|\psi|\), the equivalent estimator is

\[
\partial_iE_{\rm FN}
=\mathbb E_{\phi^2}\!\left[
\sum_{y\in\mathrm{sf}(x)}H_{xy}\frac{\psi_y}{\psi_x}
\{O_i(y)-O_i(x)\}\right].
\tag{13}
\]

This requires the **pure** law \(\phi^2\); ordinary importance-sampled walkers have mixed law proportional to \(\psi\phi\). Forward walking, or an equivalent pure estimator, carries extra projection, correlation and population costs. A vector force also needs derivatives at blocked neighbours. Finite support makes an exact sum finite; it does not supply a useful uniform variance bound near guide zeros. The derivative is not a formula for crossing a node or differentiating a changing blocked-edge set.

On the physical 4×4 check:

| Identity/check | Result |
|---|---:|
| \(\|B_a a\|\) | 5.66×10⁻¹⁶ |
| Second-power identity residual | 1.18×10⁻¹⁴ |
| \(\|(I-P_{\mathcal K_2})D\|/\|D\|\) | 0.379 |
| Two-round loop's distance from \(\mathcal K_2\) | 4.18×10⁻¹⁵ |
| Directional derivative: exact formula / finite difference | −0.03497904927 / −0.03497904872 |
| Wrong mixed-law derivative | −0.02040791508 |

The sign-flip-potential omission gives an identity error 3.83, so these checks detect a broken construction. Sources: [check_alternatives.py](check_alternatives.py), [alternatives_checks.json](alternatives_checks.json). All energy differences here are total energies unless marked per site.

### What fails: treating short time as an expansion of the exact ground-state gradient

Define the *short-time state* \(\phi_\tau\propto e^{-\tau H_{\rm FN}}\psi\). For a unit guide,
\(\rho_\tau=1-\tau(E_L-E_{\rm VMC})+O(\tau^2)\).
Substituting this state into the right-hand side of (12) gives

\[
g[\rho_\tau]=2\tau D+O(\tau^2).
\tag{14}
\]

That identity is correct. But \(g[\rho_\tau]\) is **not the ground-eigenvalue derivative (12)** unless the state used is the FN ground state. Short propagation and converged ground-state projection are different limits. Equation (14) supplies a surrogate, not a controlled small-\(\tau\) approximation to a fixed nonzero \(g\).

The 4×4 test resolves the distinction numerically:

| \(\tau\) | Relative error of \(g[\rho_\tau]/(2\tau)\) against \(D\) | Relative error of \(2\tau D\) against true ground-state \(g\) |
|---:|---:|---:|
| 10⁻² | 0.05095 | 0.97649 |
| 10⁻³ | 0.005299 | 0.99761 |
| 10⁻⁴ | 0.000532 | 0.99976 |

I also constructed a four-state real symmetric counterexample with an irreducible FN operator and gap 0.3065. It has \(g^TD=-0.319836\), cosine −0.43698. The sign-preserving update \(\psi\exp[-10^{-5}D/\psi]\) **raises** FN energy from −0.4355192120 to −0.4355160136. Its matrix and guide are recorded in the follow-up JSON. This is a counterexample to a universal descent theorem, **not** evidence that the actual J1–J2 network has negative alignment.

The favourable physical example remains favourable. I reran the lead's `toy15.py`: its nearby-coupling guide has FN error 0.06666; its selected true-gradient step gains 0.04605 and its surrogate gains 0.01249. After Lanczos p=2, the FN error is 0.001757 and the selected true-gradient step gains 0.001242. See [toy15_recheck.txt](toy15_recheck.txt). These results support testing amplitude corrections; they do not establish equal-cost superiority or surrogate reliability on the 6×6 network. The code clips the log direction and scans three step sizes, which are part of the result.

## 4. Attempt to break item 59a: a real cancellation, not a proved storage floor

For \(\psi=bf\), exactly

\[
E_L[bf]=E_L[b]+\frac{C_b[f]}{f},\qquad
C_b[f](x)=\sum_yH_{xy}\frac{b_y}{b_x}[f(y)-f(x)].
\]

Thus the desired correction is \(t=p+v\), with
\(p=\alpha(E_L[b]-E)\) and \(v=\alpha C_b[f]/f\).
If the implementation separately approximates these parts, the relevant equation is

\[
\widehat t-t=\delta p+\delta v,\qquad
\|\widehat t-t\|^2=\|\delta p\|^2+\|\delta v\|^2
+2\langle\delta p,\delta v\rangle.
\tag{15}
\]

The cancellation in the stored rows is genuine. I independently reconstructed the fitter's weights and the moments from the arrays named in [ANALYSIS_D1R2_CAUSE.md](/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/round2/ANALYSIS_D1R2_CAUSE.md). The RMS amplification factor \(\|p\|/\|t\|\) is **4.3452 train, 4.2650 held out**. The two-part condition number \((\|p\|+\|v\|)/\|t\|\) is 8.9796 and 8.8174. These are deterministic summaries of finite stored samples, not new population error estimates.

Three qualifications decide the interpretation:

1. **RMS is not exactly standard deviation.** Under the same current-state measure \(q\),

\[
\frac{\|p\|_q}{\|t\|_q}
=\frac{\sqrt{\operatorname{Var}_q E_L[b]+(\mathbb E_qE_L[b]-E)^2}}
{\sqrt{\operatorname{Var}_q E_L[\psi]+(E_{\rm VMC}[\psi]-E)^2}}.
\tag{16}
\]

The denominator's mean is the population VMC energy if \(q\) is exactly Born; the sample formula uses its sample mean. Here the shift is −31.92064, while the held-out current mean is −31.91464. The sigma ratio is 4.26481, numerically close to 4.26500, but the equality in 59a is not an exact identity. \(E_L[b]\)'s variance must use the **current** measure, not b's Born law.

2. **Conditioning gives an upper sensitivity bound, not a lower approximation bound.** With relative part errors at most \(e\), (15) gives \(\|\widehat t-t\|/\|t\|\leq e(\|p\|+\|v\|)/\|t\|\). There is no converse without assumptions on their correlation. The explicit choice \(\delta p=0.106p,\ \delta v=0.106v\) gives **0.106**, not ≥0.46, relative total error on the actual rows. If p is exact and v has a stipulated relative error, its amplification is \(\|v\|/\|t\|\); that conditional calculation does not establish such an error floor in a network.

3. **Neither the statistics nor the representation are round-independent.** The stored report gives round-1 residual ratios 0.244/0.218 when reweighted by round-2 weights, versus the original 0.106. A network learning the sum directly need not form separately inaccurate large terms. Lower variational energy also does not imply monotonically decreasing variance, and the base variance under the moving measure need not remain fixed.

I therefore agree with 59a as a warning about **approximation conditioning in base coordinates**. I disagree with “0.46 at best”, or inevitable growth with round number, without those additional assumptions. This is not a floating-point precision explanation for an RMS residual 0.022. The recorded fitted correction is largely attenuated along the target itself; optimisation, regularisation, class error and inherited round-1 error remain alternatives. Item 59b's width prediction is a hypothesis, not a consequence of the cancellation factor.

Re-basing or fitting the whole exponent can remove an explicit large subtraction. It does not remove the need to resolve the small *next improvement* accurately enough that its FN gain survives compression.

## 5. The alternatives, their estimators, and what they do not fix

### D-A: repair coverage of both target and candidate

For target \(t\) and a sum \(c=\sum_{j=1}^T u_j\), sample

\[
h=t^2+\sum_j u_j^2,\quad q=h/Z_h,\qquad
\frac{(c-t)^2}{h}\leq T+1.
\tag{17}
\]

An estimator of scale-independent infidelity is

\[
\widehat I=1-
\frac{\overline{tc/h}^{\,2}}{\overline{t^2/h}\ \overline{c^2/h}}.
\tag{18}
\]

The averages estimate the corresponding integrals divided by \(Z_h\); the ratio is consistent, not exactly unbiased at finite sample size. The Gram observables and squared residual are bounded for the candidate defining the envelope. Cauchy–Schwarz plus defensive importance sampling gives this control; iid bounded-observable concentration is Hoeffding, while MCMC additionally needs mixing control. Arbitrary future nonlinear candidates can escape a frozen envelope, and very small normalising means can still make relative precision poor. [Hesterberg's defensive mixture result](https://www.stat.cmu.edu/technometrics/90-00/vol-37-02/v3702185.pdf)

For a frozen sampling envelope the gradient of the unnormalised amplitude residual is proportional to the sample average of \(2(c-t)\partial_\theta c/h\). Keep the objective and importance law consistent when refreshing samples; differentiating a moving denominator while ignoring the moving sample law is not that gradient.

**Agreement with 57a:** covering only the target is insufficient. Its two-sided estimator is also valid:

\[
F=\mathbb E_{t^2/Z_t}[c/t]\ \mathbb E_{c^2/Z_c}[t/c].
\tag{19}
\]

For independent samples from the two laws, the product estimator has second moment at most 1 (equality with common full support). It avoids the old fourth-moment ratio catastrophe. It still requires a mixed-enough walk on the candidate and accurate small-infidelity resolution; bounded variance is not bounded relative cost as \(1-F\to0\). This distinction is explicit in the projected-VMC literature. [Sinibaldi et al., Appendix E](https://arxiv.org/html/2305.14294v3)

The target-side one-hop push in 57a is useful too. With \(w_{xy}=|H_{xy}|\) for off-diagonal neighbours, \(d_x^w=\sum_yw_{xy}\), a unit base state and

\[
q_2(y)=\sum_x\psi_x^2\,w_{yx}/d_x^w,
\quad |(H_{\rm off}\psi)_y|^2\leq d_y^w d_{\max}^w q_2(y),
\tag{20}
\]

a mixture of base Born and \(q_2\) covers the one-step target, including configurations at base zeros. Sampling a source then one random exchange is cheap. Evaluating \(q_2\) uses neighbouring amplitudes already required for a label at the **destination**. “Free” means this limited reuse, not zero label cost, zero autocorrelation, or coverage of a moving candidate. The diagonal contribution must be included separately in the target bound.

**Failure mechanisms:** this removes the demonstrated F3 reference-node variance problem for covered candidates. It leaves F1 approximation/optimisation and feedback errors, and it does not bound FN copy penalty by fidelity. Indiscriminate flattening near every tiny amplitude is not the theorem.

**Falsifiable check and record:** the exact 4×4 near-zero-row toy changes its sampling probability from \(2.66\times10^{-20}\) to 0.001248 under the envelope; the residual estimator variance changes from \(2.35\times10^{14}\) to 0.005. This verifies the estimator mechanism, not a repaired production fit. The relevant existing files are `ppsum_8x8_fitK/{fit_T1,fit_T3,check2}.json`, `/scratch/a/A.Otaifi/ppsum_8x8_fitK_data/check/termvals.npz`, and `pp8_pure/sign_r2/inputs/eval_K.npz`. Their old rows cannot certify previously unseen support. A repaired independent validation must remove T3's tail discrepancy before claiming a successful fit.

This is a variant of the existing fit and node-aware sampling efforts: it changes the **proposal denominator and support**, not the ansatz. PLAN 470–490's amplitude-decade selection and floors did not provide (17). Its finding that much copy loss remains in the bulk still stands. C12–C13/C16's approximation problems remain.

### D-B: fixed-sign amplitude optimisation with a stored positive factor

Parameterise \(\psi_\theta=\psi_{\rm base}e^{f_\theta}\), using one fixed-size factor, not an accumulating product of new networks. There are two distinct objectives:

* **Exact FN objective:** minimise \(E_{\rm FN}[\psi_\theta]\), using (13), or the majoriser
  \(Q(a'|a)=u(a)^TF_{a'}u(a)\geq E_{\rm FN}[Sa']\), with equality at \(a'=a\). A decrease in exact Q certifies FN descent. Q is convex in free log-amplitudes, not generally in network parameters. This is the majorisation-minimisation descent theorem; it still needs pure probabilities. [Hunter–Lange](https://www.tandfonline.com/doi/abs/10.1198/0003130042836)
* **Walker-free surrogate and storage:** form \(t_D=\operatorname{clip}(D/\psi)\), take a positive trial factor \(e^{-\eta t_D}\), and fit it into the fixed class. The label is a two-exchange object. Equation (9), followed by an FN energy difference, tests descent; (14) supplies no guarantee. Clipping and fitting change the direction and must both be included in the test.

Exact full refresh, for a positive FN ground vector u (or an appropriately defined boundary limit), satisfies

\[
E_{\rm FN}[Su]\leq u^TAu
=E_{\rm FN}[Sa]-u^TB_au\leq E_{\rm FN}[Sa].
\tag{21}
\]

Our 4×4 guide gives −7.658715 → −8.130800 in FN energy after refresh; the intermediate variational energy is −7.994072. A stored approximation to u does not inherit (21) automatically.

**What I disagree with in 60(b).** If \(|f_\theta|\leq M\) uniformly, then \(c/\psi_{\rm base}\) is bounded; this does suppress the specific unbounded candidate/reference ratios of F3. Positivity alone does not. The relevant normalised density ratio can be as large as \(e^{4M}\), so the numerical bound can be useless. Target ratios \(\phi/\psi\) and \(D/\psi\) remain potentially large; exact base zeros are preserved. A bounded factor may exclude the near-boundary amplitudes needed to approach (3). The price paid for controlling tails can therefore be approximation bias. “No ratio to a vanishing reference” is too strong.

The factor also has a nonzero evaluation cost. A whole-exponent target avoids an explicit subtraction but can still have an absolute fitting error larger than the next available gain. Both mechanisms thus remain relevant, although a hard uniform bound removes one precise form of F3.

**Record:** this is a variant of C15/E1–E2 when using the true force, and of C12–C13/C17 when projecting and storing. The new surrogate changes the pure ground-state response \(\rho^2\) to the short-time approximation (14); it does not cure that approximation by definition. It trades the pure-walker problem for two-hop labels and a new fit. C14 already demonstrated the two-hop cost; C16 already encountered difficult nonlocal corrections. P7's 92% Jacobi-like correction concerns one oracle-sign case, not a theorem about this force or repeated rounds. P10's determinant lemma improves plain-pair-product evaluation, not arbitrary neural-guide two-hop labels.

### Additional alternative: direct variational optimisation of the same class

Minimise the nonlinear Rayleigh quotient of the identical stored class, sample its own Born law, and use

\[
\partial_i E_{\rm VMC}=2\operatorname{Cov}_{\psi^2}(O_i,E_L).
\tag{22}
\]

With exact expectations and a smooth fixed-support manifold, an infinitesimal least-squares imaginary-time copy is projected evolution/natural-gradient VMC:

\[
G\dot\theta=-\operatorname{Cov}(O,E_L),\quad
G_{ij}=\operatorname{Cov}(O_i,O_j),\quad
\dot E=-2\operatorname{Cov}(O,E_L)^TG^+\operatorname{Cov}(O,E_L)\leq0.
\tag{23}
\]

This is the tangent-projection variational principle and nonlinear Rayleigh–Ritz optimisation; finite, noisy steps require additional control. [Sorella](https://arxiv.org/abs/cond-mat/0502553) The exact 4×4 restricted-class check gives energy slopes −5.565283 analytically and −5.565277 by a small step, and zero tangent residual at the Ritz optimum to \(1.2\times10^{-15}\).

Direct optimisation avoids both *copy-regression* mechanisms by removing that regression. It leaves class limits, optimisation and sampling problems, and the mismatch between variational and FN objectives. It does not guarantee decreasing FN energy. At a class optimum the local flow stops, which is the C12 obstruction; finite-step copying needs to establish a distinct basin or cost advantage. This is the established G2 route, not a new ansatz. The `ppsum_6x6/{fixed5,control,control2}.json` ground-state fits demonstrate representability, not success of a VMC optimiser. They cannot substitute for this control.

## 6. Cost accounting at 64 and 100 sites

Let **A** be one complete evaluation of the existing stored guide at one configuration. There are \(4N\) bonds to inspect. Let d be the actual number of antiparallel exchange bonds, and b the blocked subset. Distinguish the weighted degree \(d_x^w\) in (20) from these counts. Use \(d\approx2N\), \(b\approx d/2\) only as **estimates**; rigorous bounds are \(b\leq d\leq4N\). The recorded poor-start 8×8 rows actually had about 144 exchange neighbours, so 128 is illustrative, not a measured mean for K.

| Work, without determinant-update or shared-neighbour savings | Formula in A | N=64 estimate | N=100 estimate |
|---|---:|---:|---:|
| One Metropolis proposal for stored guide | 1 | 1 | 1 |
| One local-energy / one-step target label | d+1 | 129 | 201 |
| One stored-guide FN transition, all rates, current amplitude cached | d | 128 | 200 |
| D/ψ label, central and blocked-neighbour local energies | ≤(b+1)(d+1), using representative d | 8,385 | 20,301 |
| Uncompressed p=1 amplitude | 1+d | 129 | 201 |
| Uncompressed p=1 FN rate step | d(1+d) | 16,512 | 40,200 |
| Uncompressed p=2 amplitude | 1+d+d² | 16,513 | 40,201 |
| Uncompressed p=2 FN rate step | d(1+d+d²) | 2,113,664 | 8,040,200 |

These are uncached tree counts, **not measured runtimes or lower bounds on Lanczos**. For bounds replace d everywhere by \(4N\); local d varies between neighbours. Shared configurations, rank updates and batching reduce the counts. P10's measured 5.4× for a plain pair product and 36.5× for backflow at 6×6, and C14's recorded 137× at 8×8, illustrate why generic counts cannot settle the equal-cost result. A GFMC branching event reusing cached rates is not a fresh all-rates transition. A Metropolis sweep contains many proposals; it is not one sample by this count.

Additional accounting by alternative:

* **D-A, plain fit:** the envelope at a row requires the target plus all candidate terms. In units of the candidate sum it is \(1+C_K/C_{\rm sum}\), not universally 2. The recorded full-symmetry T-term sum costs roughly \(8T\) K evaluations at 8×8; the same symmetry counting gives 8T at 10×10 if the comparable K projection is retained, but this is not a new timing measurement. There are 1024/1600 symmetry images per term at N=64/100. For a loop target and comparably costly copy, the explicit target envelope costs approximately **130/202 A per proposal or labelled row**, with reuse within that row. The one-hop push can avoid expensive target-Born proposals, but still needs destination labels and candidate coverage. Offline labels can be reused over fit epochs.
* **D-B, stored factor:** if evaluating the factor costs \(\gamma A\), an amplitude costs \((1+\gamma)A\), and a fresh FN transition approximately \(d(1+\gamma)A\). Calling that final state “one amplitude unit” is convenient but does not erase \(\gamma\). Item 60's 6500-label estimate corresponds roughly to b≈50 rather than the table's b≈64; both require measurement for K. Its 20–30 core-hour estimate is not verified here. Two-hop label counts grow roughly as \(N^2\), a factor 2.44 from 64 to 100 before accounting for the growing cost of A itself.
* **Exact FN force/MM:** forward ratios need about d+1 amplitudes per row, plus derivatives at b+1 configurations. If a reverse derivative costs \(\beta A\), add approximately \(\beta(b+1)\) A; \(\beta\) is implementation-dependent, not measured here. Pure sampling adds projection/genealogy costs and correlations. There is no defensible N-only walker-count estimate. C15's failed sampled 8×8 physical result and E2's noisy 4×4 pure-force test remain adverse evidence; the old 8×10⁴→2.5×10⁸ walker estimate should not be presented as a measured 8×8 scaling law.
* **Direct VMC:** d+1 forward amplitudes plus one central reverse derivative per energy/force row, approximately **129+β / 201+β A**, plus sampling and the chosen linear solve. Unlike fixed copy labels, local energies must track the changing candidate. Final FN walking costs d A in units of that stored candidate.

Every comparison must include sample generation, effective rather than raw sample count, labels, fitting, coefficient optimisation, validation and FN grading to equal precision. Lanczos p=1,2 also needs moments/coefficient estimation and grading; the table is only its amplitude/walking part. A repeated-copy method can win by amortising an expensive setup over many cheaper future evaluations, but that crossover must be measured. No existing figures establish it at 10×10.

Item 60(a)'s objection is valid for **pure distillation as the final goal**: an exact copy of K has K's FN energy and may cost more. The diagnostic K-to-sum fit tests whether a different class can store subsequent targets; it is not itself the promised energy improvement. It also must not be compared against unsymmetrised K while crediting free point-group projection.

## 7. Final ranking and decision

There are two rankings: information needed for a decision, and expected production gain per cost. Confusing them would turn a successful oracle calculation into an unjustified method recommendation.

**My next scientific step is the exact-table amplitude-direction assessment in item 60, before the envelope fit.** The guaranteed 6×6 opportunity from (6), and the high determinant-sum inference cost, justify changing this order from my independent draft. First establish (9) for the actual clipped direction and its fixed-cost representation; then measure its realised FN gain. The unrestricted prize is already bounded below, so spending many exact iterations merely to call their endpoint “the optimum” is not the critical uncertainty.

My provisional production ranking at **equal total work**, explicitly a judgment rather than measured rates, is:

| Route | 8×8 | 10×10 | Condition that changes the ranking |
|---|---:|---:|---|
| Direct VMC in the chosen fixed-cost class | 1 | 1 | If already at a reliable class optimum, its incremental local gain is exhausted. |
| Stored positive amplitude factor, with validated surrogate or affordable FN objective | 2 | 2, lower confidence | Falls below repaired copy if clipping/storage loses the gain or two-hop training dominates the budget. |
| D-A repaired determinant-sum copy | 3 | 3, lower confidence | Rises if it cheaply stores multiple sign-improving rounds and amortises its larger amplitude cost. |
| Full FN projection-and-copy or raw pure-force training without a variance improvement | 4 | 4 | Requires new evidence overcoming C12–C17/E2, not just an exact toy success. |

Conventional Lanczos p=1,2 from the **same starting guide** is the mandatory competing frontier, not an optional comparison postponed until after success. An amplitude factor may also be applied after Lanczos; its gain must be charged to that combined route rather than credited exclusively to the copying loop. Likewise, train the identical factor or determinant class directly by energy optimisation at the same budget.

**Abandonment:** abandon this surrogate implementation if its clipped/fitted updates persistently raise FN energy, or if its budgeted iterates retain less than the stated 10% of the initial gap and lose to the controls. That rejects the surrogate/storage/cost combination, not amplitude optimisation in principle. A successful free-amplitude oracle with a failed bounded-factor fit identifies precisely the old approximation issue again. For repeated copy, retain the accepted separator

\[
\eta_k=\frac{E_{\rm FN}[\mathrm{copy}_k]-E_{\rm FN}[\mathrm{target}_k]}
{E_{\rm FN}[\psi_k]-E_{\rm FN}[\mathrm{target}_k]},
\]

when the denominator is positive. Persistent useful gains require both \(\eta_k<1\) and a competitive cumulative gain/work frontier. Fixing statistical coverage alone proves neither.

I would **redirect the immediate effort to the amplitude add-on**, while keeping repeated copy as a separate, falsifiable longer-term objective. I would not replace it by raw direct-FN-force training on the strength of the present evidence. A fixed-sign route ultimately stops at \(E_s\), so it cannot substitute indefinitely for sign improvement. The current evidence supports a substantial available prize at 6×6; it is still too thin to say which fixed-cost class and estimator can collect it at 8×8 or 10×10.

## Verification record

* The independent draft was written before reading the lead's item 57 and has not been revised.
* New exact checks: `check_alternatives.py` → `alternatives_checks.json`; `check_alternatives_followup.py` → `alternatives_followup_checks.json`. Both use the existing `review_items46_47_scripts/common.py` Hamiltonian machinery. The first file's ancillary mean-degree diagnostic subtracts a diagonal slot even on rows without a stored diagonal; it is not used in any cost or scientific conclusion above.
* Lead toy rerun: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 ../item57_toy/toy15.py`, with output in `toy15_recheck.txt`. `toy13.py` was read; its derivative identity was independently checked by the new script.
* The new counterexamples distinguish physical 4×4 results from three/four-state mathematical examples. No favourable small-system result is presented as an 8×8 performance measurement.
