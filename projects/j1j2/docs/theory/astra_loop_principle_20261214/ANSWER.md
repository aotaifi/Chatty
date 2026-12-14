**Result.** In both exact-sum 4×4 examples, every tested c>0 loop converges to a guide with **higher fixed-node energy than the variational optimum**, including the pure second-factor loop. The full-space direction initially points downhill in FN energy, but its projection onto either class points uphill. Direct FN minimization reaches substantially lower FN energies while worsening the guide's variational energy. Thus these are different optimization problems.

**5. Exact numerical check.** J1=1, J2=0.5; 32 nearest-neighbor and 32 diagonal bonds, each counted once; all 12870 zero-magnetization configurations. Independent sparse eigensolves give E0=−8.457923351394868, E0/N=−0.528620209462179. “Exact” means deterministic full sums and eigensolves, not symbolic arithmetic or sampling.

Both classes use the Marshall sign s(x)=(−1)^(number of up spins on sublattice A). With σi=2Szi=±1, define F1=ΣNN σiσj and F2=Σdiagonal σiσj. Class **A** is ψθ=s exp(θ1F1); class **B** is ψθ=s exp(θ1F1+θ2F2). Parameters are unrestricted real numbers; normalization is immaterial. Neither class contains the ground state: the exact ground vector in this sign gauge has 5344 negative amplitudes, carrying probability 0.01273097.

All loops start at θ*. We use **E′=EFN**. “opt” means the global τ≥0 minimum of the **full target's** Rayleigh quotient, with the second factor frozen at the current guide; it is a 2×2 generalized eigenproblem including τ=0 and τ→∞. This specifies the otherwise ambiguous phrase “variational optimum”: it is not a line search on the energy after fitting, nor on the first factor alone. Each round maximizes the normalized physical overlap numerically; independent restarts verify the selected maxima. There is no damping in the reported finite loops.

All energies below are per site; the two Δ columns are absolute excess energies per site above E0, not percentages. The minima are the lowest found by independent starts, with positive Hessians; this is not a mathematical global-optimality certificate for the unrestricted nonlinear classes.

| Class | Point: τ rule, c | θ | Evar/N | EFN/N | (Evar−E0)/N | (EFN−E0)/N | Rounds |
|---|---|---|---:|---:|---:|---:|---:|
| A | variational minimum | -0.13653821 | -0.464223318 | -0.491648455 | 0.064396892 | 0.036971754 | — |
| A | FN minimum | -0.29577155 | -0.305534171 | -0.504488265 | 0.223086039 | 0.024131945 | — |
| A | opt, c=0 | -0.13653821 | -0.464223318 | -0.491648455 | 0.064396892 | 0.036971754 | 0 |
| A | opt, c=0.5 | -0.13380142 | -0.464119384 | -0.491143058 | 0.064500826 | 0.037477151 | 6 |
| A | opt, c=1 | -0.13229890 | -0.463975534 | -0.490860699 | 0.064644675 | 0.037759511 | 9 |
| A | opt, c=1.3 | -0.13164536 | -0.463894185 | -0.490736796 | 0.064726024 | 0.037883413 | 12 |
| A | 0, c=0 | -0.13653821 | -0.464223318 | -0.491648455 | 0.064396892 | 0.036971754 | identity |
| A | 0, c=0.5 | -0.12751706 | -0.463125048 | -0.489938827 | 0.065495161 | 0.038681382 | 56 |
| A | 0, c=1 | -0.12750567 | -0.463122330 | -0.489936589 | 0.065497879 | 0.038683621 | 26 |
| A | 0, c=1.3 | -0.12749283 | -0.463119262 | -0.489934064 | 0.065500947 | 0.038686145 | 19 |
| B | variational minimum | -0.24323587, -0.08468715 | -0.486646611 | -0.501827779 | 0.041973599 | 0.026792431 | — |
| B | FN minimum | -0.31151360, -0.05123422 | -0.355961364 | -0.505429805 | 0.172658845 | 0.023190404 | — |
| B | opt, c=0 | -0.24323587, -0.08468715 | -0.486646611 | -0.501827779 | 0.041973599 | 0.026792431 | 0 |
| B | opt, c=0.5 | -0.23339598, -0.07923486 | -0.486496305 | -0.501375955 | 0.042123904 | 0.027244254 | 11 |
| B | opt, c=1 | -0.22693740, -0.07563774 | -0.486232230 | -0.501028284 | 0.042387980 | 0.027591925 | 9 |
| B | opt, c=1.3 | -0.22414700, -0.07410524 | -0.486075423 | -0.500863419 | 0.042544786 | 0.027756791 | 9 |
| B | 0, c=0 | -0.24323587, -0.08468715 | -0.486646611 | -0.501827779 | 0.041973599 | 0.026792431 | identity |
| B | 0, c=0.5 | -0.23170555, -0.08040026 | -0.486273000 | -0.501143606 | 0.042347209 | 0.027476603 | 74 |
| B | 0, c=1 | -0.22914625, -0.07866839 | -0.486193542 | -0.501029297 | 0.042426668 | 0.027590912 | 36 |
| B | 0, c=1.3 | -0.22765519, -0.07766248 | -0.486137380 | -0.500959159 | 0.042482830 | 0.027661050 | 27 |

All nonidentity loops converged: final tangent-metric step <2×10^−9 and force norm <2×10^−8. Both energies finish above their θ* values for every c>0 row. Pure-factor runs rise monotonically; optimized-τ A runs at c=1 and 1.3 have damped oscillations, not persistent cycles. Every iteration, τ, fit residual and energy is in `trajectory.jsonl` and `results.json`.

For the first-order check, put p=ψ²/||ψ||², D=w−〈w〉p, b=Covp(O,w), S=Covp(O,O), d=S⁻¹b, and let γx=∂EFN/∂ln ax. The function-space gradient in the requested p metric is Gx=γx/px. We report cos_p(D,G) and (dᵀ∇θEFN)/sqrt[(dᵀSd)(∇θEFNᵀS⁻¹∇θEFN)]: **positive means uphill**. The derivative is along θ(η)=θ*+ηd, using exactly the question's raw w; the last column separately measures the full finite fit. This distinguishes a first-order response from a finite round.

| Class | τ rule | c | d(EFN/N)/dη | cos(full,+∇FN) | cos(tangent,+∇FN) | Finite one-round ΔEFN/N |
|---|---|---:|---:|---:|---:|---:|
| A | opt | 0.5 | +0.000537364 | -0.738928 | +1.000000 | +0.000472961 |
| A | opt | 1 | +0.001051014 | -0.768952 | +1.000000 | +0.000885340 |
| A | opt | 1.3 | +0.001347063 | -0.781327 | +1.000000 | +0.001103691 |
| A | 0 | 0.5 | +0.000419604 | -0.631141 | +1.000000 | +0.000428464 |
| A | 0 | 1 | +0.000800929 | -0.659562 | +1.000000 | +0.000823267 |
| A | 0 | 1.3 | +0.001013954 | -0.674887 | +1.000000 | +0.001040515 |
| B | opt | 0.5 | +0.000381499 | -0.865813 | +0.990178 | +0.000394260 |
| B | opt | 1 | +0.000670074 | -0.856219 | +0.994635 | +0.000734163 |
| B | opt | 1.3 | +0.000794604 | -0.845857 | +0.997051 | +0.000890933 |
| B | 0 | 0.5 | +0.000145910 | -0.729666 | +0.896723 | +0.000148350 |
| B | 0 | 1 | +0.000316522 | -0.741693 | +0.944042 | +0.000328559 |
| B | 0 | 1.3 | +0.000430022 | -0.748361 | +0.963312 | +0.000453123 |

At c=0, optimized τ gives zero projected direction and hence an undefined tangent cosine; the full-space cosines are −0.694698 (A), −0.861379 (B). At c=τ=0 both directions vanish. All individual τ values and finite-difference derivatives are in `results.json`.

**Controls.** The c=0 map fixes θ* to solver precision. Starting instead at θ*+(0.015,…), both classes return within 1.2×10^−11 in parameter norm after 18 rounds. A deliberately broken implementation substitutes uniform configuration weights for p in the covariance: its spurious c=0 steps at θ* are −0.05419314 (A) and (−0.03096939,−0.01733499) (B), so the stationarity control fails as required. Independent five-point derivatives agree with the FN gradient within 9×10^−11; an independent unordered-bond sum agrees within 8×10^−14. Maximum FN eigen-residual in the main calculation is 4.1×10^−10; H_FNψ=Hψ holds within 3×10^−16. `verification.json` records the checks and multistarts.

**Domain and notation for 1–4.** The following differential statements hold inside a chamber where every ψx≠0 and the signs are fixed, with a simple FN eigenvalue and connected kept graph. O means ∂ln|ψ|. Write λ=EFN, R=EL−E, and φ for the normalized FN ground state. Connectedness gives K>0 and K+EL−λ>0. For E′=E the denominator need not be positive: the fractional-power iteration may be undefined. We assume positivity whenever discussing that version. At guide zeros, sign changes or eigenvalue degeneracies the smooth formulas require separate limits; no global differentiability is asserted. Singular S is replaced by its pseudoinverse on the identifiable tangent space.

**1. What decreases?** [Exact foundation] The FN correction is positive semidefinite:
\[
 \langle v,(H_{FN}[\psi]-H)v\rangle
 =\sum_{\{x,y\}\in sf}H_{xy}\psi_x\psi_y
 \left({v_x\over\psi_x}-{v_y\over\psi_y}\right)^2\ge0,
 \qquad H_{FN}[\psi]\psi=H\psi.
\]
The sum is over unordered bonds. This gives E0≤EFN[ψ]≤Evar[ψ], the lattice FN bound of [ten Haaf et al.](https://arxiv.org/abs/cond-mat/9412037). The consequences for the proposed iteration below are derived here, not attributed to that paper.

For **c=0**, let v=Covp(O,EL). [First order] dθ=−τS⁺v and dEvar=−2τvᵀS⁺v≤0. Thus the locally followed overlap fit descends Evar for sufficiently small positive steps away from stationary points; it is not an EFN-gradient method. Unprojected, with V=〈R²〉 and μ3=〈ψ|(H−E)³|ψ〉/||ψ||², the exact finite-step formula is
\[
 E_{var}[(1-\tau R)\psi]-E={-2\tau V+\tau^2\mu_3\over1+\tau^2V}.
\]
Small τ lowers Evar; optimizing τ with zero allowed cannot raise it. Arbitrary finite τ can overshoot. A finite nonlinear overlap projection need not preserve target improvement, even when τ is optimal. A verified three-state example in `verification.json` has Eold=0, Etarget=−√2, Estored=32.39052429. Its H has rows (0,1,1),(1,100,0),(1,0,−100), the class is the unit circle in span(e1,e2), and τ=1/√2; a generic basis rotation makes the starting guide nonzero. Even unprojected c=0 can raise EFN: `theory_c0_fn_check.json` supplies an explicit four-state example.

For **c>0 with the ordinary p-weighted projection**, neither Evar nor EFN has a universal descent guarantee, even for arbitrarily small damped updates: the tables give EFN ascent already to first order on the requested lattice. At a variational minimum with positive-definite Hessian, any nonzero tangent displacement raises Evar at second order. The force Covp(O,w) is not in general the gradient of either energy. This is an obstruction to the proposed energy-descent interpretation, not a proof excluding every specially constructed local Lyapunov function for every class.

The **unprojected** answer depends on E′. If E′=E, put r=K/(K+R). Then [exact algebra]
\[
 w-1=-hR,\qquad h=\tau r^c+{1-r^c\over R}>0,
 \qquad {dE_{var}\over d\eta}=-2\langle hR^2\rangle_p\le0.
\]
Here η damps the update ψ→[1+η(w−1)]ψ, and the quotient at R=0 is c/K. This proves infinitesimal Evar descent, not arbitrary finite-step descent. If E′=λ, instead set z=EL−λ, δ=E−λ and A0=1+τδ; then w=A0−hz with h=τr^c+A0(1−r^c)/z>0. The shift δ obstructs that argument: dEvar/dη=−2〈Rhz〉p has no definite sign. Explicit exact-sum four-state counterexamples in `theory_counterexamples.json` and `theory_jacobi_search.json` raise EFN or Evar, including the small-c direction log r. They refute universal algebraic claims; they are not additional Heisenberg measurements. The limited Heisenberg guide search in `verification.json` found no unprojected ascent and is not a proof of descent.

There is **no universal strictly decreasing functional for all allowed finite maps**: for H=((0,−1),(−1,2)), c=1, τ=0, E′=λ, the unprojected map sends (1,1)/√2 to (0.98559856,0.16910198) and back exactly. Evar alternates 0,−0.27614237. A nonincreasing functional could be constant on this cycle; constants trivially qualify, so the unrestricted phrase “some functional” cannot establish an optimization principle. This finite-cycle example does not exclude a Lyapunov function for a particular sufficiently damped flow.

For the **exact map ψ→φ=ground(H_FN[ψ])**, there is a stronger finite-step theorem:
\[
 E_{FN}[\phi]\le E_{var}[\phi]\le E_{FN}[\psi]\le E_{var}[\psi].
\]
Thus both energies decrease or stay equal. This theorem concerns the exact state φ, not its approximation stored in an arbitrary class. It does not guarantee reaching the physical ground state across sign chambers.

**2. Fixed points and the FN gradient.** At a nonzero-overlap fixed point of the exact projected map, differentiating the overlap objective at θ′=θ gives [exact necessary condition]
\[
 b_k=\operatorname{Cov}_p(O_k,w)=0.
\]
For the small-step map this is precisely stationarity. For the finite map it additionally requires that θ is the selected overlap maximum; a vanishing derivative alone does not ensure a local or global maximum. For c=0 and τ>0, b=−τ∇θEvar/2, so the small-step fixed points are exactly the variational stationary points, including saddles. For τ=c=0 every θ is fixed. For c>0 the covariance equation is generally neither variational nor FN stationarity. Even for E′=E it is Covp(O,hR)=0, not Covp(O,R)=0.

The exact Hellmann–Feynman derivative is
\[
 \gamma_x={\partial\lambda\over\partial u_x}
 =\sum_{y:sf}H_{xy}\left(\phi_y^2{\psi_x\over\psi_y}-\phi_x^2{\psi_y\over\psi_x}\right),
 \quad u_x=\ln a_x,\quad \nabla_{\theta_k}\lambda=\sum_x\gamma_xO_k(x),\quad\sum_x\gamma_x=0,
\]
\[
 d\lambda=\sum_{\{x,y\}\in sf}H_{xy}\psi_x\psi_y
 \left[\left({\phi_x\over\psi_x}\right)^2-\left({\phi_y\over\psi_y}\right)^2\right](du_y-du_x).
\]
Only sign-violating bonds contribute; configurations incident to none have γx=0. Full-guide stationarity is a weighted graph-Laplacian condition: (φx/ψx)² must be constant on each sf connected component. Parametric stationarity requires only Oᵀγ=0. Neither condition is the loop's residual equation in general; lattice FN depends on amplitude ratios as well as signs.

Unprojected interior fixed points with c>0 have constant EL, for either valid choice of E′: constant w and positive h force z to have one sign unless z=0, whereas min EL≤λ≤max EL forbids this for E′=λ; for E′=E use 〈R〉=0. The c=0,τ>0 fixed points also have constant EL. Exact FN-state replacement has the same interior fixed-point condition Hψ=Eψ. Such an eigenstate need not be the physical ground state; positivity in its own sign gauge only makes it the ground state of its own FN operator under the stated connectedness assumption.

**3. At θ* and a usable certificate.** [First order] For a damped round with d=S⁺b,
\[
 E_{FN}(\theta_*+\eta d)-E_{FN}(\theta_*)
 =\eta\,\nabla_\theta E_{FN}^{T}S^+\operatorname{Cov}_p(O,w)+O(\eta^2).
\]
Variational stationarity sets Covp(O,EL)=0, not this coefficient. Its sign depends on the class; it can be positive, negative or zero. Explicit positive- and negative-sign local-minimum examples are in `theory_counterexamples.json`; both specified Heisenberg classes give positive values in the table. For small c at fixed τ, b=c Covp[O,(1−τR)log r]+O(c²) at θ*, with no sign constraint either. An optimized τ(c) contributes no additional first-order force there because Covp(O,R)=0. No theorem places a c>0 fixed point below θ* in EFN; all twelve nontrivial loop endpoints here are worse.

A sufficient **variational-energy-only** certificate, if the old exact FN state φold is available as a reference, is
\[
 E_{var}[\psi_{stored}]<E_{var}[\phi_{old}]
 \ \Longrightarrow\ E_{FN}[\psi_{stored}]<E_{FN}[\psi_{old}].
\]
This follows from the chain in item 1. Comparing the variational energies of the two guides alone is insufficient; lowering one upper bound does not order the two FN energies. The simpler certificate Evar[stored]<EFN[old] also works but uses an FN energy. **Neither certificate can fire when the old guide is the global variational minimum of the same fixed class:** Evar[stored]≥Evar[old]≥EFN[old]≥Evar[φold]. An arbitrary Lanczos variational upper bound cannot replace Evar[φold], since it need not lie below EFN[old].

**4. What changing the fit weight can do.** For E′=E, use h above and a projective fit of relative amplitudes weighted by q∝p/h, with its own normalization and covariance metric Sq. With Z=〈1/h〉p, [exact force identity / first-order descent]
\[
 \operatorname{Cov}_q(O,w)=-{\nabla E_{var}\over2Z},\qquad
 dE_{var}=-{1\over2Z}(\nabla E_{var})^TS_q^+(\nabla E_{var})\le0.
\]
It rests at the stationary points of **Evar**, not EFN. For pure c=1 this weight is exactly q∝p(K+EL−E); close to constant local energy it is approximately pK. Positivity and a nonzero update are required. Finite nonlinear fits still require step control for monotonicity.

For E′=λ, ordinary q∝p/h projective weighting leaves an extra term δ(〈O〉p−〈O〉q); that replacement alone does not prove descent. A valid modification also rescales the target by 1/A0 and fixes the guide's physical norm: fit its small displacement with tangent O−〈O〉p and weighted squared error q=pA0/h. Its force is exactly −∇Evar/2 with a positive weighted Gram matrix, again giving Evar descent. This changes normalization as well as weighting. Simply substituting mixed FN walker weights does not turn the supplied target into the HF gradient.

**6. If only EFN matters at 8×8–10×10.** I would replace the target-and-overlap rule by a damped, preconditioned estimate of the actual HF gradient: gk=〈Σy,sf Hxy(ψy/ψx)[Ok(y)−Ok(x)]〉φ², and update θ by −ηM⁻¹g with a positive metric M. The exact small-step slope is −gᵀM⁻¹g≤0 and its stationary points are those of EFN within the class. This needs only one-exchange guide values and derivatives, so it avoids the two-exchange cost of optimizing the target's Rayleigh quotient. Crucially, standard importance-sampled walkers have mixed weights φψ, whereas this derivative needs pure φ² weights; use a justified descendant/forward-walking estimator and independently reproject candidate guides before accepting finite changes. Pure-estimator variance, population bias and sign-boundary crossings remain practical limitations, and no global minimum is guaranteed. If only uncorrected mixed walkers are affordable, retain the loop only as a proposal and select by fresh EFN estimates; changing c is not an FN optimization principle.

**Reproduction and limits.** Run `python3 exact_check.py > exact_check.out 2>&1`, `python3 verify_results.py > verify_results.out 2>&1`, then `python3 write_answer.py > write_answer.out 2>&1`. The two JSON files and `trajectory.jsonl` hold exact parameters, tolerances, solver versions, source hash, energies and diagnostics; `energies.tsv` and `directions.tsv` expose the tables. The auxiliary `theory_counterexamples.py`, `theory_jacobi_search.py`, and `theory_c0_fn_check.py` each have adjacent `.json` and `.out` files; `THEORY_REVIEW.md` records an independent derivation check. Large arrays are under `/scratch/a/A.Otaifi/astra/2026-12-14_j1j2_loop_principle/`. CPU only; no cluster jobs. The numerical limitations are explicit: two fixed-sign classes, E′=EFN, the stated definition of optimal τ, and numerically located rather than globally certified optima. No convergence or performance claim is made for larger lattices.
