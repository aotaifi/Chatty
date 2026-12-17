# What a pair product loses, and what can store it

Independent analysis, 2026-12-17. **The structural limitation is real, but “one missing bond piece = one extra determinant evaluation” is not a necessary cost law.** The missing amplitude is a sum of determinant curvatures after tangent subtraction. Shared contractions evaluate that sum, and its neighbours, without independently evaluating every determinant. A fixed number of Lanczos factors still fails size consistency and has no repeated-round closure.

**The proposed one-determinant cure in item 89d is not established.** Its mixed-bond terms occur at the same order as the wanted terms, and its zero-start explanation of the old backflow results is incorrect for the recorded linear architecture. A particularly natural exchange-conditioned backflow reduces to a Jastrow at first order; this is an exact identity, verified below.

Tags: **[exact]** algebraic statements; **[cond: …]** statements requiring the named assumption; **[conj, p=…]** subjective forecasts. Numerical results are full finite sums and eigensolves in double precision, not statistically exact numbers or global optimization certificates. Energies are in \(J_1\) per site unless otherwise stated.

## 1. Define the lost part before describing it

Use the physical spin basis and a fixed fermion ordering:
\[
 D_f(x)=\eta(x)\det F_f(x),\qquad F_f(x)=f_{U(x),D(x)},\qquad
 \psi={\mathcal P D_f\over n_f},\quad n_f=\|\mathcal P D_f\|.
 \tag{1}
\]
The real symmetric matrix \(f\) gives a singlet; \(\eta\) must not be dropped when converting a pairing permutation to a physical spin exchange. \(\mathcal P\) is optional and commutes with \(H\). Let \(\Pi_T\) be the physical-Hilbert-norm orthogonal projector onto the state and every active pairing derivative. Define
\[
 R=(H-E)\psi,\qquad r=(1-\Pi_T)R,\qquad E=\langle\psi,H\psi\rangle.
 \tag{2}
\]
**[exact]** \(r\) is an amplitude vector, not a local-energy ratio. A smooth local refit of a step \(1+\alpha H\) loses \(\alpha r+O(\alpha^2)\). A finite nonlinear refit, a singular parametrization, or a distant second representation of the same state is not characterized by this tangent statement.

The projector depends on the metric. A log-loss fit on finitely sampled rows need not implement (2). The supplied 8×8 record explicitly has imperfect old-tangent subtraction: all 256 seeds capture 0.718/0.746 of its stored residual, whereas the joint old-plus-seed block satisfies the identity. That discrepancy does not refute exact closure.

### The exact bond identity

For bond \(b=(i,j)\), set \(v_b=e_i-e_j\), \(Q_b=I-v_bv_b^T\). Then
\[
 \Delta_b=Q_bfQ_b^T-f=v_bw_b^T+w_bv_b^T,\quad
 w_b=-fv_b+\tfrac12(v_b^Tfv_b)v_b,\quad
 \operatorname{rank}\Delta_b\le2 .
 \tag{3}
\]
Physical spin permutation satisfies \(T_bD_f=-D_{Q_bfQ_b^T}\). Since
\(\mathbf S_i\cdot\mathbf S_j=T_b/2-I/4\),
\[
 H\psi=-\frac14\sum_bJ_b\,\psi
       -\frac1{2n_f}\sum_bJ_b\,\mathcal P D_{f+\Delta_b}.
 \tag{4}
\]
Every restricted matrix change has rank at most two, so its determinant expansion terminates:
\[
 D_{f+\Delta_b}=D_f+D'_f[\Delta_b]+\tfrac12D''_f[\Delta_b,\Delta_b].
 \tag{5}
\]
**[exact; all symmetric pairing entries active]**
\[
 \boxed{r=-\frac1{4n_f}\sum_bJ_b(1-\Pi_T)
                \mathcal P D''_f[\Delta_b,\Delta_b].}
 \tag{6}
\]
With restricted pairing parameters, retain the first derivatives not in their tangent. With symmetry projection, sum amplitudes and derivatives over images before dividing by the projected amplitude.

This is a useful “singles/doubles” analogy, not a literal orthogonal Slater excitation decomposition: number/Gutzwiller/symmetry projection changes the geometry. A raw second derivative can have a large old-tangent component. In the explicit unoptimized 3×4 counterexample, **96.94% of the squared norm of the weighted raw curvature sum is tangent**. Saying that a pair product holds “none” of the cross term is therefore wrong.

Sources: [curvature_counterexample.tsv](curvature_counterexample.tsv), [compound_check.py](compound_check.py). The normal-part identity there has error \(3.4\times10^{-15}\).

## 2. Nodes, locality, and the audit of items 89a–89d

### 89a: determinant lemma correct; identification with the lost part incomplete

For \(F\) invertible and \(\Delta F=UV^T\), define \(M=V^TF^{-1}U\). Then
\[
 {D_{f+\Delta}\over D_f}
 =1+\operatorname{tr}M+\det M,\qquad
 \det M=ad-bc.
 \tag{7}
\]
**[exact]** This is the quadratic coefficient for a specified rank-two pairing change. Equation (6), including the factor \(-1/2\) multiplying the quadratic coefficient, the ordering sign, projection and normalization, is the lost amplitude. The formula \(r/\psi=\sum_bJ_b\kappa_b\) in 89a is not that identity.

A configuration-wise “move one up electron” operation leaves the physical singly occupied spin space. Its row/column split depends on slot ordering and on entries such as \(f_{ii}\), which never enter the original spin amplitude. It is not automatically a fixed, allowed pairing tangent. The simultaneous transformation (3) avoids this ambiguity.

### 89b: the apparent double pole cancels

**[exact]** A second compound minor of \(F^{-1}\) equals a complementary minor of \(F\), divided by \(\det F\), with the appropriate sign. Hence
\[
 D_f\det(V^TF^{-1}U)=\tfrac12D''_f[\Delta,\Delta]
 \tag{8}
\]
is polynomial and finite even when \(F\) is singular. The individual \(ad\) and \(bc\) can each have a double pole; their leading poles cancel at a generic simple determinant zero.

For example, \(F=\operatorname{diag}(\epsilon,1,2)\), \(U=V=(e_1,e_2)\):
\[
 \det F=2\epsilon,\quad \det M=1/\epsilon,\quad
 \det F\,\det M=2.
 \tag{9}
\]
The checked values at \(\epsilon=10^{-2},10^{-4},10^{-6}\) are all 2 to roundoff. The broken double-pole formula gives 200, 20000, 2000000.

**[cond: a simple zero and a nonzero residual there]** \(r/\psi\) has a simple pole, while \(r\) stays finite. At higher-rank matrix singularities the determinant and cofactors can vanish at different orders; there is no universal pole exponent. At a zero caused by cancellation between projected images, the total amplitude can vanish with every component matrix nonsingular.

Thus “near zeros” means that a ratio is difficult to represent or sample. It does not mean that the lost amplitude exists only on zero configurations. On a finite spin configuration set, generic parameters have no exact zeros at all. The measured low-amplitude weight concentration is evidence about those states, not a nodal-support theorem.

### Local operator, generally nonlocal amplitude dependence

**[exact]** Each \(T_b\) acts on two sites. Its amplitude ratio nevertheless depends on the whole configuration through \(F^{-1}\); changing remote occupations changes the restricted matrix. The tangent projector in (6) adds another global operation.

Two different locality questions must be separated:

* Covariance between bond scores: \(K_{bc}=\sum_x z_b(x)z_c(x)\), where \(z_b=(1-\Pi_T)\mathcal P D_{f+\Delta_b}/n_f\).
* Predictability from a local spin patch: for \(q_b=z_b/\psi\), the best patch-only squared-norm share is
  \[
   {\|\mathbb E_{\psi^2}[q_b\mid x_{\rm patch}]\|_{\psi^2}^2
       \over \|q_b\|_{\psi^2}^2}.
   \tag{10}
  \]

Small distant-bond covariance does not imply a locally computable score. The exact small-case radius-one conditional means explain only 22–43% of the normal bond-score norm on the checked bonds. These are geometry-dependent numbers, not a radius-two 8×8 prediction. Full distance-binned correlations and Born-decile weights are in [locality.tsv](locality.tsv) and [node_deciles.tsv](node_deciles.tsv).

### 89c: additive now, disconnected products later

**[exact]** The first step and (6) are sums. For independent fragments,
\[
 (1+\alpha H_A+\alpha H_B)\psi_A\psi_B
\]
omits the \(\alpha^2H_A\psi_AH_B\psi_B\) term in
\[
 [(1+\alpha H_A)\psi_A][(1+\alpha H_B)\psi_B].
 \tag{11}
\]
A fixed global truncation therefore generally fails fragment factorization. This limitation belongs to the globally truncated Lanczos step itself as well as a truncated determinant sum.

The quantitative power laws in FOUNDATIONS F2 concern symmetry-projected **Slater determinants for the Hubbard model**, not singlet-pair-product fixed-node errors for this spin Hamiltonian. They motivate caution; they do not supply a scaling exponent here. [Rodríguez-Guzmán et al.](https://arxiv.org/abs/1408.2567)

### 89d: a determinant does not supply independent doubles automatically

If \(t_b,s_b=O(\sqrt{|\alpha|})\), write the proposed matrix as
\[
 F_{\rm eff}=F+\sqrt{|\alpha|}A+|\alpha|B,\qquad
 A=\sum_b(t_b/\sqrt{|\alpha|})R_b+(s_b/\sqrt{|\alpha|})C_b .
\]
Its amplitude contains
\[
 D(F_{\rm eff})=D+\sqrt{|\alpha|}D'[A]
 +|\alpha|\{D'[B]+\tfrac12D''[A,A]\}+\cdots .
 \tag{12}
\]
**[exact]** The \(b\ne c\) terms in \(D''[A,A]\) occur at order \(|\alpha|\), just like the wanted same-bond terms. They are not the order-\(\alpha^2\) disconnected products of successive physical steps. With parameters instead \(O(\alpha)\), all these curvatures arrive too late, at order \(\alpha^2\).

Moreover, the coefficients \(t_bs_c\) form a rank-one matrix; independently prescribed same-bond coefficients form a diagonal matrix of generally growing rank. Multiple channels can raise that rank, but a single channel does not. This coefficient-space obstruction is conditional on independence of the corresponding physical curvature vectors after projection; physical identities can reduce the required rank.

The checked 3×4 example replaces the independent bond sum by the curvature along \(\sum_b\sqrt{J_b}\Delta_b\). Its normal-part relative error is **3.26**, and its cosine with the wanted normal vector is **−0.413**. This disproves automatic closure; it does not disprove every nonlinear backflow.

“Returning the linear terms to \(f\)” also requires proof. A configuration-dependent \(D'[A(x)]\) need not belong to the old tangent. If a configuration-independent matrix displacement is cancelled at matrix level, its determinant curvature is cancelled with it. A flat tangent direction can give a second-order escape at a singular parametrization, but a generic regular point does not acquire arbitrary normal directions that way.

Finally, the recorded October implementation is **linear** in its backflow arrays:
\[
 F_{\rm eff}=F+M_1(u_1,x)+M_2(u_2,x).
 \tag{13}
\]
The arrays start at zero but their derivatives generally do not. This is visible in [cx_c1fit.py](../../../ansatz/code/cx_c1fit.py), lines 178–195. Zero initialization does not establish a bilinear saddle, and does not invalidate G4/C11. Those runs also do not prove a global representability floor.

## 3. What can and cannot be said about the number of pieces

A single residual is one vector: it can always be called “one piece” if evaluating that vector is allowed. A meaningful count must specify a dictionary and an evaluation algorithm.

**[cond: \(M\) independent comparable fragments, one elementary normal direction per fragment]** Write orthonormal fragment excitations \(z_\ell\) and
\[
 r=\sum_{\ell=1}^{M}c\,z_\ell .
\]
Any \(k\) dictionary members capture exactly \(k/M\). Thus a fixed fraction requires \(k=\Theta(M)=\Theta(N)\). Finite-range correlations give analogous bounds only with a well-conditioned Gram matrix and delocalized overlaps; bounded correlation length alone is insufficient.

More generally, with \(r=Zc\), \(K=Z^\dagger Z\), a subset \(I\) captures
\[
 s_I={(Kc)_I^\dagger K_{II}^{+}(Kc)_I\over c^\dagger Kc}.
 \tag{14}
\]
For example, a uniform lower bound on relevant \(K_{II}\) eigenvalues and
\(\max_i|(Kc)_i|^2=O(\|r\|^2/B)\) imply \(s_I=O(k/B)\). These assumptions must be measured, not inferred from “local Hamiltonian.”

**[exact counterexample to a universal linear law]** If the unprojected \(f\) is lattice invariant and the state is projected onto the invariant lattice sector, bond seeds in one symmetry orbit coincide. On a square lattice, two bond types can then suffice. Projecting a general \(f\) does not give this property. The supplied 8×8 \(f\), far from invariant, is not that counterexample.

For repeated actions, \(H^mD_f\) has at most \(B^m\) exchange words before identities and symmetry reduction. This is an upper bound, not a minimal representation theorem. In the independent-fragment example, order \(m\) contains \(\binom{M}{m}\) distinct disconnected excitations. At fixed local correction \(t\), the product \(\prod_\ell(|0\rangle+t|1\rangle)_\ell\) has a binomial distribution of excitation number with mean \(Mt^2/(1+t^2)\). A fixed excitation-degree truncation loses its norm as \(M\) grows.

The exact normalized fidelity of its degree-one truncation is
\[
 F_1={1+Mt^2\over(1+t^2)^M}.
 \tag{15}
\]

| Independent fragments \(M\) | Pieces for half the one-step norm | \(F_1\), \(t=0.2\) |
|---:|---:|---:|
| 4 | 2 | 0.99157 |
| 16 | 8 | 0.87561 |
| 64 | 32 | 0.28928 |

Source: [fragment_scaling.tsv](fragment_scaling.tsv). A product stores these disconnected terms implicitly with \(O(M)\) work. This proves a structural limitation of that truncation, not an exponential lower bound for every wavefunction representation. The globally small-step regime itself shrinks with system size; for independent fragments \(|\alpha|\sqrt N\ll1\) is needed for a small global Hilbert displacement.

## 4. Containers: what they hold and what they cost

Let \(n=N/2\), \(B=O(N)\) bonds, \(G\) symmetry images, and \(K\) independently listed components. “No cost growing with pieces” cannot literally mean no work to read \(K\) independent coefficients. The useful goal is to eliminate a multiplicative factor \(K\) in determinant work, or to encode products without listing their expansion.

| Container | First and second order around entry | Keeps incumbent at entry? | Fragment size consistency | Amplitude cost and limitation |
|---|---|---|---|---|
| One configuration-independent PP | \(D'[\delta f]\); constrained \(D''[\delta f,\delta f]/2\) | Yes | Yes for block-factorizing pairing and compatible projection | \(O(GN^3)\); its normal residual remains |
| \(K\) independently optimized PPs | Arbitrary listed additive directions; coefficient–pairing cross derivatives | Yes, new coefficients zero | Generally no at fixed \(K\) | \(O(GKN^3)\); products require additional components |
| **Tied exchange sum / one stored Lanczos factor** | Entire \(r\) at zero gate; mixed \(H D'[\delta f]\), but no independent \(H^2D\) at fixed \(f\) | Yes | No | Shared contractions: \(O(G(N^3+B))\) for one full factor; see below for neighbour costs |
| **One local configuration-dependent determinant** | \(D'[B(x)]\); \(D'[C(x)]+D''[B(x),B(x)]/2\), with forced cross terms | Yes when dressing zero | Conditional on fragment-local rules, block pairing and factorizing projection | One determinant plus assembly; no general closure theorem; can break total spin |
| Hidden-fermion/block determinant | Schur complement \(F-UV\): at \(U=V=0\) first derivative zero, second \(-D'[UV]\); at \(U=U_0,V=0\), active linear directions | Yes with identity auxiliary block | Conditional on fragment-local auxiliary blocks | \(O(G(N+h)^3)\); \(h=O(N)\) still cubic, but fixed \(h\) restricts rank |
| PP times Jastrow/CPS/RBM product | \(\psi\sum u_c\); product or exponential supplies prescribed disconnected products, with diagonal restrictions | Yes, factors initially one | Yes for fragment-local factors and factorizing base | PP cost plus feature evaluation; finite regular factors cannot fill existing zeros |
| Operator exponential / product of exchange gates / coupled-cluster type form | Full \(H\psi\); exponential supplies \(H^2\psi/2\), ordered gates differ by commutators | Yes | Yes for fragment-separated generators | Compact notation does not make generic spin-basis amplitudes cheap; field sums or tensor contraction remain |
| Fixed-bond-dimension MPS / PEPS / string products | Tensor variations and their cross terms; no universal \(r\) closure | Not necessarily at bounded bond dimension for an arbitrary PP | Conditional on fragment-factorizing tensors | MPS has polynomial contraction at fixed bond dimension; standard exact 2D PEPS contraction grows exponentially with width |

Real positive exponentials also preserve the sign on every nonzero configuration. Signed polynomial/CPS factors can introduce sign changes and new zeros, but retain the base's old zeros. Arbitrary singular multipliers \(1+\alpha R/\psi\) can formally encode the step on nonzero support; they merely hide its evaluation and nodal problem.

That zero-preservation statement concerns a factor multiplying the **final state**. A configuration-dependent factor inserted before a non-diagonal projection can change projected zeros. Full total-spin projection is especially instructive: on a singlet,
\[
 \mathcal P_{S=0}\,\sigma_i^z\sigma_j^z\psi
   ={4\over3}\,\mathbf S_i\cdot\mathbf S_j\psi.
 \tag{15a}
\]
**[exact]** Thus a fully spin-projected two-body Jastrow has complete first-order Lanczos capture. This does not rescue an inexpensive multiplicative evaluator: a spin rotation mixes configurations, and evaluating the finite projected correlator generally reintroduces an operator/auxiliary-field sum. A global spin projection also does not factorize arbitrary spin-contaminated fragments. It is not the lattice-plus-spin-flip projection used in the earlier small projected PP checks. Equation (15a), including a broken omitted-projection control, is checked in [compound_verification.json](compound_verification.json).

The local-backflow literature supports the representation class and fragment-factorization logic, not exact closure here. Hubbard doublon–holon constructions rely on charge configurations absent from the singly occupied spin Hilbert space. [Tocchio et al. 2008](https://arxiv.org/abs/0805.1476), [Tocchio et al. 2011](https://arxiv.org/abs/1102.3017). CPS provide inexpensive multiplicative local correlators; their existence does not remove a base wavefunction's nodes. [Changlani et al.](https://arxiv.org/abs/0907.4646)

A configuration-independent hidden block with an invertible auxiliary block is just another pairing matrix by its Schur complement. It adds no capacity outside the original unrestricted PP. The configuration dependence or non-Gaussian constraint, and its evaluation cost, is the essential extra ingredient.

### Shared contractions remove a determinant-count assumption

**[exact, nonsingular component matrix; fixed exchange-word length]** Precompute
\[
 G_F=F^{-1},\quad f_{:,D}G_F,\quad G_Ff_{U,:},\quad
 f_{:,D}G_Ff_{U,:}.
 \tag{16}
\]
This costs \(O(N^3)\) and stores \(O(N^2)\) entries. One site transposition is a rank-two pairing update; two transpositions are rank at most four. Each corresponding ratio is a 2×2 or 4×4 determinant whose entries use only the affected sites in (16).

[compound_check.py](compound_check.py) implements the contractions, including overlapping bonds and the required corner term. It compares all \(48^2\) two-exchange pairs on each of three 3×4 configurations with direct determinants: maximum errors \(1.8\)–\(3.2\times10^{-15}\). Omitting the corner fails by 5.9–7.4.

Consequently, a tied sum of \(K\le B\) copies has fresh-amplitude cost \(O(G(N^3+K))\). Its complete Hamiltonian-neighbour sum has a constructive upper bound \(O(G(N^3+BK))\), using two-exchange contractions. For \(B,K=O(N)\), this is still cubic at leading order, with substantial constants. These are operation bounds, **not an 8×8 wall-time benchmark**. At a singular component one needs pivot/cofactor fallbacks; cancellation between symmetry images demands amplitude-level accumulation.

This applies only while the pair matrices remain exact permutations of one common \(f\). Free independently refitted matrices lose this reuse. The supplied 17× measured cost describes its implementation, not a lower bound. The older project record already distinguishes fast rank-2/4 plain-PP kernels from expensive backflow updates; its quoted 5.4× and 36.5× refer to different pipeline baselines, and the latter is not 36.5× plain PP. See [PLAN_pfaffian.md](../../../PLAN_pfaffian.md), T2 and the November 1 correction. I have not rebenchmarked those historical timings.

A fixed-degree stored family
\[
 \chi(f,\beta)={ [I+\beta(H-E_a)]D_f\over
                    \|[I+\beta(H-E_a)]D_f\|}
 \tag{17}
\]
refits \(f,\beta\) each round instead of appending another factor. It preserves singlet symmetry and the cost bound. Its next step contains \(\beta H^2D_f\), so exact first-round storage is not exact repeated storage.

A fixed degree-two polynomial can additionally hold the second step from the same base exactly. This is the same finite-degree tradeoff, not indefinite closure: a degree-\(p\) direct contraction construction enumerates up to \(B^p\) words per amplitude and \(B^{p+1}\) per neighbour sweep, with small determinants of increasing size. Shared contractions remove repeated large factorizations; they do not make increasing polynomial degree free. No degree-two performance result is claimed here.

### An exact trap for the simplest exchange-conditioned backflow

The tested one-determinant family is
\[
 f_{\rm eff}(x)=f+\sum_b\theta_b A_b(x)\Delta_b(f),\qquad
 A_b(x)=\tfrac12(1-\sigma_i\sigma_j).
 \tag{18}
\]
All pairing entries and bond coefficients are refitted; no layer is added. Its assembly can exploit the two-row/two-column support of \(\Delta_b\). It factorizes on disconnected fragments, preserves spin flip, and need not preserve total spin.

For parallel spins \(\Delta_bF\) has rank one and swaps two rows or two columns. Thus \(D'_f[\Delta_b]=-2D_f\) on that subset. **[exact]**
\[
 A_bD'_f[\Delta_b]=D'_f[\Delta_b]+(1+\sigma_i\sigma_j)D_f,
 \quad
 \boxed{(1-\Pi_T)A_bD'_f[\Delta_b]
       =(1-\Pi_T)\sigma_i\sigma_jD_f.}
 \tag{19}
\]
For a projected state, apply \(\mathcal P\) to both sides first. This gate supplies exactly the corresponding **pre-projection Jastrow tangent**, not a new independent double-exchange direction. Its nonlinear curvature may still help, but the first-order promise is absent.

This does not cover every environment feature, neural backflow or hidden-fermion determinant. Those need their own derivative and cost calculations. No evidence here ranks an untested expressive neural container above the tested forms.

### What the project records actually constrain

* **S174:** three plain-PP rounds worked, then tangent capture fell. This supports a local form limitation, not global impossibility of every finite PP refit.
* **S176:** two-body Jastrow 0.004; tied environment pairing 0.032 versus null 0.037; random score products ineffective. The first is directly relevant to (19). None is a complete curvature-cone measurement of arbitrary backflow.
* **S178:** bond directions work, but greedy compression is gradual; 16 pieces have train/held shares 0.256/0.490, with heavy-row sensitivity.
* **S179:** the final seeded round succeeds and beats controls. Its earlier “fit failed” verdict was withdrawn. Its stored norm share remains unmeasured; the fixed-node gain is not a substitute for that share.
* **G3:** fixed PP failed its particular test; the backflow branch was inconclusive without the relevant tail-weighted training.
* **G4/C11:** no resolved gain in 400 SR steps for the recorded 3×3 backflow. That is a finite optimization result. Equation (13) rules out dismissing it solely as a bilinear zero-start saddle.

These are readings of the requested records, not newly reproduced 6×6/8×8 measurements.

## 5. Exact small cases and finite stored rounds

Scripts: [lost_part_check.py](lost_part_check.py), [compound_check.py](compound_check.py), [audit_results.py](audit_results.py).
Predictions, definitions and the geometry correction are recorded in [THEORY_BEFORE_RUN.md](THEORY_BEFORE_RUN.md).

Enumerated spaces: 3×4 has 924 \(S^z=0\) configurations; 4×4 has 12870. The initial states are **unprojected real singlet PPs**, all off-diagonal symmetric pairing entries active. This avoids the already-known saturation of the tiny fully projected 4×4 singlet sector. Two deterministic initial pair matrices, seeds 1201 and 1202, were separately optimized. They are different local basins, not Monte Carlo chains.

A 2×6 preliminary case reaches the exact rung-singlet energy −0.75/site because of width-two periodic bond multiplicity. It is retained as a known-case result and excluded from capture comparisons. The original failed attempt triggered the explicit near-zero guide guard; no amplitude floor was inserted. Its trace is retained in scratch.

Every round uses the same exact target
\[
 t_k={\chi_k-0.08(H-E_k)\chi_k\over
                \|\chi_k-0.08(H-E_k)\chi_k\|}.
 \tag{20}
\]
A deterministic squared-amplitude-distance fit refits the same stored family. There is no growing list, log loss, stochastic gradient, new sampling or fixed-node acceptance gate.

**Optimization limit:** base fits have a 180-iteration cap; round fits 140. The 4×4 seed-1201 base retains a 2.39% ordinary tangent share and is not stationary. All tested backflow fits hit the iteration cap; some 4×4 PP/Lanczos fits also do. Their achieved states and exact grades are reported, but these endpoints are **not nonlinear capacity bounds or certified optima**. The first-order identities and captures do not depend on fitting these endpoints globally.

### Initial lost-part capture

| Lattice, seed | Old tangent share | All bond copies | Eq. (18), equal to Jastrow | One Lanczos factor | Greedy \(k_{50}/B\) | Lost weight in lowest Born decile |
|---|---:|---:|---:|---:|---:|---:|
| 3×4, 1201 | \(1.2\times10^{-9}\) | 1.000 | 0.05758 | 1.000 | 22/48 | 0.8146 |
| 3×4, 1202 | \(8.2\times10^{-10}\) | 1.000 | 0.09543 | 1.000 | 12/48 | 0.7483 |
| 4×4, 1201 | 0.02388 | 1.000 | 0.07102 | 1.000 | 19/64 | 0.7087 |
| 4×4, 1202 | \(1.8\times10^{-10}\) | 1.000 | 0.06955 | 1.000 | 22/64 | 0.7002 |

Sources: individual anatomy tables and [anatomy_summary.tsv](anatomy_summary.tsv). Shares refer to squared Hilbert norm of the **lost** direction, except the explicitly labelled old-tangent column. The lowest decile contains 10% of Born probability, not 10% of configurations. Greedy counts are constructive upper bounds on the optimal subset size, not optimal-cardinality certificates.

The size comparison shows no dramatic collapse to a few individual bond copies. It does **not** establish \(k\propto N\): the odd 3×4 torus differs geometrically from the square, and optimization basins matter. [residual_spectrum.tsv](residual_spectrum.tsv) separates covariance eigenmodes from individual-bond subset counts; those are not interchangeable notions of dimension.

Indeed, in the computed covariance eigenbasis only one or two **collective** modes hold half the residual, despite needing 12–22 individual bonds greedily. Each collective mode uses many bonds; this is not automatically a cheap new amplitude. The weighted total-to-diagonal variance ratio is 0.058/0.107 at 3×4 and 0.459/0.448 at 4×4, showing substantial cancellation rather than independent equal pieces. Mode counts inside a degenerate eigenspace are basis dependent. These observations are another reason not to infer intrinsic high dimension or a size exponent from the greedy piece count alone.

### Fixed-node energy after every stored round

The actual lattice fixed-node matrix is
\[
 (H_{\rm FN})_{xy}=
 \begin{cases}H_{xy},&x\ne y,\ H_{xy}\chi_x\chi_y<0,\\0,&x\ne y,\ H_{xy}\chi_x\chi_y>0,\end{cases}
\quad
 (H_{\rm FN})_{xx}=H_{xx}+
 \sum_{y:\,H_{xy}\chi_x\chi_y>0}H_{xy}{\chi_y\over\chi_x}.
 \tag{21}
\]
All reported guides have nonzero support above the numerical guard. Every solve checks \(H_{\rm FN}\chi=H\chi\), the eigen residual and \(E_0\le E_{\rm FN}\le E_{\rm var}\).

Representative full sequences, seed 1201:

| Lattice, container | Round 0 | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---:|---:|---:|---:|---:|
| 3×4, PP | −0.51674703 | −0.51674703 | −0.51674703 | −0.51674703 | −0.51674703 |
| 3×4, one Lanczos factor | −0.51674703 | −0.51684988 | −0.51691037 | −0.51694630 | −0.51696791 |
| 3×4, Eq. (18) backflow | −0.51674703 | −0.51675064 | −0.51675252 | −0.51675353 | −0.51675410 |
| 4×4, PP | −0.52560829 | −0.52562686 | −0.52564145 | −0.52565330 | −0.52566376 |
| 4×4, one Lanczos factor | −0.52560829 | −0.52655680 | −0.52704583 | −0.52731916 | −0.52748499 |
| 4×4, Eq. (18) backflow | −0.52560829 | −0.52562170 | −0.52562749 | −0.52563080 | −0.52563292 |

Exact ground energies: −0.517032152155426 (3×4), −0.528620209462177 (4×4). Seed 1202 independently gives four decreasing Lanczos-family FN energies, ending at −0.5169231364 and −0.5276798376, respectively.

The finite stored norm share \(1-\|t_k-\chi_{k+1}\|^2/\|t_k-\chi_k\|^2\) for the one-factor family is:

| Case | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---:|---:|---:|---:|
| 3×4, 1201 | 1.0000 | 0.9751 | 0.8738 | 0.6827 |
| 3×4, 1202 | 1.0000 | 0.9625 | 0.8119 | 0.5596 |
| 4×4, 1201 | 1.0000 | 0.9748 | 0.8728 | 0.6885 |
| 4×4, 1202 | 1.0000 | 0.9669 | 0.8360 | 0.6189 |

Thus the compact factor stores several useful rounds without adding pieces, while its stored share decays. This is not a proof of indefinite convergence. For Eq. (18), seed-1201 shares fall from 0.0576 to 0.0076 at 3×4 and from 0.0704 to 0.0148 at 4×4; nonlinear optimization caps prevent treating that decay as an expressibility theorem. The 4×4 seed-1202 backflow FN energy actually worsens from round 2 to round 3 despite its variational improvement.

Full \(E_{\rm var}\), variance, parameter-gradient norm, fit status, step norm, overlap to the initial state, sign-change Born weight and \(\langle S^2\rangle\) are in [rounds_summary.tsv](rounds_summary.tsv). The PP and Lanczos families remain singlets to roundoff. Backflow has small but nonzero spin contamination; for 4×4 seed 1201 it reaches \(\langle S^2\rangle=0.00297\). That symmetry loss is part of the candidate's cost, not hidden.

There are 48 stored transitions in total. Of these, 24 hit the iteration cap: 16 backflow, four PP and four Lanczos-family fits. The maximum FN eigen residual over all 60 graded states is \(1.97\times10^{-9}\) in total-energy units. Exact enumeration removes sampling error; it does not remove optimization error.

### Known cases and broken controls

[verification.json](verification.json) records the dimer energy −3/4; exact agreement with the sibling 4×4 Hamiltonian after its Marshall-gauge transformation; the 4×4 ground energy; the singlet test; singular cofactors; determinant/exchange identities; and finite-difference derivatives for all three containers. Correct directional-derivative errors are below \(1.4\times10^{-10}\).

Deliberately wrong exchange sign, omitted determinant trace contraction, double-pole counting, omitted FN diagonal, zero gradients and omitted two-swap corner all fail. [compound_verification.json](compound_verification.json) tests the forced-cross-term counterexample and shared contractions. [audit.json](audit.json) reconstructs saved wavefunctions and energies and rejects deliberately corrupted energy records.

## 6. Ranking and the deciding 6×6/8×8 measurements — no training

**My first choice for a bounded diagnostic is the compact tied one-Lanczos-factor family (17).** It has exact entry capture, preserves the incumbent and singlet symmetry, and its evaluation cost can be tested independently of fitting. It is an economical finite-round container, not the size-consistent endpoint.

**The second concrete container assessed is the exchange-conditioned determinant (18).** It has the fragment-factorization property that (17) lacks, but I now rank it well below (17): its entry mechanism reduces to Jastrow, and its achieved nonlinear gains are weak. I would not launch a training campaign for it. Richer environment-dependent or hidden-fermion variants remain unranked possibilities; they earn consideration only after their own tangent/curvature and neighbour-update calculations pass. The finite-round results here validate neither their capacity nor their optimization.

The requested no-training decision uses existing **single-PP** snapshots at matched stages, especially \(\psi_2,\psi_3\). A sum such as the grown \(\psi_4\) cannot be asserted to enter one determinant exactly; applying a dressing separately to its components preserves the sum's existing cost. Do not silently substitute that for compression.

1. **Rebuild the lost vector consistently.** Evaluate stored amplitudes, actual pairing derivatives and exchanged amplitudes on the existing rows and their existing/evaluable neighbour union. Jointly project the old and new columns using one metric, check (4), report rank/ridge dependence, and evaluate fitted diagnostic projections on untouched rows. This is linear algebra on frozen states, not network training. Use amplitude-level differences and preserve symmetry-image sums; do not subtract a previously overfit ratio residual.

2. **Measure dictionary scaling and locality separately.** Compute \(K\), \(Kc\), residual-aligned eigenmode weights, greedy \(k_{50}/B\), the variance ratio \(c^\dagger Kc/\sum_b c_b^2K_{bb}\), and patch conditional-mean ceilings such as (10). Separate bond orbit, position and distance; compare actual matched-quality 6×6/8×8 states. Record Born-decile and largest-contribution sensitivity. Two sizes can test the proposed 30–45/144 versus 64/256 comparison, but cannot establish an asymptotic law.

3. **Distinguish first-step closure from second-step closure of (17).** On frozen \(f\), form \(\chi_\beta\) and its tangent columns
   \[
    [I+\beta(H-E_a)]D'_f,\qquad (H-E_a)D_f,
   \]
   then measure the share of \((H-E_\beta)\chi_\beta\) they capture. This requires two-exchange amplitudes, obtainable from frozen PP contractions without sampling or training. It is the relevant warning for repeated storage; the 100% entry score is automatic and cannot decide it.

4. **Give backflow its actual test.** First verify (19) for the minimal gate, with \(\mathcal P\) inside the calculation. For the proposed richer architecture evaluate its true cofactor-weighted first derivatives. Then, on the same frozen rows, test selected second-derivative directions after removing the old tangent and after charging for all forced mixed terms. A freely fitted linear combination of all Hessian columns is only an optimistic span upper bound: an actual one-determinant displacement has a constrained outer-product coefficient tensor. To test 89d, evaluate the full mixed expression (12), not just its selected diagonal terms. If a direction is claimed to preserve the state to first order, verify its full tangent cancellation and its finite-\(\epsilon\) scaling explicitly.

5. **Charge the neighbour sweep.** Benchmark frozen amplitudes and all Hamiltonian-neighbour amplitudes at identical precision and image count, comparing shared rank-2/4 contractions with the proposed backflow update. Record the observed update rank and near-singular fallback frequency. A cheap fresh amplitude with an expensive full neighbour sweep does not meet the FN-guide requirement.

Suggested decision thresholds, not theorems: keep (17) as a finite-round candidate if its next-step tangent share remains at least 0.2 on robust held-out diagnostics and the shared kernel stays within a pre-agreed constant cost factor. Drop it as a long-term solution regardless if fragment factorization is mandatory. A backflow proposal should capture at least 0.2 of the lost part in an **attainable** direction, preserve the incumbent to the claimed order, and pass the neighbour-cost test before it is preferred.

**[conj, p=0.65]** A carefully implemented shared-contraction family (17) will be more useful per evaluation than the minimal backflow (18) for the next few rounds of the current single-PP 8×8 state. Kill: robust next-step capture below 0.2, or an attainable backflow direction with greater captured norm per measured neighbour-sweep cost. This forecast does not cover arbitrary neural backflow.

Existing 8×8 rows alone cannot certify a new fixed-node energy. They can choose a representation and expose a failed mechanism. Existing exact 6×6 amplitude tables can also support static line evaluations of (21), if their support and symmetry conventions are respected. No new large-lattice grading or training was performed here.

## 7. How this could be wrong

* The tested backflow is one concrete family. Its Jastrow-equivalent entry tangent does not rule out more useful environment rules, hidden orbitals, finite nonlinear branches or singular parametrizations.
* The finite-round fits are local and capped, particularly for backflow. Their weak gains are achieved results, not optimal-capacity bounds. Three locally stationary-looking bases and one visibly nonstationary base do not prove global PP exhaustion.
* The input states are unprojected small-cluster singlets. The 8×8 stored state is symmetry projected and differently optimized. Small-case percentages and geometry trends must not be transferred as predictions without the frozen-state diagnostics.
* Size consistency concerns independent fragments. It is a useful structural constraint, not a theorem that a non-size-consistent family cannot give valuable finite-lattice improvements.
* Near nodes, inverse formulas and projected-image cancellation can lose precision even when the polynomial identity is regular. Amplitude/cofactor checks and fallback costs remain necessary.
* Hilbert-norm storage, variational energy and fixed-node energy are different quantities. The observed worsening of one backflow FN round illustrates this directly.
* Shared-contraction operation counts are proven by the implemented algebra, but production timing, caching, batching and stable projected ratios may change practical constants. Independently refitted determinants do not satisfy the tying assumption.
* No general no-go theorem for cheap, exact, size-consistent representations of all repeated corrections has been proved. What is ruled out is the automatic closure claim for the specified one-deformation construction.

## 8. Reproduction, provenance and completion

CPU only; no cluster jobs, new packages or deletions. New artifacts are confined to this directory and
/scratch/a/A.Otaifi/astra/2026-12-17_j1j2_lost_part/.
The early ANSWER.md was written before numerical checks and updated during the work.

~~~bash
python3 lost_part_check.py --phase verify
python3 lost_part_check.py --phase run --lattices 2x6 3x4 4x4 --seeds 1201 1202
python3 compound_check.py
python3 audit_results.py
~~~

The main script adapts the already checked sibling Hamiltonian/cofactor code; its 4×4 Hamiltonian is independently compared with that sibling. No installed exact-diag skill was found in the accessible skill trees. The literature wiki was consulted first; it had no relevant backflow/CPS source page. The local paper-search wrapper stalled while listing tools and was interrupted; primary arXiv/publisher sources were then checked through the web tool. No literature ingestion or project-record edits were made.

[manifest.json](manifest.json) hashes code, tables, report, read-only inputs and scratch arrays/logs; it excludes its own hash. [audit_results.py](audit_results.py) regenerates the manifest after report edits with the flag --manifest-only.

Scratch also retains lost_part_check_run_version.py, the source used for the nontrivial stored loops. The final script differs only by marking the excluded near-eigenstate greedy table undefined; that known case and the main verification suite were rerun after the reporting correction.

**Delivered:** exact anatomy and corrections to 89a–d; conditional piece-count laws and counterexamples; first/second-order and cost classification; full-enumeration capture and four stored rounds for both concrete containers and the PP control at two nontrivial sizes/two starts; known and deliberately broken controls; and the frozen-state 6×6/8×8 decision procedure. **Not established:** an asymptotic square-lattice exponent, a globally optimal nonlinear fit, or a cheap size-consistent family guaranteed to store arbitrarily many rounds.

