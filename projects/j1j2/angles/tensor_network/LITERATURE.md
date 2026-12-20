# Fermionic tensor networks as a storing form: what the five papers say (tensor angle, 2026-12-20)

Marks: [full] read in full by me (arXiv HTML, all sections incl. appendices; 2306.10457: main text only, its SM is a separate PDF
not read); [abs] abstract or citation only; [inf] my inference. Derivations: notebook_storing_2026-12-20.md (S1-S6).

## The common object [full, 2208.04566 Eqs. 3-10; 2611.26604 Eqs. 3-4, 13]
A Gaussian fermionic PEPS (GfPEPS): per site a Gaussian state of the physical modes and Lambda virtual modes per link, links
closed by maximally entangled virtual pairs. Its physical state is Gaussian, with correlation matrix
G_k = A + B (D + G^omega_k)^(-1) B^T (one-site cell). Gutzwiller projection is a local gate diag(sqrt z,1,1,0) on each tensor
(z = 0 at half filling), so P_G|GfPEPS> is an ordinary fPEPS of bond D = 2^Lambda (spin SU(2) bilayer: 4^M, M per spin).
For OUR use [inf, S1]: at a spin configuration the projection is 1, so the amplitude is the Gaussian overlap, i.e. our
determinant again. The tensor form changes nothing until a step is applied.

## Per paper

**arXiv:2208.04566** Yang, Zhang, Liao, Tu, Wang, PRB 107, 125128 (2023) [full].
- Form: |Psi> = P_G [prod_links <omega_ij|] [prod_i |A_i>], |A_i> Gaussian, fitted to a d-wave BCS state by minimising
  <H_BCS> over Gamma = X^T J X (Eqs. 3, 10-12); then P_G on each tensor (Eq. 14); infinite-lattice VUMPS contraction.
- Assumption: translation invariance (one-site cell); BCS ground state approximable at small Lambda; boundary conditions chosen to
  keep the d-wave nodes off the k-grid (APBC along y, footnote to Sec. II.1); expectation values, not amplitudes.
- Our problem breaks: [inf] our f is not translation invariant (0.92 overlap with an invariant one); periodic 8x8 puts
  k = (pi/2, pi/2) ON the grid, where a nodal BCS state has an exact zero mode; we need amplitudes, which the paper never uses.
- Number: only Lambda = 2, 3 (D = 4, 8); "bisection search of z is unaffordable for Lambda = 3"; t-J energy per hole down to
  -1.32, ABOVE direct fPEPS optimisation (Fig. 7 text). No fidelity to the BCS state is quoted.

**arXiv:2208.04623** Li, von Delft, Tu, PRB 107, 085148 (2023) [full].
- Form: number-conserving GfPEPS, |Psi> = <I|T>, T = prod_q d+_q a local Slater determinant (Eq. 4),
  C_out(k) = A - B[D + C_in(k)]^(-1) B^+ (Eq. 13); spin-1/2 by two copies and P_G, bond 4^M.
- Assumption: same number of occupied modes at every k, so no Fermi surface even at finite size (Sec. II.2) [full];
  translation invariance.
- Our problem: a paired (BCS) state, not number conserving per k, so this U(1) version does not apply to our pair product
  directly [inf]; the BCS version of 2208.04566 does.
- Number: energy error of the Gaussian part falls exponentially in M for Dirac states (Fig. 4a, values not in the text, not read
  off the plot); projected PEPS built only at D = 4 and 16; "the size of real-space PEPS tensor ... grows exponentially when
  increasing M. This turns out to be the bottleneck" (Sec. IV).

**arXiv:2306.10457** Niu, Li, Chen, Poilblanc, PRB 109, L081107 (2024) [full main text; SM not read].
- Form: bilayer U(1)-GfPEPS (one per spin), P_G on top, bond 4^M; CTMRG with chi = 110.
- Assumption: chiral topological parent; the GfPEPS chiral no-go (Dubail-Read [abs]) shows up only as weak gossamer tails
  (~1e-5 in correlations at M = 2, Fig. 2c text).
- Our problem: not chiral, so the obstruction is irrelevant to us [inf]. Shows projected GfPEPS are a faithful parton tool,
  says nothing on amplitudes, steps or truncation.
- Number: M = 2 (D = 16 after projection) is where they work; the authors leave "variational manifolds for spin models" as
  future work, i.e. no J1-J2 energy exists in this line.

**arXiv:2611.26604** Chi, Chen, Chan (preprint, 2026) [full, incl. App. A-G].
- Form: psi(n) = <n|G_theta(n)>, every site's Gaussian pairing matrix Z_s(n) produced by a CNN from the configuration;
  psi(n) = 2^(-b/2) Pf[ n~ * (sum_s Z_s(n) + B) * n~ ] (Eq. 4), exact by nested-dissection Pfaffian elimination,
  O(N_v^3 N^(3/2)) (Eq. 5).
- Assumption: each configuration's network is Gaussian; exact cheap contraction exists ONLY because of that (App. A).
  Non-Gaussianity enters through the configuration dependence, trained by VMC (AdamSR).
- Our problem: storing a step into it is a fit, and S3 applies at a trained point: no truncation rule [inf]. It is a backflow
  with area-law (local) Gaussian structure, i.e. class A of item 92b with a deep feature map.
- Numbers: 8x8, N_v = 3: 11.99 us per amplitude on an A100 (CNN 8.42, contraction 3.60; Table C1), 1.04 MFLOP per contraction
  (Table C2). [inf] 130 exchanged neighbours need 130 new CNN passes and contractions (no low-rank update is given): ~1.6 ms per
  configuration. Hubbard U/t = 8, 1/8 doping, 16x16: -0.760115(11) per site at N_v = 4 (Table 1), below VAFQMC -0.75865(3).

**arXiv:2308.11823** Zhou, Zhou, Liang, PRB 109, 245107 (2024) [full]. "Tensor backflow" = an unconstrained parameter TABLE,
not a tensor network (no virtual index, no contraction):
- Form: M_ik(S) = g[i, k, s(r_i), i, s(r_k)] + sum_{<q,i>} g[i, k, s(r_i), q, s(r_q)] (Eq. 9), psi = det M (N x N, Eq. 7 for the
  spin-mixing BW2), q over i and its 4 nearest neighbours; plus one Lanczos step used ONLY to evaluate the final energy (Eq. 11).
- Assumption: the orbital entries depend on the configuration only through the local state at the row site and ONE neighbour at
  a time, additively (no products of neighbour states); first-quantised Slater determinant, not a singlet pair product.
- Our problem: in pairing language F_ij(x) = f_ij + sum_{q in nn(i)} h_ij(q, s_q): class A of item 92b with single-spin features
  at distance <= 1 of the row site, a SUBSET of the 92d dictionary [inf]. The FN-lead's reading (addendum to 103) is right: storing
  is a fit and the controlled truncation is lost. The running exact 6x6 class-A score, restricted to distance-1 single-spin
  features, already measures this form's first-order reach; nothing new to test.
- Numbers: half-filled Hubbard U=8 PBC, BW2 after one Lanczos step: relative error 4.0e-3 (6x6), 4.2e-3 (8x8), 4.5e-3 (10x10) vs
  AFQMC (Table 3 text); 1e-4 relative on spinless t-V 10x10 OBC, equal to fPEPS D=8 (Table 1). Cost O(N^3) per amplitude.

## Followed from the references (not read in full)
- Lin et al. PRB 109, 235133 (2024), arXiv:2406.12207 [read via the wiki page lin2024greens, not the paper]: PEPS guide for
  fixed-node GFMC on periodic 6x6/10x10 J1-J2; cost per configuration ~ D^6, D <= 7; at J2 = 0.5, 6x6: variational -0.4947(4)
  (1.8% above ED) and fixed-node -0.5033(4) (0.10%) at D = 6. The only tensor-network number for THIS model and use.
- Kraus, Schuch, Verstraete, Cirac PRA 81, 052338 (2010) (fermionic PEPS, GfPEPS) [abs]; Mortier et al. PRL 129, 206401 (2022)
  "Tensor networks can resolve Fermi surfaces" [abs]; Dubail-Read PRB 92, 205307 (2015) [abs]; Corboz et al. PRB 81, 165104 (2010)
  fPEPS imaginary-time evolution [abs].
- Not found in any of the five or their reference lists: apply-a-step / truncate / repeat used as a guide for fixed node, or any
  fermionic-TN energy for J1-J2 at J2 = 0.5 on a periodic lattice.

## What the literature settles for us
1. A projected pair state IS a fermionic TN of bond 2^Lambda [full]; at amplitudes it is our determinant [inf, exact].
2. Cheap exact contraction is a property of Gaussian tensors only [full, 2611.26604 App. A]. A spin-exchange step is quartic in
   fermions, so the stepped state is not Gaussian; from there on, contraction on a torus is approximate and costs ~D^6.
3. Every published use either fits (VMC) or evaluates expectation values; none truncates a step at the 1e-5 scale.
4. The only periodic J1-J2 tensor-network guide (Lin 2024) stops at 1e-3 relative after fixed node (6x6, D=6); our loop sits 0.67e-4 above the best network's reference at 8x8.
