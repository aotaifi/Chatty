# Notebook: can a fermionic tensor network store a Lanczos step? (tensor angle, 2026-12-20)

Organising question (PLAN_tensor.md): can our Gutzwiller-projected singlet pair product, written as a fermionic tensor network whose
free limit is the pair product, take one step (1 + beta (H - E)) and be cut back with a known error; at what cost per amplitude?
Tags: [exact] derived here or standard with reference; [cond: ...]; [conj, p]; [lit: id, place, how read]; C# = numeric cross-check.

Notation. psi(x) = det f[Up(x), Dn(x)] (half filling, one fermion per site). |G_f> = exp(sum_ij f_ij c+_{i up} c+_{j dn})|0>
(unprojected, grand-canonical BCS). P_G = Gutzwiller projector. Lambda = complex virtual fermion modes per lattice link;
fermionic bond dimension D = 2^Lambda. n_cross = links cut by a bipartition (half torus L x L: n_cross = 2L).

S1 [exact; lit 2611.26604 Eq. 13 and 2208.04566 Sec. II.4, read in full]. P_G is diagonal and equals 1 on a singly occupied x, so
    <x| P_G |G_f> = <x|G_f> = +- det f[Up(x), Dn(x)].
  A projected Gaussian fPEPS evaluates the SAME number as our determinant; its contraction is a Pfaffian of a sparse matrix,
  cost O(Lambda^3 N^{3/2}) by nested dissection (2611.26604 Eq. 5) against O(N^3) dense. At 8x8 there is no gain: the crossover is
  near 32x32 (2611.26604 Fig. 2 text). Before any step, the tensor form changes nothing about amplitudes.

S2 [exact; Gaussian Schmidt form, std]. Across a cut the Schmidt rank of a Gaussian state is 2^m, m = number of single-particle
  (Nambu) Schmidt modes with occupation strictly in (0,1). A tensor network with Lambda_b modes on the cut links has Schmidt rank
  <= 2^{sum_b Lambda_b}. Hence
      m <= sum_{b in cut} Lambda_b   ->   Lambda_min >= m / n_cross.
  Max m = 2|A| (both spins): 64 for the 8x8 half torus (n_cross 16), 36 at 6x6 (n_cross 12). So a GENERIC pair state needs
  Lambda = 4 (D = 16) at 8x8 to be exact; ours needs what its entanglement spectrum says (the test, PLAN_AND_TEST.md).
  Gauge [exact]: det((A f A)[U,D]) = prod_i a_i det f[U,D] for diagonal A (U and D cover all sites at half filling), and f_ii never
  enters. So the projected state fixes f only up to (A, diag f); m must be minimised over them. The overall scale c (A = c 1) already
  changes the unprojected occupations n_k = c^2 s_k^2 / (1 + c^2 s_k^2) (s_k singular values of f).

S3 [exact; generalises ROADMAP 5c to every family; C# below]. Storing psi1 = psi + beta (H - E) psi in a family psi_theta by maximum
  fidelity F(theta) = |<psi_theta|psi1>|^2 / (<psi_theta|psi_theta><psi1|psi1>). With <psi|psi1> = <psi|psi> (E is psi's energy):
      d_k log F |_{theta0} = 2 beta Re <d_k psi|(H - E) psi> / <psi|psi> = beta d_k E(theta0).
  At a stationary point of the energy the stored state does not move at first order in beta. Nothing in this uses the form of the
  family: an MPS or PEPS at FIXED bond, truncated variationally (full update / fidelity fit), stalls exactly as the pair product does.
  An SVD-type truncation (simple update / TEBD) moves at first order, but the result lies in the same family, so at the family's
  optimum it cannot lower the energy.
  What a tensor network adds: the step itself raises the bond (S4), so storing at a LARGER bond is natural. That is growth, the same
  route as our appended pieces, in another coordinate.
  Caveat found by the toy: growing by zero-padding and then fitting does NOT capture the step at first order (zero padding is a
  saddle: new bond directions enter quadratically). Growth must be exact application followed by SVD truncation.
  C# toy_fixed_bond_storing.py (.out): J1-J2 open chain N=8, J2=0.2, open MPS. chi=2 optimum (|grad| 2e-7): fidelity fit moves 0
  (to 1e-8) for |beta| 1e-3..3e-2; SVD truncation to chi=2 changes E by +0 to +8e-12 (never down); control at a random chi=2 point
  moves 0.91 beta (slope 1.00); exact step then SVD to chi=4 keeps 0.9997 of the step's energy gain (slope 0.99). First run at
  J2 = 0.5 was void (Majumdar-Ghosh point: the chi=2 optimum is exact, the step is zero); recorded in the script.

S4 [exact; standard gate application]. A product of bond gates prod_b (1 + t X_b) applied to a PEPS of bond D gives a PEPS of bond
  D r^{k}, r = operator Schmidt rank of a gate (2 for the directed exchange X_b = A_b B_b of theory item 101b, 4 for S_i.S_j),
  k = gates whose support crosses the link. So the size-consistent object of item 101a, which in determinant language is an average
  over 2^M pair products (101b), is ONE tensor network: bond x4 per layer of J1 gates. This is the real structural gain over any
  determinant form. [my inference] J2 gates on diagonals, routed through a corner site, cross two links each: about two per link,
  bond x16 more per layer; the Lanczos sum (1 + beta(H - E)) as a PEPO needs a routed 'term placed' flag: bond ~10.

S5 [lit 2406.12207 via wiki page lin2024greens (not read by me); my inference]. After S4 the tensors are not Gaussian: S1's
  Pfaffian shortcut is gone. The amplitude of a generic fPEPS on a periodic L x L lattice needs approximate single-layer contraction
  (boundary MPS of bond chi); exact contraction is exponential in L. Published fixed-node GFMC with a PEPS guide on 6x6 and 10x10
  periodic J1-J2: cost per configuration ~ D^6, D <= 7, variational 1.8% (D=6, 6x6, tiled iPEPS), fixed-node 0.10% (D=6) above ED.
  Rough count [inference]: per site (chi D)^3. With chi ~ D (consistent with the D^6 law): 64 D^6, D=4 ~ 3e5, D=16 ~ 1e9 flop per
  amplitude; with chi ~ D^2 (often needed for frustrated states): 64 D^9, D=16 ~ 4e12. Our determinant: ~3e4 flop (32x32) plus O(N)
  per exchange ratio. And the contraction error at chi must stay below the 1e-5 scale in every ratio, which nobody has shown.

S6 THE FORK [exact given S1-S5].
  (a) Keep the tensors Gaussian: exact cheap amplitudes (S1), but the family is a subset of projected pair products, and S3 at our
      trained pair product gives no first-order storage. This is ROADMAP 5c again.
  (b) Keep the step's non-Gaussian bond: the step is held exactly, even in product form (S4), and truncation is local; but amplitudes
      need approximate 2D contraction at bond >= r D_G, D_G = 2^{Lambda_min} the bond that holds our pair product (S2), and fixed bond
      stalls again at its own optimum (S3), so each round must grow D.
  (c) Configuration-dependent Gaussian tensors (2611.26604) or configuration-dependent entries (2308.11823): cheap exact amplitudes,
      storing is a fit, S3 applies at the trained point. Class A of item 92b with more features.
  The idea "storing is a truncation with a known error" survives only in (b), and there it is growth, not storage.
  Branch (b) lives or dies on D_G: at D_G = 4 a step-carrying network of D 8-16 is within reach of published codes; at D_G >= 16
  it is not (S5: 1e9-4e12 flop per amplitude after one step, x r in bond before truncation). [conj, 65%] D_G >= 16 at 8x8 for our trained pair product (nodal pairing, long-range f).
  The decisive number is computable exactly from the stored f in seconds: PLAN_AND_TEST.md.

PAUSE (2026-12-20). Established: S1, S2, S3 (with toy), S4 for J1 gates. Assumed: S5's cost law (wiki, Lin 2024 not read by me) and
  the J2 routing factor. Next equation: the Nambu Schmidt spectrum of the stored f minimised over the gauge (A, diag f), i.e. the test;
  it pauses because it needs the stored pairing files (FN-lead) and the PI's "now test it".
