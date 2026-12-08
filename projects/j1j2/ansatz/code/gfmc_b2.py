"""gfmc_b2.py: branch-2 grading providers for the launched M1 walker code (m1_code/gfmc_fn_lib.GFMC; rows(X) -> rate (B, NB), d_FN (B,)), for any pp2_lemma.PP2 amplitude B
(B_k of the amplitude rounds: two-PP + complex RBM 'inner', or rb8_prod itself).  New file; gfmc_aug8.py, pp2_lemma.py and the M1 code are only imported.
(PLAN_pfaffian.md "BRANCH 2 = OPTION (ii)", "BRANCH 2 GRADING PLAN".)

BareM1Sign (mechanism test, c = 0): guide G = sgn(M1) |B|,  sgn(M1) = sgn Re[w B_s] (B_s = rb8_prod, frozen; w from M1's consts.json), from the lemma ratios:
    s(x) = sgn Re[w e^{i Im ln B_s(x)}],  s(y_b) = sgn Re[w e^{i Im ln B_s(x)} r^s_b],  r^s_b = B_s(y_b)/B_s(x)   (v >= 0 -> +1)
    ratio G(y_b)/G(x) = s(x) s(y_b) |r_b|,  r_b = B(y_b)/B(x) from ONE one_swap_ratios call of B (and one of B_s when B is not B_s).  No f_J, no two-swap lemma.
  convention 'abs' (default, the branch-2 guide sgn(M1)|B|) or 're' (M1's p = 0 guide Re[w B]: ratio Re[w e^{i Im ln B(x)} r_b] / Re[w e^{i Im ln B(x)}]; only for B = B_s).
  The two differ by |cos phi(y)| / |cos phi(x)|, phi = arg(w B): |Re[w B]| = |B| |cos phi|.  Same signs by construction.
P1Guide (the final guide, M1's p = 1 pipeline with only the network swapped): psi_1 = (1 + alpha (E_L - E)) B with its OWN sign,
    c(z) = Re[w B(z) (1 + alpha (E_L(z) - E))],   E_L(z) = diag(z) + sum_b (J_b / 2) B(z_b)/B(z)   (complex local energy of B; = m1_code RBMPPGuideG at alpha != 0)
    ratio c(y_b)/c(x) = Re[w e^{ln B(y_b) - Re ln B(x)} f(y_b)] / Re[w e^{i Im ln B(x)} f(x)],  f = 1 + alpha (E_L - E).
  E_L at x and at every anti-aligned one-swap endpoint from pp2_lemma._one_j (one fast evaluation per configuration, 1 + n_anti(x) per row).  alpha, E, w: M1's VMC rule
  (consts.json for rb8_prod; for B_k they come from B_k's own VMC moments).  broken (TEST ONLY): alpha_zero.
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_aug as GA                                  # puts the M1 walker code on sys.path (GFMC_M1_CODE)
from gfmc_fn_lib import GuideBase
import jax, jax.numpy as jnp
import pp2_lemma as PL


def _sgn(v): return np.where(v >= 0, 1.0, -1.0)


def marshall_sublattice(lat, wrong=False):
    """Marshall sublattice A = {(x + y) even} from the coordinates of pp2_lemma.Lat's site map (site(x, y) = x % L + L (y % L)), and sigma_b = m(z_b)/m(z) = -1 if bond b joins A and B else +1.
    wrong=True (BROKEN, TEST ONLY): A = {x even} (column stripes).  The correct A is checked: every J1 bond (JB == 1) joins A and B, every J2 bond stays inside one sublattice."""
    L = int(lat.L); N = L * L; xs = np.arange(N) % L; ys = np.arange(N) // L
    assert np.array_equal(xs + L * ys, np.arange(N))
    A = ((xs % 2) == 0) if wrong else (((xs + ys) % 2) == 0)
    sig = np.where(A[np.asarray(lat.BI)] != A[np.asarray(lat.BJ)], -1.0, 1.0)
    if not wrong:
        isJ1 = np.asarray(lat.JB) == 1.0
        assert np.all(sig[isJ1] == -1.0) and np.all(sig[~isJ1] == 1.0), 'Marshall sublattice: J1 bonds must join A and B, J2 bonds must not'
    return A, sig


def marshall_sign(X, A):
    """m(z) = (-1)^{N_up on A}, X (K, N) with up > 0 (numpy)."""
    return np.where((np.sum((np.asarray(X) > 0) & A[None, :], 1) % 2) == 0, 1.0, -1.0)


class BareM1Sign(GuideBase):
    def __init__(self, params, w, sign_params=None, convention='abs', walker_chunk=256, dtype='f64', broken=None):
        self.p = params; self.sp = params if sign_params is None else sign_params; self.same = self.sp is self.p
        assert convention in ('abs', 're') and (convention == 'abs' or self.same), "'re' is M1's Re[w B] guide: only for B = the sign network"
        lat = params.lat; self.lat = lat; self.N = lat.N; self.NB = lat.NB; self.BI = np.asarray(lat.BI); self.BJ = np.asarray(lat.BJ); self.JB = np.asarray(lat.JB, float)
        self.w = complex(w); self.conv = convention; self.wc = int(walker_chunk); self.dtype = dtype; self.broken = broken
        self.n_rows = 0; self.n_calls = 0; self.min_margin = np.inf; self.max_abs_cos_dev = 0.0

    def ratios(self, X):
        Xf = np.asarray(X, np.float64)
        lB, r = PL.one_swap_ratios(self.p, Xf, self.dtype, walker_chunk=self.wc, return_logB=True); lB = np.asarray(lB); r = np.asarray(r)
        if self.same: return lB, r, lB, r
        lBs, rs = PL.one_swap_ratios(self.sp, Xf, self.dtype, walker_chunk=self.wc, return_logB=True); return lB, r, np.asarray(lBs), np.asarray(rs)

    def rows(self, X):
        self.n_calls += 1; self.n_rows += X.shape[0]
        anti = X[:, self.BI] != X[:, self.BJ]; wi, bi = np.nonzero(anti)
        lB, r, lBs, rs = self.ratios(X)
        ph = self.w * np.exp(1j * np.imag(lBs)); vx = np.real(ph); vy = np.real(ph[wi] * rs[wi, bi])
        self.min_margin = min(self.min_margin, float(np.min(np.abs(vx) / np.abs(ph))), float(np.min(np.abs(vy) / np.maximum(np.abs(ph[wi] * rs[wi, bi]), 1e-300))) if len(wi) else np.inf)
        if self.conv == 're':
            rr = vy / vx[wi]
        else:
            sx = _sgn(vx); sy = _sgn(vy)
            if self.broken == 'nosign': sy = sx[wi]
            rr = sx[wi] * sy * np.abs(r[wi, bi])
        if not (np.all(np.isfinite(rr)) and np.all(rr != 0)): raise FloatingPointError('BareM1Sign: non-finite or zero ratio')
        return self.finish(X, anti, wi, bi, rr)

    def stats(self):
        return dict(n_rows=self.n_rows, n_calls=self.n_calls, min_rel_margin=self.min_margin)


_M64 = 0xFFFFFFFFFFFFFFFF
ETA_SEED = 0xD1B54A32D192ED03


def _splitmix64(x, xp):
    """splitmix64 finaliser on uint64 arrays (xp = numpy or jax.numpy; wraparound arithmetic)."""
    x = x + xp.uint64(0x9E3779B97F4A7C15)
    z = (x ^ (x >> xp.uint64(30))) * xp.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> xp.uint64(27))) * xp.uint64(0x94D049BB133111EB)
    return z ^ (z >> xp.uint64(31))


def eta_of_word(word, xp=np):
    """Deterministic N(0,1) per configuration (E1n): word = sum_i [z_i = +1] 2^i (uint64); h1 = splitmix64(word ^ ETA_SEED), h2 = splitmix64(h1);
    u1 = ((h1 >> 11) + 1) 2^-53 (in (0,1]), u2 = (h2 >> 11) 2^-53; eta = sqrt(-2 ln u1) cos(2 pi u2)  (Box-Muller)."""
    h1 = _splitmix64(word ^ xp.uint64(ETA_SEED), xp); h2 = _splitmix64(h1, xp)
    u1 = ((h1 >> xp.uint64(11)) + xp.uint64(1)).astype(xp.float64) * (2.0 ** -53)
    u2 = (h2 >> xp.uint64(11)).astype(xp.float64) * (2.0 ** -53)
    return xp.sqrt(-2.0 * xp.log(u1)) * xp.cos(2.0 * np.pi * u2)


def words_of(Z, xp=np):
    """(K, N) spins +-1 -> (K,) uint64 words (bit i = [z_i > 0])."""
    n = Z.shape[1]
    return ((Z > 0).astype(xp.uint64) << xp.arange(n, dtype=xp.uint64)[None, :]).sum(1, dtype=xp.uint64)


EJ_MODES = {'EJ0': 0.0, 'EJ4': 4.0, 'EJ13': 1.3}
EB_MODES = {'EB0': 0.0, 'EB4': 4.0, 'EB13': 1.3}         # mode name -> c of the f_J-only round
EJ_F0 = 1.22; EJ_EP = -31.920416                         # pool_x2/comb/spec.json


class P1Guide(GuideBase):
    """mode 'K' (default, the arm-B guide of grade_hl.py, code path unchanged):  psi = Re[w B (1 + alpha (E_L - E))], complex E_L of B, own sign.
    Round-1 modes (stage 1 of the 8x8 round; sign FROZEN to sgn(M1) = sgn Re[w B] = the sign of g = sgn(M1)|B|, B = rb8_prod = M1's network):
      'P0' : psi = g = sgn(M1)|B|                                  (ratio g(y)/g(x) = s(x) s(y) |r_b|, one lemma call per row, as BareM1Sign 'abs')
      'C0' : (experiment 1, 12-03) REACH-0 COPY: psi(z) = s(z) |B(z)| exp(net(spins z)), s = sgn(M1)-type sign of B (frozen), net = c0 (object with .net(X (n, N) +-1 float64) -> (n,) float64, exp1_c0_net.C0Net) of the spins ALONE: ratio psi(y)/psi(x) = s(x) s(y) |r_b| exp(net(y) - net(x)).  net == 0 is P0 EXACTLY (same jitted _sgr, ratio times exp(0)).  One lemma call per row at x (as P0), no endpoint lemma.
      'E1' : psi(z) = s(z) |B(z)| |1 + alpha (E_L[g](z) - E)|,  E_L[g](z) = diag(z) + sum_b (J_b/2) g(z_b)/g(z) = diag + sum_b HW_b s(z) s(z_b) |r_b(z)|,
             r_b(z) = B(z_b)/B(z) the one-swap lemma ratio at z, s(z_b) = sgn Re[w e^{i Im ln B(z)} r_b(z)] (the sign of each neighbour, from the same ratio).
             ratio psi(y)/psi(x) = s(x) s(y) exp(Re lnB(y) - Re lnB(x)) |f(y)|/|f(x)|, s(y) from y's own lnB.  No c2 term.
      'F'  : (2026-12-02, 8x8 K-vs-F pair) E1 with the amplitude kink removed: psi(z) = s(z) |B(z)| max(|u(z)|, delta),  u = 1 + alpha (E_L[g](z) - E),  s = sgn(M1), delta = ctor arg `delta` (default 0.1, CLI --delta).
             delta = 0 is E1 exactly; delta -> inf is P0 (the factor max(|u|, delta) is then the constant delta, which cancels in every ratio).  broken (TEST ONLY) 'sgn_u': psi -> sgn(u) psi (sgn(0) = +1), i.e. sgn(M1) sgn(u) |B| max(|u|, delta):
             at delta = 0 this is mode K when B_0 is real up to the M1 phase (K = Re[w B u] with complex E_L[B_0]).  stats(): n_x_rows, n_x_u_lt_delta = rows x with |u(x)| < delta.
      'SN' : (2026-12-02, 8x8 sign test) the pure flip: psi(z) = s(z) sgn(u(z)) |B(z)|,  u = 1 + alpha (E_L[g](z) - E) (same u, alpha, E as K/E1/F), s = sgn(M1), sgn(0) = +1.  No |u| in the magnitude: the ratio is P0's |B(y)/B(x)| times s(x) s(y) sgn(u_y) sgn(u_x), so no 1/|u| tail.
             Needs E_L[g] at x and at every one-swap endpoint (as E1/F; use ratios='twoswap').  u > 0 everywhere along a move => SN == P0.  broken (TEST ONLY) 'no_sgn_u': the sgn(u) factor dropped (== P0 exactly).  stats(): n_x_rows, n_x_u_neg = rows x with u(x) < 0.
      'M0' : (2026-12-08, bad-sign start, docs/designs/2026-12-08_bad_sign_start_8x8.md) psi(z) = m(z) |B(z)|,  m = Marshall sign (-1)^{N_up on sublattice A}, A = {(x + y) even} with (x, y) = (i % L, i // L)
             the coordinates of pp2_lemma.Lat's site map (checked at construction: every J1 bond joins A and B, every J2 bond stays inside one sublattice).
             ratio psi(y)/psi(x) = m(x) m(y) |r_b| = sigma_b |r_b|, sigma_b = m(y_b)/m(x) = -1 on J1, +1 on J2 bonds.  One lemma call per row at x, as P0.
             msign (ctor arg): 'marshall' (default) | 'B' (KNOWN CASE: m -> s = sgn Re[w e^{i Im ln B}], the sign of P0, through the same M0 code path: must reproduce P0 exactly)
             | 'wrong' (BROKEN, TEST ONLY: sublattice A = {x even}, column stripes: sigma_b = -1 only on the x-direction J1 bonds and the J2 bonds).
             (The complementary checkerboard is NOT a broken version: it multiplies m by (-1)^{N_up} = +1 at S^z = 0 on 8x8.)
      'MK' : (2026-12-08) mode K's analogue for the real state M0:  psi(z) = M0(z) u(z),  u = 1 + alpha (E_L[M0](z) - E) SIGNED (no |.|, no floor),
             E_L[M0](z) = diag(z) + sum_b HW_b sigma_b |r_b(z)|  (real; sigma_b as M0, sign of the neighbour m(z_b) = m(z) sigma_b).
             ratio psi(y)/psi(x) = m(x) m(y) exp(Re lnB(y) - Re lnB(x)) u(y)/u(x), m(y) from y's own spins (rows path), E_L[M0] at x and at every endpoint (use ratios='twoswap').
             alpha = 0 is M0 exactly (the E_L pass of M0 runs MK at alpha = 0 to get E_L[M0] at every endpoint: rows() stashes self._mk = (Ex, Ey, wi, bi, q),
             q = m(x) m(y) |B(y)/B(x)| per endpoint, so sum_b HW_b q_b E_L[M0](y_b) is available to the caller).  msign as M0.
      'E1n': E1 with the step input noisy: inside E_L only, |g(z_b)/g(z)| -> |r_b| exp(noise (eta(z_b) - eta(z))), i.e. sigma(z) = ln|B(z)| + noise eta(z); outer |B(x)| unchanged.
             eta(z) = eta_of_word(word(z)) deterministic N(0,1) (splitmix64 + Box-Muller, see eta_of_word), z_b = z with bond b swapped (word ^ (2^i + 2^j)).
      'S1' : the stored copy of E1 (s1_8x8_lib.S1Copy, ratnet class 'lse_lin'):  psi(z) = s(z) |B(z)| exp(r(z)),  s = sgn(M1) as P0/E1 (the same jitted parts(), sx),
             r(z) = S1Copy.r_from_lemma(z, lnB(z), r_b(z)) from the SAME one-swap lemma call that E1 makes at z (x and every one-swap endpoint y_b; no extra lemma call).
             ratio psi(y)/psi(x) = s(x) s(y) exp(Re lnB(y) - Re lnB(x) + r(y) - r(x)).  r == 0 is P0; r = ln|u| (the class's hand-set exact weights) is E1.  Needs s1_theta (path) or s1 (an S1Copy-like object).
      'EJ0','EJ4','EJ13' (EJ round, 2026-11-30; STORAGE_PROBLEM.md 'EXACT f_J-ONLY ROUND (EJ)'): psi(z) = s(z) |B(z)| exp(add(z)),  add = pp2_lemma._apply_mode(f_J[B; sgn(M1)](z), 'fix', c, f0, node) = c sign(f_J) min(|f_J|, f0),
             f_J = log SK - log(H_xx + VA - EP) from B_0's one-swap lemma ratios at z and the signs sgn(M1) of z and of each neighbour (pp2_lemma._fj_parts, the arithmetic of the pool labeller
             pool_x2_label.FastNeighbours -> PL.fJ_fixed(..., at_y=False)); c = 4, 1.3, 0 (EJ_MODES), f0 = 1.22, EP = -31.920416 (pool_x2/comb/spec.json).  node = -69 where z has no kept bond (as the labels);
             for c = 0 (known case = P0) the node is 0 so that EJ0 == P0.  One lemma call per row at x and at every endpoint, as E1.  ratio psi(y)/psi(x) = s(x) s(y) exp(Re lnB(y) - Re lnB(x) + add(y) - add(x)).
      'EB0','EB4','EB13' (Eb arms, STORAGE_PROBLEM.md 'BOTH FACTORS ON THE BASE AS THE GUIDE (Eb)'): psi(z) = s(z) |B(z)| |1 + alpha (E_L[g](z) - E)| exp(add(z)): E1's factor (E_L[g] of g = sgn(M1)|B_0|) times EJ's f_J factor
             (same c, f0, EP, node rule as EJ).  c = 0 == E1 (node 0), alpha = 0 (broken 'alpha_zero') == EJ.  One lemma call per row at x and every endpoint, as E1.
    alpha, E, w as for K.  broken (TEST ONLY): 'alpha_zero' (alpha -> 0), 'alpha_flip' (alpha -> -alpha), 'c_flip' (EJ/EB: c -> -c), 'bc_swap' (ratios='twoswap': B(y_b^c)/B(y_b) divided by r1_c instead of r1_b).
    ratios='oneswap' (default, unchanged): K/E1/E1n/S1 evaluate the one-swap lemma at x and at every endpoint y_b (1 + n_anti(x) evaluations per walker).
    ratios='twoswap' (--ratios twoswap): ONE two-swap lemma pass at x (pp2_lemma.two_swap_ratios, r1_b = B(x^b)/B(x), r2_bc = B(x^{bc})/B(x), x^{bc} = swap b then swap c on x^b) gives everything the endpoints need:
      ln B(y_b) = ln B(x) + ln r1_b;   B(y_b^c)/B(y_b) = r2_bc / r1_b  (c = b: 1/r1_b since r2_bb = 1; pairs sharing a site: the lemma's r2 is the exact amplitude ratio of that configuration, no product of independent swaps);
      c over the bonds anti-aligned in y_b (the lemma's second-swap list).  The dense (n, NB) one-swap-ratio rows of every y_b are rebuilt from r2/r1 and fed to the SAME jitted tails (E_L, signs, S1 input) as the one-swap path.
      P0 needs no endpoint lemma call (1 evaluation per row already): ratios is accepted and ignored there.  two-swap evaluation path: eval_path 'old' | 'pack' | 'dedup' (pp2_lemma), walker chunk tswc.
    precision='f64' (default, everything above unchanged) | 'f32' (2026-12-01; needs ratios='twoswap', eval_path 'pack' | 'dedup', dtype='f64'): the two-swap lemma pass runs in float32 (PP2.cast('f32'); the launcher must set
      JAX_DEFAULT_MATMUL_PRECISION=highest and NVIDIA_TF32_OVERRIDE=0: checked at construction), its outputs are upcast to complex128 and fed to the same f64 tails.  F64 GUARD (audit = k endpoints per walker, audit_tol default 1e-6 for f32):
      the k endpoints are chosen by guard_sel='target' (ceil(k/2) smallest |r1_b|, then floor(k/2) largest cancellation score of the lemma's image sums; 'maxr1' = the f64 guard's largest |r1|; 'random' = test only) and x itself is
      re-evaluated too (guard_x, default True); all are evaluated on the f64 one-swap lemma and compared: relative row error of R, relative error of r1_b, ln B (Re relative to max(|Re|, 1), Im absolute mod 2 pi).  A walker with any miss > audit_tol is redone
      entirely (x and every endpoint) on the f64 one-swap lemma.  audit = 0: no guard (test only).  stats(): n_fallback_walkers / n_guarded, n_fb_x / n_fb_end, ... """
    def __init__(self, params, alpha, E, w, chunk=256, dtype='f64', broken=None, mode='K', noise=0.0, s1_theta=None, s1=None, s1_consts=None, ej_c=None, ej_f0=EJ_F0, ej_EP=EJ_EP, ratios='oneswap', eval_path=None, tswc=32, audit=2, audit_tol=None, precision='f64', guard_sel='target', guard_x=True, guard_seed=0, delta=0.1, c0=None, msign='marshall'):
        if mode in EJ_MODES: ej_c = EJ_MODES[mode]; mode = 'EJ'
        if mode in EB_MODES: ej_c = EB_MODES[mode]; mode = 'EB'
        assert mode in ('K', 'P0', 'C0', 'E1', 'E1n', 'S1', 'EJ', 'EB', 'F', 'SN', 'M0', 'MK'), mode; assert msign in ('marshall', 'B', 'wrong'), msign; self.msign = msign; self._mk = None; assert delta >= 0, delta; assert (mode == 'C0') == (c0 is not None), "mode C0 needs c0 (object with .net(X)); no other mode takes it"; self.c0 = c0; self.c0_time = 0.0; self.max_abs_net = 0.0
        assert (mode in ('EJ', 'EB')) == (ej_c is not None), 'mode EJ/EB needs ej_c'
        assert ratios in ('oneswap', 'twoswap'), ratios
        assert precision in ('f64', 'f32'), precision; assert guard_sel in ('target', 'maxr1', 'random'), guard_sel
        self.precision = precision; self.params0 = params; self.guard_sel = guard_sel; self.guard_x = bool(guard_x); self._grng = np.random.default_rng(guard_seed)
        if audit_tol is None: audit_tol = 1e-6 if precision == 'f32' else 1e-11
        if precision == 'f32':
            assert ratios == 'twoswap' and dtype == 'f64' and (eval_path or PL.DEFAULT_PATH) in ('pack', 'dedup'), "precision f32: ratios twoswap, dtype f64 (tails + guard), eval_path pack|dedup"
            assert os.environ.get('NVIDIA_TF32_OVERRIDE') == '0' and str(jax.config.jax_default_matmul_precision).lower() == 'highest', 'precision f32 needs NVIDIA_TF32_OVERRIDE=0 and JAX_DEFAULT_MATMUL_PRECISION=highest (no TF32)'
        self.ratios = ratios; self.broken = broken; self.eval_path = eval_path; self.tswc = int(tswc); self.dtype = dtype; self._dmax = 0; self.sec_two = 0.0; self.sec_tail = 0.0; self.n_two_walkers = 0
        self.audit = int(audit); self.audit_tol = float(audit_tol); self.n_audit_evals = 0; self.n_fallback_walkers = 0; self.n_fallback_evals = 0; self.max_audit_err = 0.0
        self.n_guarded = 0; self.n_fb_x = 0; self.n_fb_end = 0; self.sec_guard = 0.0; self.sec_fallback = 0.0; self.sec_f32 = 0.0; self.guard_log = []; self.keep_guard_log = False
        self.mode = mode; self.delta = float(delta); self.n_x_rows = 0; self.n_x_u_lt_delta = 0; self.n_x_u_neg = 0; self.noise = float(noise); self.s1 = None; self.s1_time = 0.0; self.max_abs_r = 0.0
        if mode == 'S1':
            import s1_8x8_lib as S1L
            self.s1 = s1 if s1 is not None else S1L.S1Copy(s1_theta, params=params, **({} if s1_consts is None else dict(consts=s1_consts)))
            assert abs(self.s1.alpha - float(alpha)) == 0 and abs(self.s1.E - float(E)) == 0 and abs(self.s1.w - complex(w)) == 0, 'S1Copy consts differ from the guide consts'
        self.p = params.cast(dtype); lat = params.lat; self.lat = lat; self.N = lat.N; self.NB = lat.NB
        self.BI = np.asarray(lat.BI); self.BJ = np.asarray(lat.BJ); self.JB = np.asarray(lat.JB, float)
        self.alpha = 0.0 if broken == 'alpha_zero' else (-float(alpha) if broken == 'alpha_flip' else float(alpha))
        self.E = float(E); self.w = complex(w); self.chunk = int(chunk)
        self.rd = jnp.float64 if dtype == 'f64' else jnp.float32
        JBj = jnp.asarray(lat.JB); HWj = jnp.asarray(lat.HW); BI = lat.BI; BJ = lat.BJ
        wc = self.w; nz = self.noise; noisy = (mode == 'E1n')
        MASK = jnp.asarray((np.uint64(1) << np.asarray(BI, np.uint64)) | (np.uint64(1) << np.asarray(BJ, np.uint64)))
        # Marshall sublattice from the lattice coordinates of pp2_lemma.Lat (site(x, y) = x % L + L (y % L))
        self.subA, sig = marshall_sublattice(lat, wrong=(msign == 'wrong')); self.sigma = sig
        SIGj = jnp.asarray(sig); Aj = jnp.asarray(self.subA); msB = (msign == 'B')

        def mparts_t(z, lB, r):
            """(m(z) (K,), m(z_b)/m(z) (K, NB)) of the M0/MK sign: Marshall from the spins, or (msign 'B') s = sgn Re[w e^{i Im lnB}] and the neighbour signs from the ratios."""
            if msB:
                _, _, sx, sy = parts_t(lB, r); return sx, sx[:, None] * sy
            nA = jnp.sum(jnp.where(Aj[None, :], z > 0, False), 1)
            return jnp.where(nA % 2 == 0, 1.0, -1.0), jnp.broadcast_to(SIGj[None, :], r.shape)

        def el_c(z, lB, r):
            return lB, 0.25 * jnp.sum(JBj * z[:, BI] * z[:, BJ], 1) + jnp.sum(HWj * r, 1)

        @jax.jit
        def el(p, z):
            lB, r = PL._one_j(p, z)
            return el_c(z, lB, r)
        self._el = el; self._el_t = jax.jit(el_c)

        def parts_t(lB, r):
            ph = wc * jnp.exp(1j * jnp.imag(lB))
            sx = jnp.where(jnp.real(ph) >= 0, 1.0, -1.0)
            sy = jnp.where(jnp.real(ph[:, None] * r) >= 0, 1.0, -1.0)
            return lB, r, sx, sy

        def parts(p, z):
            lB, r = PL._one_j(p, z)
            return parts_t(lB, r)

        def elg_c(z, lB, r):
            lB, r, sx, sy = parts_t(lB, r)
            mag = jnp.abs(r)
            if noisy:
                wd = words_of(z, jnp); eta0 = eta_of_word(wd, jnp); eta1 = eta_of_word(wd[:, None] ^ MASK[None, :], jnp)
                mag = mag * jnp.exp(nz * (eta1 - eta0[:, None]))
            diag = 0.25 * jnp.sum(JBj * z[:, BI] * z[:, BJ], 1)
            return lB, diag + jnp.sum(HWj * sx[:, None] * sy * mag, 1), sx

        @jax.jit
        def elg(p, z):
            lB, r = PL._one_j(p, z)
            return elg_c(z, lB, r)
        self._elg = elg; self._elg_t = jax.jit(elg_c)

        @jax.jit
        def sgr(p, z):
            lB, r, sx, sy = parts(p, z)
            return lB, sx, sy * jnp.abs(r)
        self._sgr = sgr

        @jax.jit
        def mgr(p, z):                                                                      # M0: (lnB, m(x), m(y_b) |r_b|) as sgr
            lB, r = PL._one_j(p, z); mx, sig_ = mparts_t(z, lB, r)
            return lB, mx, mx[:, None] * sig_ * jnp.abs(r)
        self._mgr = mgr

        def elm_c(z, lB, r):                                                                # MK: real E_L[M0] = diag + sum_b HW_b sigma_b |r_b|, and m(z)
            mx, sig_ = mparts_t(z, lB, r)
            return lB, 0.25 * jnp.sum(JBj * z[:, BI] * z[:, BJ], 1) + jnp.sum(HWj * sig_ * jnp.abs(r), 1), mx

        @jax.jit
        def elm(p, z):
            lB, r = PL._one_j(p, z)
            return elm_c(z, lB, r)
        self._elm = elm; self._elm_t = jax.jit(elm_c)

        def lem_c(z, lB, r):
            lB, r, sx, sy = parts_t(lB, r)
            return lB, r, sx

        @jax.jit
        def lem(p, z):
            lB, r = PL._one_j(p, z)
            return lem_c(z, lB, r)
        self._lem = lem; self._lem_t = jax.jit(lem_c)
        if mode in ('EJ', 'EB'):
            cEJ = float(ej_c) * (-1.0 if broken == 'c_flip' else 1.0); f0j = float(ej_f0); EPj = float(ej_EP); nodeEJ = PL.NODE_ADD if float(ej_c) != 0.0 else 0.0
            self.ej_c = float(ej_c); self.ej_f0 = f0j; self.ej_EP = EPj; self.n_nokept = 0
            NBn = lat.NB; BIj = jnp.asarray(BI); BJj = jnp.asarray(BJ)

            def ejf_c(z, lB, r):
                lB, r, sx, sy = parts_t(lB, r)
                am = z[:, BIj] != z[:, BJj]; d = dict(a=jnp.where(am, jnp.arange(NBn)[None, :], -1), am=am, r1=r)
                fx, _ = PL._fj_parts(lat, z, d, sx, sy, None, EPj, False)
                return lB, PL._apply_mode(fx, 'fix', cEJ, f0j, nodeEJ), sx

            @jax.jit
            def ejf(p, z):
                lB, r = PL._one_j(p, z)
                return ejf_c(z, lB, r)
            self._ejf = ejf; self._ejf_t = jax.jit(ejf_c)

            def ebf_c(z, lB, r):
                lB, r, sx, sy = parts_t(lB, r)
                am = z[:, BIj] != z[:, BJj]; d = dict(a=jnp.where(am, jnp.arange(NBn)[None, :], -1), am=am, r1=r)
                fx, _ = PL._fj_parts(lat, z, d, sx, sy, None, EPj, False)
                diag = 0.25 * jnp.sum(JBj * z[:, BIj] * z[:, BJj], 1)
                return lB, diag + jnp.sum(HWj * sx[:, None] * sy * jnp.abs(r), 1), PL._apply_mode(fx, 'fix', cEJ, f0j, nodeEJ), sx

            @jax.jit
            def ebf(p, z):
                lB, r = PL._one_j(p, z)
                return ebf_c(z, lB, r)
            self._ebf = ebf; self._ebf_t = jax.jit(ebf_c)
        self.n_rows = 0; self.n_eval = 0; self.n_calls = 0; self.max_im = 0.0; self._s = None; self.min_abs_u = np.inf

    def _chunks(self, Z, fn, nout):
        K = len(Z); outs = [[] for _ in range(nout)]
        for i in range(0, K, self.chunk):
            blk = Z[i:i + self.chunk]; m = len(blk)
            if m < self.chunk and (K > self.chunk or self.mode != 'K'): blk = np.concatenate([blk, np.repeat(blk[:1], self.chunk - m, 0)])
            res = fn(self.p, jnp.asarray(blk, self.rd))
            for o, q in zip(outs, res): o.append(np.asarray(q)[:m])
        self.n_eval += K; return [np.concatenate(o) for o in outs]

    def _chunks_t(self, Z, L, R, fn, nout):
        """as _chunks, but the lemma output (ln B (K,), one-swap ratios (K, NB)) is GIVEN (two-swap path): the jitted tail only, padded chunks of self.chunk."""
        K = len(Z); outs = [[] for _ in range(nout)]; cd = jnp.complex128 if self.dtype == 'f64' else jnp.complex64
        for i in range(0, K, self.chunk):
            blk = Z[i:i + self.chunk]; lb = L[i:i + self.chunk]; rb = R[i:i + self.chunk]; m = len(blk)
            if m < self.chunk:
                pad = self.chunk - m; blk = np.concatenate([blk, np.repeat(blk[:1], pad, 0)]); lb = np.concatenate([lb, np.repeat(lb[:1], pad, 0)]); rb = np.concatenate([rb, np.repeat(rb[:1], pad, 0)])
            res = fn(jnp.asarray(blk, self.rd), jnp.asarray(lb, cd), jnp.asarray(rb, cd))
            for o, q in zip(outs, res): o.append(np.asarray(q)[:m])
        self.n_eval += K; return [np.concatenate(o) for o in outs]

    def _run(self, Z, name, nout, pre):
        return self._chunks(Z, getattr(self, '_' + name), nout) if pre is None else self._chunks_t(Z, pre[0], pre[1], getattr(self, '_' + name + '_t'), nout)

    def _net(self, Z):
        """c0 net on the spin rows Z (n, N) +-1 float64 -> (n,) float64 (timed, max |net| tracked)."""
        t0 = time.time(); v = np.asarray(self.c0.net(np.asarray(Z, np.float64)), np.float64); self.c0_time += time.time() - t0
        if len(v): self.max_abs_net = max(self.max_abs_net, float(np.max(np.abs(v))))
        return v

    def amp(self, Z, pre=None):
        """Z (K, N) -> (ln B complex (K,), E_L (K,)), padded chunks of self.chunk (one compile).  K: complex E_L of B.  E1/E1n: real E_L[g] (sign of z in self._s).  P0: E_L[g] not formed (zeros)."""
        if self.mode == 'K':
            L, E = self._run(Z, 'el', 2, pre); return L, E
        if self.mode in ('P0', 'C0', 'M0'):
            L, sx, sr = self._chunks(Z, self._mgr if self.mode == 'M0' else self._sgr, 3); self._s = sx; self._sr = sr; return L, np.zeros(len(Z))
        if self.mode == 'MK':
            L, E, mx = self._run(Z, 'elm', 3, pre); self._s = mx; return L, E
        if self.mode == 'S1':
            L, R, sx = self._run(Z, 'lem', 3, pre); self._s = sx; t0 = time.time()
            self._r = self.s1.r_from_lemma(np.asarray(Z, np.float64), L, R); self.s1_time += time.time() - t0; self.max_abs_r = max(self.max_abs_r, float(np.max(np.abs(self._r))))
            return L, np.zeros(len(Z))
        if self.mode == 'EB':
            L, E, A, sx = self._run(Z, 'ebf', 4, pre); self._s = sx; self._add = A; return L, E
        if self.mode == 'EJ':
            L, A, sx = self._run(Z, 'ejf', 3, pre); self._s = sx; return L, A                    # the 'E_L' slot carries add = c sign(f_J) min(|f_J|, f0) (node where no kept bond)
        L, E, sx = self._run(Z, 'elg', 3, pre); self._s = sx; return L, E

    def values(self, Z):
        """per-configuration guide value, for the checks: dict(lnB, EL, sign, logabs) with psi(z) = sign * exp(logabs) up to the factor common to all modes (none: logabs includes Re ln B)."""
        Z = np.asarray(Z, np.float64); l, E = self.amp(Z)
        if self.mode == 'K':
            cx = (self.w * np.exp(1j * l.imag) * (1.0 + self.alpha * (E - self.E))).real
            return dict(lnB=l, EL=E, sign=np.where(cx >= 0, 1.0, -1.0), logabs=l.real + np.log(np.abs(cx)))
        if self.mode == 'S1': la = l.real + self._r; return dict(lnB=l, EL=E, sign=self._s.copy(), logabs=la, r=self._r.copy())
        if self.mode == 'EJ': return dict(lnB=l, EL=E, sign=self._s.copy(), logabs=l.real + E)
        if self.mode == 'EB': return dict(lnB=l, EL=E, sign=self._s.copy(), logabs=l.real + np.log(np.abs(1.0 + self.alpha * (E - self.E))) + self._add)
        if self.mode == 'F':
            u = 1.0 + self.alpha * (E - self.E); sg = self._s.copy()
            if self.broken == 'sgn_u': sg = sg * np.where(u >= 0, 1.0, -1.0)
            return dict(lnB=l, EL=E, sign=sg, logabs=l.real + np.log(np.maximum(np.abs(u), self.delta)))
        if self.mode == 'SN':
            u = 1.0 + self.alpha * (E - self.E); sg = self._s.copy()
            if self.broken != 'no_sgn_u': sg = sg * np.where(u >= 0, 1.0, -1.0)
            return dict(lnB=l, EL=E, sign=sg, logabs=l.real.copy())
        if self.mode == 'C0': return dict(lnB=l, EL=E, sign=self._s.copy(), logabs=l.real + self._net(Z))
        if self.mode == 'M0': return dict(lnB=l, EL=E, sign=self._s.copy(), logabs=l.real.copy())
        if self.mode == 'MK':
            u = 1.0 + self.alpha * (E - self.E); return dict(lnB=l, EL=E, sign=self._s * np.where(u >= 0, 1.0, -1.0), logabs=l.real + np.log(np.abs(u)), u=u)
        la = l.real + (np.log(np.abs(1.0 + self.alpha * (E - self.E))) if self.mode != 'P0' else 0.0)
        return dict(lnB=l, EL=E, sign=self._s.copy(), logabs=la)

    def rows(self, X):
        self.n_calls += 1; B = X.shape[0]; self.n_rows += B
        s = X.astype(np.float64); anti = X[:, self.BI] != X[:, self.BJ]; wi, bi = np.nonzero(anti)
        if self.mode in ('P0', 'C0', 'M0'):
            l, _ = self.amp(s); sx, sr = self._s, self._sr
            rr = sx[wi] * sr[wi, bi]                                                       # g(y)/g(x) = s(x) s(y) |r_b|  (sr = s(y)|r|)
            if self.mode == 'C0':                                                          # reach-0 factor exp(net(y) - net(x)) from the spins alone
                Y = s[wi].copy(); q = np.arange(len(wi)); Y[q, self.BI[bi]] = s[wi, self.BJ[bi]]; Y[q, self.BJ[bi]] = s[wi, self.BI[bi]]
                nx = self._net(s); ny = self._net(Y); rr = rr * np.exp(ny - nx[wi])
            if not (np.all(np.isfinite(rr)) and np.all(rr != 0)): raise FloatingPointError('P1Guide P0: non-finite or zero ratio')
            return self.finish(X, anti, wi, bi, rr)
        Y = s[wi].copy(); q = np.arange(len(wi)); Y[q, self.BI[bi]] = s[wi, self.BJ[bi]]; Y[q, self.BJ[bi]] = s[wi, self.BI[bi]]
        if self.ratios == 'twoswap': l, E = self.amp(np.concatenate([s, Y]), self._two_pre(s, anti, wi, bi, Y))
        else: l, E = self.amp(np.concatenate([s, Y]))
        lx, Ex = l[:B], E[:B]; ly, Ey = l[B:], E[B:]
        if self.mode == 'K':
            fx = 1.0 + self.alpha * (Ex - self.E); fy = 1.0 + self.alpha * (Ey - self.E)
            ph = np.exp(1j * lx.imag); cx = (self.w * ph * fx).real; cy = (self.w * np.exp(ly - lx.real[wi]) * fy).real
            self.max_im = max(self.max_im, float(np.max(np.abs((self.w * ph * fx).imag))))
            rr = cy / cx[wi]
        elif self.mode == 'S1':
            sg = self._s; rx, ry = self._r[:B], self._r[B:]
            rr = sg[B:] * sg[:B][wi] * np.exp(ly.real - lx.real[wi] + ry - rx[wi])
        elif self.mode == 'EB':
            sg = self._s; ad = self._add; fx = np.abs(1.0 + self.alpha * (Ex - self.E)); fy = np.abs(1.0 + self.alpha * (Ey - self.E))
            self.min_abs_u = min(self.min_abs_u, float(fx.min()), float(fy.min()) if len(fy) else np.inf)
            rr = sg[B:] * sg[:B][wi] * np.exp(ly.real - lx.real[wi] + ad[B:] - ad[:B][wi]) * fy / fx[wi]
        elif self.mode == 'F':
            sg = self._s; ux = 1.0 + self.alpha * (Ex - self.E); uy = 1.0 + self.alpha * (Ey - self.E); fx = np.maximum(np.abs(ux), self.delta); fy = np.maximum(np.abs(uy), self.delta)
            self.min_abs_u = min(self.min_abs_u, float(np.abs(ux).min()), float(np.abs(uy).min()) if len(uy) else np.inf); self.n_x_rows += B; self.n_x_u_lt_delta += int(np.sum(np.abs(ux) < self.delta))
            rr = sg[B:] * sg[:B][wi] * np.exp(ly.real - lx.real[wi]) * fy / fx[wi]
            if self.broken == 'sgn_u': rr = rr * np.where(uy >= 0, 1.0, -1.0) * np.where(ux >= 0, 1.0, -1.0)[wi]
        elif self.mode == 'SN':
            sg = self._s; ux = 1.0 + self.alpha * (Ex - self.E); uy = 1.0 + self.alpha * (Ey - self.E)
            self.min_abs_u = min(self.min_abs_u, float(np.abs(ux).min()), float(np.abs(uy).min()) if len(uy) else np.inf); self.n_x_rows += B; self.n_x_u_neg += int(np.sum(ux < 0))
            rr = sg[B:] * sg[:B][wi] * np.exp(ly.real - lx.real[wi])
            if self.broken != 'no_sgn_u': rr = rr * np.where(uy >= 0, 1.0, -1.0) * np.where(ux >= 0, 1.0, -1.0)[wi]
        elif self.mode == 'EJ':
            sg = self._s; rr = sg[B:] * sg[:B][wi] * np.exp(ly.real - lx.real[wi] + Ey - Ex[wi])
        elif self.mode == 'MK':
            sg = self._s; ux = 1.0 + self.alpha * (Ex - self.E); uy = 1.0 + self.alpha * (Ey - self.E); q = sg[B:] * sg[:B][wi] * np.exp(ly.real - lx.real[wi])
            self.min_abs_u = min(self.min_abs_u, float(np.abs(ux).min()), float(np.abs(uy).min()) if len(uy) else np.inf); self.n_x_rows += B; self.n_x_u_neg += int(np.sum(ux < 0))
            self._mk = (Ex, Ey, wi, bi, q); self._lx_mk = lx; rr = q * uy / ux[wi]
        else:
            sg = self._s; fx = np.abs(1.0 + self.alpha * (Ex - self.E)); fy = np.abs(1.0 + self.alpha * (Ey - self.E))
            self.min_abs_u = min(self.min_abs_u, float(fx.min()), float(fy.min()) if len(fy) else np.inf)   # min |u| = min |1 + alpha (E_L - E)| over visited x and one-swap rows
            rr = sg[B:] * sg[:B][wi] * np.exp(ly.real - lx.real[wi]) * fy / fx[wi]
        if not (np.all(np.isfinite(rr)) and np.all(rr != 0)): raise FloatingPointError('P1Guide: non-finite or zero ratio')
        return self.finish(X, anti, wi, bi, rr)

    def _two_pre(self, s, anti, wi, bi, Y):
        """(ln B, dense one-swap ratios) of the B rows x and of the n endpoints y_b (concatenated, x first) from ONE two-swap lemma pass at x (see the class docstring)."""
        B = s.shape[0]; NB = self.NB; n = len(wi); t0 = time.time()
        dm = max(self._dmax, PL._dmax_of(self.lat, s)); self._dmax = dm
        pad = (-B) % self.tswc if B > self.tswc else 0                                      # fixed walker-chunk shapes (few compiles)
        sp = np.concatenate([s, np.repeat(s[:1], pad, 0)]) if pad else s
        f32 = self.precision == 'f32'
        d = PL.two_swap_ratios(self.params0 if f32 else self.p, sp, 'f32' if f32 else self.dtype, dmax=dm, walker_chunk=self.tswc, eval_path=self.eval_path, cond=f32 and self.guard_sel == 'target')
        lx = np.asarray(d['logB'])[:B]; r1 = np.asarray(d['r1'])[:B]; a = np.asarray(d['a'])[:B]; bb = np.asarray(d['b'])[:B]; r2 = np.asarray(d['r2'])[:B]
        if f32:
            lx = lx.astype(np.complex128); r1 = r1.astype(np.complex128); r2 = r2.astype(np.complex128); self.sec_f32 += time.time() - t0
        na = anti.sum(1); rank = np.arange(n) - (np.cumsum(na) - na)[wi]                    # position of bond bi in walker wi's compact first-swap list (bond order)
        assert np.array_equal(a[wi, rank], bi), 'two-swap compact first-swap list != nonzero(anti)'
        cdt = r1.dtype; ar = np.arange(B)[:, None]
        Rx = np.zeros((B, NB + 1), cdt); Rx[ar, np.where(a >= 0, a, NB)] = r1; Rx = Rx[:, :NB]
        r1y = r1[wi, rank]; bsel = bb[wi, rank]; r2sel = r2[wi, rank]                      # (n,), (n, dB), (n, dB)
        if self.broken == 'bc_swap': dc = Rx[wi[:, None], np.maximum(bsel, 0)]; den = np.where((bsel >= 0) & (dc != 0), dc, 1.0)   # BROKEN: divide by r1_c instead of r1_b (1 where c is not anti-aligned in x)
        else: den = r1y[:, None]
        with np.errstate(divide='ignore', invalid='ignore'): val = r2sel / den
        q = np.arange(n)[:, None]; Ry = np.zeros((n, NB + 1), cdt); Ry[q, np.where(bsel >= 0, bsel, NB)] = np.where(bsel >= 0, val, 0.0); Ry = Ry[:, :NB]
        with np.errstate(divide='ignore'): ly = lx[wi] + np.log(r1y)
        if self.audit > 0 and n:
            if f32:
                cn = None
                if self.guard_sel == 'target':
                    c1 = np.asarray(d['c1'])[:B]; c2 = np.asarray(d['c2'])[:B]; c1y = c1[wi, rank]; c2s = np.where(bsel >= 0, c2[wi, rank], 0.0); cn = np.maximum(c1y, c2s.max(1))
                lx, Rx, ly, Ry = self._audit32(B, s, Y, wi, lx, Rx, r1y, ly, Ry, cn, rank)
            else: ly, Ry = self._audit(B, Y, wi, r1y, ly, Ry)
        self.sec_two += time.time() - t0; self.n_two_walkers += B
        return np.concatenate([lx, ly]), np.concatenate([Rx, Ry])

    def _audit(self, B, Y, wi, r1y, ly, Ry):
        """guard of the two-swap path.  r2 of DISJOINT pairs loses digits on ill-conditioned x (pool_x/prod out_40, 300 walkers: one walker misses by 2e-6, 2% of the walkers by > 1e-10, k = 0 and k = 1 entries stay <= 1e-8).
        The `audit` endpoints with the largest |r1_b| of every walker are re-evaluated on the ONE-swap lemma (self._lem, the default path's own call) and their derived rows compared:
        err = max_c |R_derived - R_exact| / max_c |R_exact|.  A walker with err > audit_tol at any audited endpoint is redone entirely on the one-swap path (all its endpoints).  audit = 0: no guard."""
        n = len(wi); o = np.lexsort((-np.abs(r1y), wi)); ws = wi[o]; first = np.r_[0, np.nonzero(np.diff(ws))[0] + 1]; cnt = np.diff(np.r_[first, n])
        rk = np.arange(n) - np.repeat(first, cnt); pick = o[rk < self.audit]
        def ev(Yr):                                                                          # padded to whole chunks: one compiled shape (mode K does not pad small calls itself)
            m = len(Yr); pad = (-m) % self.chunk; Yp = np.concatenate([Yr, np.repeat(Yr[:1], pad, 0)]) if pad else Yr
            L_, R_, _ = self._chunks(Yp, self._lem, 3); return L_[:m], R_[:m]
        Lx, Rex = ev(Y[pick]); self.n_audit_evals += len(pick)
        err = np.max(np.abs(Ry[pick] - Rex), 1) / np.maximum(np.max(np.abs(Rex), 1), 1e-300); wbad = np.zeros(B); np.maximum.at(wbad, wi[pick], err)
        self.max_audit_err = max(self.max_audit_err, float(wbad.max())); bad = wbad > self.audit_tol; self.n_fallback_walkers += int(bad.sum())
        rows = np.nonzero(bad[wi])[0]
        if len(rows):
            Lf, Rf = ev(Y[rows]); self.n_fallback_evals += len(rows); Ry = Ry.copy(); ly = ly.copy(); Ry[rows] = Rf; ly[rows] = Lf
        return ly, Ry

    def _pick(self, wi, r1y, cn, B):
        """indices (into the n endpoints) audited: k per walker by guard_sel (see the class docstring)."""
        n = len(wi); k = self.audit
        def rank_in_walker(key):                                                              # rank of every endpoint inside its walker, ascending in key
            o = np.lexsort((key, wi)); ws = wi[o]; first = np.r_[0, np.nonzero(np.diff(ws))[0] + 1]; cnt = np.diff(np.r_[first, n])
            rk = np.empty(n, np.int64); rk[o] = np.arange(n) - np.repeat(first, cnt); return rk
        if self.guard_sel == 'random': return np.nonzero(rank_in_walker(self._grng.random(n)) < k)[0]
        if self.guard_sel == 'maxr1': return np.nonzero(rank_in_walker(-np.abs(r1y)) < k)[0]
        ns = (k + 1) // 2; s1 = rank_in_walker(np.abs(r1y)) < ns
        sc = np.where(s1, np.inf, -cn); rk2 = rank_in_walker(sc)                              # not-yet-chosen endpoints by decreasing cancellation
        return np.nonzero(s1 | (rk2 < k))[0]

    def _audit32(self, B, s, Y, wi, lx, Rx, r1y, ly, Ry, cn, rank):
        """f64 guard of the f32 two-swap pass (see the class docstring).  Returns the (possibly redone) lx, Rx, ly, Ry."""
        t0 = time.time(); n = len(wi); tol = self.audit_tol
        pick = self._pick(wi, r1y, cn, B)
        def ev(Zr):                                                                          # f64 one-swap lemma, padded to whole chunks (one compiled shape)
            m = len(Zr); pad = (-m) % self.chunk; Zp = np.concatenate([Zr, np.repeat(Zr[:1], pad, 0)]) if pad else Zr
            L_, R_, _ = self._chunks(Zp, self._lem, 3); return L_[:m], R_[:m]
        Zc = np.concatenate([s, Y[pick]]) if self.guard_x else Y[pick]
        Lc, Rc = ev(Zc); nx = B if self.guard_x else 0; self.n_audit_evals += len(Zc); self.n_guarded += B
        def lerr(a, b):                                                                      # ln B: Re relative to max(|Re|, 1), Im absolute mod 2 pi
            dr = np.abs(a.real - b.real) / np.maximum(np.abs(b.real), 1.0); di = np.abs(np.angle(np.exp(1j * (a.imag - b.imag)))); return np.maximum(dr, di)
        def rerr(a, b): return np.max(np.abs(a - b), 1) / np.maximum(np.max(np.abs(b), 1), 1e-300)
        wx = np.zeros(B); wy = np.zeros(B)
        if self.guard_x:
            Lx_e, Rx_e = Lc[:B], Rc[:B]; wx = np.maximum(rerr(Rx, Rx_e), lerr(lx, Lx_e))
        Ly_e, Ry_e = Lc[nx:], Rc[nx:]; pw = wi[pick]
        ey = np.maximum(rerr(Ry[pick], Ry_e), lerr(ly[pick], Ly_e))
        if self.guard_x: ey = np.maximum(ey, np.abs(r1y[pick] / np.exp(Ly_e - Lx_e[pw]) - 1.0))   # relative error of r1_b itself (the row error is relative to the row maximum)
        np.maximum.at(wy, pw, ey)
        werr = np.maximum(wx, wy); self.max_audit_err = max(self.max_audit_err, float(werr.max()))
        bad = werr > tol; self.n_fallback_walkers += int(bad.sum()); self.n_fb_x += int((wx > tol).sum()); self.n_fb_end += int((wy > tol).sum())
        if self.keep_guard_log: self.guard_log.append(dict(wx=wx, wy=wy, pick=pick, wi=wi.copy()))
        self.sec_guard += time.time() - t0; t1 = time.time()
        if bad.any():
            lx = lx.copy(); Rx = Rx.copy(); ly = ly.copy(); Ry = Ry.copy()
            Lb, Rb = ev(s[bad]); lx[bad] = Lb; Rx[bad] = Rb                                   # x redone
            rows = np.nonzero(bad[wi])[0]; Lf, Rf = ev(Y[rows]); self.n_fallback_evals += len(rows) + int(bad.sum()); ly[rows] = Lf; Ry[rows] = Rf
        self.sec_fallback += time.time() - t1
        return lx, Rx, ly, Ry

    def stats(self):
        return dict(delta=self.delta, n_x_rows=int(self.n_x_rows), n_x_u_lt_delta=int(self.n_x_u_lt_delta), n_x_u_neg=int(self.n_x_u_neg), n_rows=self.n_rows, n_eval=self.n_eval, n_calls=self.n_calls, mode=self.mode, noise=self.noise, min_abs_u=float(self.min_abs_u), s1_net_sec=float(self.s1_time), max_abs_r=float(self.max_abs_r),
                    ratios=self.ratios, eval_path=self.eval_path or PL.DEFAULT_PATH, n_two_walkers=int(self.n_two_walkers), sec_two=float(self.sec_two),
                    audit=self.audit, audit_tol=self.audit_tol, n_audit_evals=int(self.n_audit_evals), n_fallback_walkers=int(self.n_fallback_walkers), n_fallback_evals=int(self.n_fallback_evals), max_audit_err=float(self.max_audit_err),
                    precision=self.precision, guard_sel=self.guard_sel, guard_x=self.guard_x, n_guarded=int(self.n_guarded), n_fb_x=int(self.n_fb_x), n_fb_end=int(self.n_fb_end), sec_guard=float(self.sec_guard), sec_fallback=float(self.sec_fallback), sec_f32=float(self.sec_f32))
