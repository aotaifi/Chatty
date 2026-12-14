"""ws8lib.py: WHOLE-STATE LOOP 8x8, round 1 (psi_0 = pure PP of pp8_pure/stageA, target t_1 = (1 + alpha (H - E)) psi_0, stored state = ONE T=1 fully symmetric
pair product, 1024 images, ppsum8lib).  Mixture-law rows, MBAR (Bennett) normalisations, weights w = 1/q, LM fit through ppsum8/fit8.fit (damping floor).
Rows: component 0 = Born rows of psi_0 (stageA/signB/pool/pool.npz, 1024 chains x 128), component 1 = Born rows of the (stale) fitted state phi_k
(ppsum8lib.walk, 1024 images), component 2 = Born rows of |t_1|^2 (Metropolis with ppsum8lib.pp_hpsi, identity image).
Mixture density q(x) = sum_k (n_k/n) u_k(x)/Z_k, u_0 = psi_0^2, u_1 = phi_k^2, u_2 = t_1^2; Z_k by the self-consistent (MBAR) equations
Z_k = sum_i u_k(x_i) / sum_l n_l u_l(x_i)/Z_l  over ALL rows (a ratio estimator from the overlaps of the three densities on the rows; only ratios matter).
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'ppsum8')); sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
import ppsum8lib as S

SA = '/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA'
PPF = f'{SA}/inputs/pp_params_final.npz'; CONSTS = f'{SA}/inputs/pp_consts.json'; POOL = f'{SA}/signB/pool/pool.npz'
K_FN_SITE = -0.4989409; K_FN = K_FN_SITE * 64; K_FN_ERR_SITE = 0.0000041
E_K_VAR = -31.9157865689746
IM1 = (S.IMG[:1], S.FL[:1], S.INV[:1]); IMF = (S.IMG, S.FL, S.INV)
T0 = time.time()


def log(m): print(f'[{time.strftime("%m-%d %H:%M:%S")} {time.time() - T0:7.0f}s] {m}', flush=True)


def consts():
    c = json.load(open(CONSTS)); return float(c['alpha']), float(c['E'])


def f0():
    f = np.array(np.load(PPF)['f'], float); g = 0.5 * (f + f.T); np.fill_diagonal(g, 0.0); return g


def hpsi_im(fs, cs, codes, im):
    codes = np.ascontiguousarray(codes, np.uint64); P = np.empty(len(codes)); H = np.empty(len(codes))
    fs = np.ascontiguousarray(np.asarray(fs, float).reshape(-1, S.N, S.N)); cs = np.ascontiguousarray(cs, float)
    for a in range(0, len(codes), 20000):
        p, h, _ = S.pp_hpsi(fs, cs, codes[a:a + 20000], im[0], im[1], im[2], S.BI, S.BJ, S.JB); P[a:a + 20000] = p; H[a:a + 20000] = h
    return P, H


EP_FN_PSI0 = -0.497344 * 64          # FN energy of psi_0's own signs (pp8_pure/stageA grade P0, -0.497344(24)/site): the E' of the FN equation whose Jacobi sweep f_J is
F0_CAP = 1.22; NODE = -69.0          # f_J cap and node value of the fixed family (gfmc_b2 EJ_F0, pp2_lemma NODE_ADD; A40/A41, S152)


def quant(codes, f, im=IM1):
    """psi, H psi, SK = sum_{kept b} HW_b |psi(y_b)/psi|, VA = sum_{other b} HW_b |psi(y_b)/psi|, H_xx at rows (kept: psi(y) psi(x) < 0; pp2_lemma._fj_parts arithmetic)."""
    import ws8kern as K
    codes = np.ascontiguousarray(codes, np.uint64); n = len(codes); P = np.empty(n); H = np.empty(n); SK = np.empty(n); VA = np.empty(n)
    sig = S.unpack(codes); hxx = 0.25 * (sig[:, S.BI] * sig[:, S.BJ] * S.JB[None]).sum(1)
    fs = np.ascontiguousarray(f[None], float); cs = np.ones(1)
    for a in range(0, n, 20000):
        p, h, _, off = K.pp_hpsi_off(fs, cs, codes[a:a + 20000], im[0], im[1], im[2], S.BI, S.BJ, S.JB)
        r = off / p[:, None]; hw = S.JB[None] / 2
        P[a:a + 20000] = p; H[a:a + 20000] = h; SK[a:a + 20000] = np.where(r < 0, hw * np.abs(r), 0).sum(1); VA[a:a + 20000] = np.where(r > 0, hw * r, 0).sum(1)
    return dict(psi=P, h=H, SK=SK, VA=VA, hxx=hxx)


def add_of(q, c, EP=EP_FN_PSI0, f0=F0_CAP):
    """add = c sign(f_J) min(|f_J|, f0), f_J = ln SK - ln(H_xx + VA - EP); non-finite (no kept bond, or den <= 0) -> NODE; c = 0 -> 0 (the Lanczos-only target)."""
    if c == 0.0: return np.zeros(len(q['psi']))
    den = q['hxx'] + q['VA'] - EP
    with np.errstate(divide='ignore', invalid='ignore'): fj = np.log(q['SK']) - np.log(den)
    return np.where(np.isfinite(fj), c * np.sign(fj) * np.minimum(np.abs(fj), f0), NODE)


class Start:
    """psi_0 (identity image) and the step target t = (psi + alpha (H psi - E psi)) e^{add}, add = c f_J-factor (c = 0: Lanczos only); alpha may be overridden (alpha=0 known, -alpha broken)."""
    def __init__(self, alpha=None, c=0.0, EP=EP_FN_PSI0, f0cap=F0_CAP):
        a, E = consts(); self.alpha = a if alpha is None else float(alpha); self.E = E; self.f = f0(); self.c = float(c); self.EP = EP; self.f0cap = f0cap

    def quant(self, codes): return quant(codes, self.f)

    def t_q(self, q, alpha=None, c=None, E=None):
        al = self.alpha if alpha is None else alpha; cc = self.c if c is None else c; E = self.E if E is None else E
        return (q['psi'] + al * (q['h'] - E * q['psi'])) * np.exp(add_of(q, cc, self.EP, self.f0cap))

    def psi_h(self, codes): return hpsi_im([self.f], [1.0], codes, IM1)

    def tvals(self, codes):
        q = self.quant(codes); return q['psi'], q['h'], self.t_q(q)

    def ht_two_hop(self, codes):
        """H t at rows = Hd t(x) + sum_{b anti} HW_b t(y_b): t at the neighbours from their own one-hop data (two-hop evaluation).  Returns psi, H psi, H t."""
        codes = np.asarray(codes, np.uint64); q = self.quant(codes); t = self.t_q(q)
        sig = S.unpack(codes); hd = 0.25 * (sig[:, S.BI] * sig[:, S.BJ] * S.JB[None]).sum(1); ht = hd * t
        for b in range(len(S.BI)):
            pb, qb = int(S.BI[b]), int(S.BJ[b]); idx = np.nonzero(sig[:, pb] != sig[:, qb])[0]
            if not len(idx): continue
            y = codes[idx] ^ (np.uint64(1) << np.uint64(pb)) ^ (np.uint64(1) << np.uint64(qb)); ty = self.t_q(self.quant(y)); ht[idx] += 0.5 * S.JB[b] * ty
        return q['psi'], q['h'], ht


class StateF:
    """any 1024-image state (f, scale-free) for the round-2+ joint table: quant() at all 1024 images; alpha, E are the Lanczos constants of the target."""
    def __init__(self, f, alpha, E): self.f = np.ascontiguousarray(f, float); self.alpha = float(alpha); self.E = float(E)
    def quant(self, codes): return quant(codes, self.f, IMF)


def pool_rows():
    z = np.load(POOL); return z['words'].astype(np.uint64), z['chain'].astype(np.int64)


def boot_chain(chain, fn, nb=200, seed=5):
    u = np.unique(chain); grp = [np.where(chain == q)[0] for q in u]; rng = np.random.default_rng(seed)
    return float(np.std([fn(np.concatenate([grp[i] for i in rng.integers(0, len(u), len(u))])) for _ in range(nb)]))


def erel(E, err=0.0): return (E - K_FN) / abs(K_FN), err / abs(K_FN)


# ------------------------------------------------------------------ samplers
def walk_phi(fs, cs, codes, nsweep, seeds, chunk=None):
    """Born walkers of the 1024-image state; nsweep sweeps = 256 bond picks each; returns codes, mean acceptance, max drift."""
    out, acc, att, drift = S.walk(fs, cs, codes, int(nsweep) * len(S.BI), seeds)
    return out, float(acc.sum() / max(1, att.sum())), float(drift.max())


def walk_t(st, codes, nsweep, rng):
    """Metropolis on |t|^2 (single image + H via pp_hpsi); one step = every walker picks a uniform bond (parallel: stay), swap proposal, accept min(1,(t'/t)^2)."""
    codes = np.array(codes, np.uint64); K = len(codes); _, _, tc = st.tvals(codes); nacc = 0; natt = 0
    one = np.uint64(1)
    for it in range(int(nsweep) * len(S.BI)):
        b = rng.integers(0, len(S.BI), K); p = S.BI[b].astype(np.uint64); q = S.BJ[b].astype(np.uint64)
        anti = ((codes >> p) & one) != ((codes >> q) & one); idx = np.nonzero(anti)[0]
        if not len(idx): continue
        y = codes[idx] ^ (one << p[idx]) ^ (one << q[idx]); _, _, ty = st.tvals(y)
        ok = rng.random(len(idx)) < (ty / tc[idx]) ** 2; ii = idx[ok]
        codes[ii] = y[ok]; tc[ii] = ty[ok]; nacc += int(ok.sum()); natt += len(idx)
    return codes, nacc / max(1, natt)


# ------------------------------------------------------------------ mixture
def mbar(logu, comp, ncomp, iters=2000, tol=1e-12):
    """logu (n, ncomp): log u_k(x_i); comp (n,) component of each row.  Returns log Z_k (gauge: Z_0 = 1), log q_i (normalised mixture density, unnormalised by n)."""
    nk = np.bincount(comp, minlength=ncomp).astype(float); n = len(comp); lz = np.zeros(ncomp)
    for it in range(iters):
        a = logu + (np.log(nk) - lz)[None, :]; lden = np.logaddexp.reduce(a, axis=1)       # log sum_l n_l u_l/Z_l
        new = np.array([np.logaddexp.reduce(logu[:, k] - lden) for k in range(ncomp)]); new -= new[0]
        if np.max(np.abs(new - lz)) < tol: lz = new; break
        lz = new
    a = logu + (np.log(nk / n) - lz)[None, :]; lq = np.logaddexp.reduce(a, axis=1)
    return lz, lq


def ess(a):
    a = np.asarray(a, float); return float(a.sum() ** 2 / np.sum(a ** 2))


def logabs(x):
    with np.errstate(divide='ignore'): return np.log(np.abs(x))
