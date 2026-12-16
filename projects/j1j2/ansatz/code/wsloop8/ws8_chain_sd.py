#!/usr/bin/env python3
"""ws8_chain_sd.py <s3_grade.py arguments>: one FN-grade chain of the SEEDED state psi = Re[w (B_0 + sum_j a_j B_j)] (ws8sdparams terms in $WS_SD: t00.npz.. and a.npy), s3_grade kind P0 arguments (--params = t00.npz).
Same walker code, stop-file wrapper and outputs as ws8_chain.py; only the guide's rows() is replaced: ONE one-swap lemma call per term at x (B_j(x), ratios r_jb = B_j(y_b)/B_j(x)),
    psi(y_b)/psi(x) = Re[w ph (r_0b + sum_j a_j rho_j r_jb)] / Re[w ph (1 + sum_j a_j rho_j)],  rho_j = B_j(x)/B_0(x),  ph = exp(i Im ln B_0(x))   (the mode-K arithmetic of gfmc_b2.P1Guide with f = 1 + sum a rho).
a = 0 (all coefficients zero) reproduces P0 (sgn Re[w B_0] |B_0|) exactly when B_0 is real up to the phase of w.  Cost (1 + k) lemma calls per row."""
import os, sys, time, types
SNAP = os.environ['WS_SNAP']; sys.path.insert(0, os.path.join(SNAP, 'ansatz')); os.environ.setdefault('GFMC_M1_CODE', os.path.join(SNAP, 'm1')); sys.path.insert(1, os.environ['GFMC_M1_CODE'])
import numpy as np
import gfmc_aug8 as G8
import s3_grade as G
import s3_lib as L


class StopOrWall:
    def __init__(self, wall): self.wall = float(wall)
    def __float__(self): return self.wall
    def __lt__(self, x): return bool(x > self.wall or os.path.exists(os.environ.get('WS_STOPFILE', '/nonexistent/none')))
    def __gt__(self, x): return not self.__lt__(x)


def rows_seed(self, X):
    import jax.numpy as jnp
    self.n_calls += 1; B = X.shape[0]; self.n_rows += B; s = X.astype(np.float64); anti = X[:, self.BI] != X[:, self.BJ]; wi, bi = np.nonzero(anti)
    outs = []
    for p in self.sd_terms:
        lb = []; rr = []
        for i in range(0, B, self.chunk):
            blk = s[i:i + self.chunk]; m = len(blk)
            if m < self.chunk: blk = np.concatenate([blk, np.repeat(blk[:1], self.chunk - m, 0)])
            l_, r_, _ = self._lem(p, jnp.asarray(blk, self.rd)); lb.append(np.asarray(l_)[:m]); rr.append(np.asarray(r_)[:m])
        outs.append((np.concatenate(lb), np.concatenate(rr)))
    self.n_eval += B * len(self.sd_terms)
    l0, r0 = outs[0]; ph = np.exp(1j * l0.imag); num = r0.copy(); den = np.ones(B, np.complex128)
    for j in range(1, len(outs)):
        a = self.sd_a[j - 1]
        if a == 0.0: continue
        lj, rj = outs[j]; rho = np.exp(lj - l0)
        num = num + a * rho[:, None] * rj; den = den + a * rho
    cx = (self.w * ph * den).real; cy = (self.w * ph[:, None] * num).real; rr_ = cy[wi, bi] / cx[wi]
    self._lx = l0 + np.log(np.abs(den)); self.last_lb = 2.0 * np.real(self._lx[:B]); self.min_abs_cx = min(getattr(self, 'min_abs_cx', np.inf), float(np.abs(cx).min())); self.max_im = max(getattr(self, 'max_im', 0.0), float(np.max(np.abs((self.w * ph * den).imag))))
    if not (np.all(np.isfinite(rr_)) and np.all(rr_ != 0)): raise FloatingPointError('seeded guide: non-finite or zero ratio')
    return self.finish(X, anti, wi, bi, rr_)


_mk = L.make_guide
def make_guide(kind, base, *a, **k):
    g, info = _mk(kind, base, *a, **k)
    d = os.environ.get('WS_SD')
    if d and kind == 'P0':
        import pp2_lemma as PL
        av = np.load(os.path.join(d, 'a.npy')); terms = []
        for j in range(len(av) + 1):
            pj = os.path.join(d, f't{j:02d}.npz'); terms.append(PL.PP2.from_rbmpp_npz(pj).cast(g.dtype))
        g.sd_terms = terms; g.sd_a = [float(x) for x in av]; g.rows = types.MethodType(rows_seed, g)
        info.update(seeded=True, sd_dir=d, sd_k=int(len(av)), sd_max_abs_a=float(np.abs(av).max()))
    return g, info
L.make_guide = make_guide
_orig = G8.run_chain
def run_chain(g, X0, out, a, info, P):
    a.maxsec = StopOrWall(a.maxsec); return _orig(g, X0, out, a, info, P)
G8.run_chain = run_chain
if __name__ == '__main__':
    G.main()
