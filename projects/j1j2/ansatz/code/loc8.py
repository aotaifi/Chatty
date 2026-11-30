#!/usr/bin/env python3
"""loc8.py OUTDIR [NX] : 8x8 locality of D = E_L[g](y) - E_L[g](x), g = sgn(M1)|B_0|, with the generic routine loc_core.py (STORAGE_PROBLEM.md 'LOCALITY UNDER THE FROZEN sgn(M1) AT 8x8, REGISTERED').
Backend: gfmc_b2.P1Guide mode 'P0' (one pp2_lemma.one_swap_ratios call per point, sign s(x) = sgn Re[w e^{i Im lnB(x)}], s(y_b) = sgn Re[w e^{i Im lnB(x)} r_b]; reused, not re-derived):
  sgp_b = s(x) sgn(sr_b), lr_b = ln|sr_b|, sr = sy |r|.  Known case: E_L[g] by P1Guide mode 'E1' (jitted elg, separate code path) at x and at y, vs the term sum.
Configurations: NX x drawn (seed SEED8, without replacement) from the beta = 1 entries of pool_x/prod/out_1..5.npz.  Resumable: per-chunk npz in OUTDIR/chunks."""
import os, sys, json, time, hashlib, pickle
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax
jax.config.update('jax_enable_x64', True)
import s1_8x8_lib as S1
import gfmc_b2 as GB
import loc_core as LC
OUT = sys.argv[1]; NX = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
SEED8 = 20261130; XCH = int(os.environ.get('LOC8_XCH', '20')); CH = int(os.environ.get('LOC8_CHUNK', '512'))
POOLD = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/pool_x/prod'
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
BI, BJ, JB = S1.BI, S1.BJ, S1.JB; NB = 256
GEO = LC.Geom(JB, LC.torus_dist(8, BI, BJ))

class Backend8:
    broken = False
    def __init__(self, P0, E1): self.P0, self.E1 = P0, E1
    def anti(self, C): return C[:, BI] != C[:, BJ]
    def swap(self, C, p):
        Y = C.copy(); q = np.arange(len(C)); Y[q, BI[p]] = C[q, BJ[p]]; Y[q, BJ[p]] = C[q, BI[p]]; return Y
    def ev(self, C, act):
        self.P0.amp(C); sx = self.P0._s; sr = self.P0._sr
        assert np.all(np.isfinite(sr[act])) and np.all(sr[act] != 0), 'zero/non-finite one-swap ratio on an active bond'
        sgp = np.where(act, sx[:, None] * np.sign(sr), 0.0) if not self.broken else np.where(act, 1.0, 0.0)
        with np.errstate(divide='ignore'): lr = np.where(act, np.log(np.abs(sr)), 0.0)
        return sgp, lr
    def EL_direct(self, C): return self.E1.amp(C)[1]

def load_x():
    W, Bt, Ch, Fi = [], [], [], []
    for i in range(1, 6):
        z = np.load(f'{POOLD}/out_{i}.npz'); m = z['beta'] == 1.0; W.append(z['words'][m]); Ch.append(z['chain'][m]); Fi.append(np.full(m.sum(), i))
    return np.concatenate(W), np.concatenate(Ch), np.concatenate(Fi)

if __name__ == '__main__':
    os.makedirs(OUT + '/chunks', exist_ok=True)
    alpha, E, w = S1.load_consts(); assert round(alpha, 5) == -0.17543, alpha
    p = S1.load_B0(); P0 = GB.P1Guide(p, alpha, E, w, chunk=CH, dtype='f64', mode='P0'); E1 = GB.P1Guide(p, alpha, E, w, chunk=CH, dtype='f64', mode='E1')
    be = Backend8(P0, E1)
    words, chain, fidx = load_x(); rng = np.random.default_rng(SEED8); sel = np.sort(rng.choice(len(words), size=NX, replace=False))
    xs = S1.unpack_words(words[sel]).astype(np.float64); log(f'drew {NX} x of {len(words)} beta=1 entries; {len(np.unique(words[sel]))} distinct; nactive mean {(xs[:, BI] != xs[:, BJ]).sum(1).mean():.1f}; NDB {GEO.NDB}')
    res = dict(NX=NX, seed=SEED8, pool_entries=int(len(words)), draw_index_md5=hashlib.md5(sel.tobytes()).hexdigest(), alpha=alpha, E=E, w=[w.real, w.imag], params_sha256=S1.PROD8_SHA, J2=0.5, NB=NB,
               chains_drawn=sorted(set(int(c) for c in chain[sel])), definition='torus Manhattan, min over 4 site pairs; terms in the lattice frame; sign function = gfmc_b2.P1Guide P0 (frozen sgn(M1))')
    # broken known case: sign products := 1 on the first chunk, must fail the known case
    be.broken = True; ob = LC.chunk_terms(xs[:5], be, GEO, known=True); be.broken = False; res['broken_known_err'] = ob['known_err']; log(f'broken (sign products := 1) known-case error {ob["known_err"]:.3e}')
    outs = []; nch = (NX + XCH - 1) // XCH; tl = time.time(); nl0 = 0
    for ci in range(nch):
        f = f'{OUT}/chunks/c{ci:04d}.pkl'
        if os.path.exists(f): outs.append(pickle.load(open(f, 'rb'))); continue
        o = LC.chunk_terms(xs[ci * XCH:(ci + 1) * XCH], be, GEO, known=True); pickle.dump(o, open(f + '.tmp', 'wb')); os.replace(f + '.tmp', f); outs.append(o)
        log(f'chunk {ci + 1}/{nch} pairs {int(o["npairs"].sum())} known_err {o["known_err"]:.2e} elapsed {time.time() - tl:.0f}s')
    res['tab'] = LC.aggregate(outs, GEO, alpha, np.random.default_rng(3)); a = res['tab']
    res['pairs_total'] = a['pairs_total']; res['sec_this_run'] = time.time() - T0; res['status'] = 'DONE'
    json.dump(res, open(f'{OUT}/result.json', 'w'), indent=1, default=float)
    log(f'rms D {a["rms_D"]:.5g} known err {a["known_max_err"]:.2e} flips ' + ' '.join(f'{v:.4f}' for v in a['flip_fraction_by_d']) + ' S ' + ' '.join(f'{a["d0"][d]["S"]:.4f}' for d in range(5)))
    log(f'VERDICT_LOC8 {"DONE" if a["known_max_err"] <= 1e-10 else "KNOWN_CASE_FAILED"} known_max_err {a["known_max_err"]:.3e}')
