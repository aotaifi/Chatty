"""f32_diag1.py: error census against the f64 one-swap lemma on NCONF pool configs (x and every one-swap endpoint y_b):  (1) f64 two-swap pass (sanity of this harness; the guard of 6a15829 says <= 7e-7 on 12% of the walkers),
(2) f32 one-swap lemma at x and at every endpoint (the 10.3x path of the A40 audit, no guard), (3) f32 two-swap pass.  Errors as P1Guide._audit32: row error max_c|dR|/max_c|R| and ln B (Re relative to max(|Re|, 1), Im absolute mod 2 pi).
usage: f32_diag1.py POOL NCONF OUTJSON [seed=7]"""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax, jax.numpy as jnp, gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL
pool, nconf, outj = sys.argv[1], int(sys.argv[2]), sys.argv[3]; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 7
unpack = lambda w: (((np.asarray(w, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
z = np.load(pool); m = z['beta'] == 1.0; Xall = unpack(z['words'][m]); rng = np.random.default_rng(seed)
X = Xall[np.sort(rng.choice(len(Xall), nconf, replace=False))]
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8)
WCH = int(os.environ.get('TS_WCHUNK', 256)); TSWC = int(os.environ.get('TS_TSWC', 32))
class Cap(G2.P1Guide):
    def _two_pre(self, *a): self.out = super()._two_pre(*a); return self.out
g = Cap(p0, al, E, w, chunk=WCH, mode='K', ratios='twoswap', eval_path='dedup', tswc=TSWC, audit=0)
g32 = Cap(p0, al, E, w, chunk=WCH, mode='K', ratios='twoswap', eval_path='dedup', tswc=TSWC, audit=0, precision='f32')
anti = X[:, g.BI] != X[:, g.BJ]; wi, bi = np.nonzero(anti); s = X.astype(np.float64); B = len(X); n = len(wi)
Y = s[wi].copy(); q = np.arange(n); Y[q, g.BI[bi]] = s[wi, g.BJ[bi]]; Y[q, g.BJ[bi]] = s[wi, g.BI[bi]]
Z = np.concatenate([s, Y])
def ev(Zr, p, rd):
    pad = (-len(Zr)) % WCH; Zp = np.concatenate([Zr, np.repeat(Zr[:1], pad, 0)]) if pad else Zr; L = []; R = []
    for i in range(0, len(Zp), WCH):
        l_, r_ = PL._one_j(p, jnp.asarray(Zp[i:i + WCH], rd)); L.append(np.asarray(l_)); R.append(np.asarray(r_))
    return np.concatenate(L)[:len(Zr)].astype(np.complex128), np.concatenate(R)[:len(Zr)].astype(np.complex128)
t0 = time.time(); Le, Re = ev(Z, p0.cast('f64'), jnp.float64); print('f64 one-swap reference', time.time() - t0, flush=True)
t0 = time.time(); L1, R1 = ev(Z, p0.cast('f32'), jnp.float32); print('f32 one-swap', time.time() - t0, flush=True)
t0 = time.time(); g._two_pre(s, anti, wi, bi, Y); L2, R2 = g.out; print('f64 two-swap', time.time() - t0, flush=True)
t0 = time.time(); g32._two_pre(s, anti, wi, bi, Y); L3, R3 = g32.out; print('f32 two-swap', time.time() - t0, flush=True)
lerr = lambda a, b: np.maximum(np.abs(a.real - b.real) / np.maximum(np.abs(b.real), 1.0), np.abs(np.angle(np.exp(1j * (a.imag - b.imag)))))
rerr = lambda a, b: np.max(np.abs(a - b), 1) / np.maximum(np.max(np.abs(b), 1), 1e-300)
wid = np.r_[np.arange(B), wi]; res = dict(pool=pool, n=nconf, n_endpoints=int(n))
for name, L, R in (('f64_twoswap', L2, R2), ('f32_oneswap', L1, R1), ('f32_twoswap', L3, R3)):
    e = np.maximum(rerr(R, Re), lerr(L, Le)); ex = e[:B]; ey = e[B:]
    wmax = np.zeros(B); np.maximum.at(wmax, wi, ey)
    d = dict(x_quantiles={str(q_): float(np.quantile(ex, q_)) for q_ in (.1, .5, .9, .99, 1)}, endpoint_quantiles={str(q_): float(np.quantile(ey, q_)) for q_ in (.1, .5, .9, .99, 1)})
    for T in (1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3): d[f'frac_endpoints_gt_{T:g}'] = float((ey > T).mean()); d[f'frac_x_gt_{T:g}'] = float((ex > T).mean()); d[f'frac_walkers_any_endpoint_gt_{T:g}'] = float((wmax > T).mean())
    res[name] = d; print(name, json.dumps(d), flush=True)
    np.savez_compressed(outj.replace('.json', f'_{name}.npz'), ex=ex, ey=ey, wi=wi)
json.dump(res, open(outj, 'w'), indent=1); print('F32_DIAG1_DONE')
