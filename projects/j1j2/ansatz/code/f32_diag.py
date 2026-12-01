"""f32_diag.py: where does the f32 two-swap pass fail, and which audited endpoints catch it?  usage: f32_diag.py POOL_NPZ NCONF OUTJSON [seed=7]
NCONF pool configurations (beta = 1, as twoswap_check.py), ONE rows()-sized batch.  P1Guide(mode K, ratios twoswap, precision f32, audit 0 = no guard) gives the f32-derived (ln B(x), R(x), ln B(y_b), R(y_b)) and the cancellation scores;
the f64 one-swap lemma gives the exact values at x and at every endpoint.  Per walker: err_x, err_b (every endpoint, same formulas as P1Guide._audit32).  Then for every selection rule (target / maxr1 / random) and k = 1, 2, 4:
audited error = max(err_x, max over the picked endpoints err_b); a walker is TRULY BAD at T if max(err_x, max_b err_b) > T; MISSED if truly bad at T but audited error <= tol (tol = T).  Reports fallback fraction, missed walkers and the largest missed error."""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL
pool, nconf, outj = sys.argv[1], int(sys.argv[2]), sys.argv[3]; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 7
unpack = lambda w: (((np.asarray(w, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
z = np.load(pool); m = z['beta'] == 1.0; Xall = unpack(z['words'][m]); rng = np.random.default_rng(seed)
X = Xall[np.sort(rng.choice(len(Xall), nconf, replace=False))]
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8)
WCH = int(os.environ.get('TS_WCHUNK', 256)); TSWC = int(os.environ.get('TS_TSWC', 32))


class Cap(G2.P1Guide):
    def _audit32(self, B, s, Y, wi, lx, Rx, r1y, ly, Ry, cn, rank):
        self.cap = dict(B=B, s=s, Y=Y, wi=wi, lx=lx, Rx=Rx, r1y=r1y, ly=ly, Ry=Ry, cn=cn); return lx, Rx, ly, Ry


g = Cap(p0, al, E, w, chunk=WCH, mode='K', ratios='twoswap', eval_path='dedup', tswc=TSWC, audit=1, audit_tol=1e9, precision='f32', guard_sel='target')
anti = X[:, g.BI] != X[:, g.BJ]; wi, bi = np.nonzero(anti); s = X.astype(np.float64)
Y = s[wi].copy(); q = np.arange(len(wi)); Y[q, g.BI[bi]] = s[wi, g.BJ[bi]]; Y[q, g.BJ[bi]] = s[wi, g.BI[bi]]
t0 = time.time(); g._two_pre(s, anti, wi, bi, Y); c = g.cap; print('f32 pass', time.time() - t0, 'n endpoints', len(wi), flush=True)
B = c['B']; n = len(wi)
def ev(Zr):
    m_ = len(Zr); pad = (-m_) % WCH; Zp = np.concatenate([Zr, np.repeat(Zr[:1], pad, 0)]) if pad else Zr
    L_, R_, _ = g._chunks(Zp, g._lem, 3); return L_[:m_], R_[:m_]
t0 = time.time(); Lx_e, Rx_e = ev(s); Ly_e, Ry_e = ev(Y); print('f64 one-swap reference', time.time() - t0, flush=True)
lerr = lambda a, b: np.maximum(np.abs(a.real - b.real) / np.maximum(np.abs(b.real), 1.0), np.abs(np.angle(np.exp(1j * (a.imag - b.imag)))))
rerr = lambda a, b: np.max(np.abs(a - b), 1) / np.maximum(np.max(np.abs(b), 1), 1e-300)
ex = np.maximum(rerr(c['Rx'], Rx_e), lerr(c['lx'], Lx_e))
eb = np.maximum(np.maximum(rerr(c['Ry'], Ry_e), lerr(c['ly'], Ly_e)), np.abs(c['r1y'] / np.exp(Ly_e - Lx_e[wi]) - 1.0))
res = dict(pool=pool, n=nconf, n_endpoints=int(n), err_x_quantiles={q_: float(np.quantile(ex, q_)) for q_ in (.5, .9, .99, 1)}, err_b_quantiles={q_: float(np.quantile(eb, q_)) for q_ in (.5, .9, .99, 1)})
wmax = np.maximum(ex, np.array([eb[wi == i].max() if (wi == i).any() else 0 for i in range(B)]))
res['walker_max_err_quantiles'] = {q_: float(np.quantile(wmax, q_)) for q_ in (.5, .9, .99, 1)}
for T in (1e-7, 1e-6, 1e-5):
    res[f'frac_truly_bad_{T:g}'] = float((wmax > T).mean()); res[f'frac_x_bad_{T:g}'] = float((ex > T).mean())
    # x alone sees what fraction of the bad walkers, and the endpoint-only part
print(json.dumps({k: v for k, v in res.items()}, indent=1), flush=True)
sel = {}
for rule in ('target', 'maxr1', 'random'):
    for k in (1, 2, 4):
        g.audit = k; g.guard_sel = rule; g._grng = np.random.default_rng(1)
        pick = g._pick(wi, c['r1y'], c['cn'], B); wy = np.zeros(B); np.maximum.at(wy, wi[pick], eb[pick]); aud = np.maximum(ex, wy)
        for T in (1e-7, 1e-6):
            bad = aud > T; true = wmax > T; missed = true & ~bad
            sel[f'{rule}_k{k}_T{T:g}'] = dict(fallback_frac=float(bad.mean()), truly_bad_frac=float(true.mean()), n_missed=int(missed.sum()), max_missed_err=float(wmax[missed].max()) if missed.any() else 0.0)
            print(rule, k, T, sel[f'{rule}_k{k}_T{T:g}'], flush=True)
        # without the x check (endpoints only)
        for T in (1e-6,):
            bad = wy > T; true = wmax > T; missed = true & ~bad
            sel[f'{rule}_k{k}_T{T:g}_noX'] = dict(fallback_frac=float(bad.mean()), n_missed=int(missed.sum()), max_missed_err=float(wmax[missed].max()) if missed.any() else 0.0)
res['selection'] = sel
# which endpoint of a walker is the worst, in terms of the two scores
wrs = np.argsort(np.argsort(np.abs(c['r1y'])))   # global rank (not used further)
worst = np.zeros(B, int) - 1
for i in range(B):
    ii = np.nonzero(wi == i)[0]
    if len(ii): worst[i] = ii[np.argmax(eb[ii])]
rk_small = np.array([int((np.abs(c['r1y'][wi == wi[j]]) < np.abs(c['r1y'][j])).sum()) for j in worst[worst >= 0]]); rk_c = np.array([int((c['cn'][wi == wi[j]] > c['cn'][j]).sum()) for j in worst[worst >= 0]])
res['worst_endpoint_rank_by_small_r1_quantiles'] = {q_: float(np.quantile(rk_small, q_)) for q_ in (.5, .9, 1)}; res['worst_endpoint_rank_by_cancellation_quantiles'] = {q_: float(np.quantile(rk_c, q_)) for q_ in (.5, .9, 1)}
np.savez_compressed(outj.replace('.json', '.npz'), ex=ex, eb=eb, wi=wi, r1y=c['r1y'], cn=c['cn'], wmax=wmax)
json.dump(res, open(outj, 'w'), indent=1, default=float); print('F32_DIAG_DONE', outj)
