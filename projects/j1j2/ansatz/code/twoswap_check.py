"""twoswap_check.py: KNOWN CASE A for P1Guide --ratios twoswap (8x8 stage 1).  usage: twoswap_check.py POOL_NPZ NCONF THETA OUTJSON [paths=old,pack,dedup] [modes=K,P0,E1,E1n,S1]
For NCONF configurations of the pool (beta = 1, seed 7 as s1_check.py) and every mode: the one-swap guide (default) and the two-swap guide (ratios='twoswap', each evaluation path) are run on the same rows(X) call.
Compared (max over all entries, x and every endpoint y_b):  ln B, E_L slot (K: complex lemma E_L; E1/E1n: E_L[g]; S1: r), signs, and the GFMC outputs rate (B, NB), d_FN, walker E_L = d_FN - sum rate.
Metrics: max |a - b| / max(|b|) over the array ('scale') and max over entries of |a-b| / |b| ('elem', entries with |b| > 1e-8 max|b|).  PASS line <= 1e-10 (scale) for every mode.
BROKEN: broken='bc_swap' (divide B(x^{bc})/B(x) by r1_c instead of r1_b) must give O(1) differences."""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL
pool, nconf, theta, outj = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
paths = (sys.argv[5] if len(sys.argv) > 5 else 'old,pack,dedup').split(','); modes = (sys.argv[6] if len(sys.argv) > 6 else 'K,P0,E1,E1n,S1').split(',')
unpack = lambda w: (((np.asarray(w, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
z = np.load(pool); m = z['beta'] == 1.0; Xall = unpack(z['words'][m]); rng = np.random.default_rng(7)
X = Xall[np.sort(rng.choice(len(Xall), nconf, replace=False))]
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8)
WCH = int(os.environ.get('TS_WCHUNK', 256)); TSWC = int(os.environ.get('TS_TSWC', 32)); RB = int(os.environ.get('TS_ROWBATCH', 100))   # rows() called on batches of RB walkers (as the walker code does)


class Rec(G2.P1Guide):
    """stashes what the rows() call computed at x and at the endpoints: (ln B, E slot, sign, r)."""
    def amp(self, Z, pre=None):
        l, E = super().amp(Z, pre); self.stash.append(dict(l=l, E=E, s=None if self._s is None else np.array(self._s), r=None if self.s1 is None else np.array(self._r))); return l, E


def run(g, X):
    g.stash = []; R = []; D = []; ST = []
    for i in range(0, len(X), RB):
        r, d = g.rows(X[i:i + RB]); R.append(r); D.append(d); ST.append(g.stash[-1]); g.stash.clear()
    cat = lambda k: np.concatenate([s[k] for s in ST]) if ST[0][k] is not None else None
    out = dict(rate=np.concatenate(R), dFN=np.concatenate(D)); out['EL'] = out['dFN'] - out['rate'].sum(1)
    out['lnB'] = cat('l'); out['Eslot'] = cat('E'); out['sign'] = cat('s'); out['r'] = cat('r'); return out


def cmp(a, b):
    a = np.asarray(a); b = np.asarray(b); sc = max(float(np.max(np.abs(b))), 1e-300); dd = np.abs(a - b)
    msk = np.abs(b) > 1e-8 * sc
    with np.errstate(divide='ignore', invalid='ignore'): rel = np.where(msk, dd / np.abs(b), 0.0)
    return dict(scale=float(dd.max() / sc), elem=float(rel.max()), nzpattern_equal=bool(np.array_equal(a != 0, b != 0)) if a.dtype.kind != 'c' else True)


res = dict(pool=pool, n=int(nconf), theta=theta, rowbatch=RB, tswc=TSWC, wchunk=WCH, E=E, alpha=al, paths=paths, modes=modes)
for mode in modes:
    kw = {}
    if mode == 'S1':
        import s1_8x8_lib as S1L; kw = dict(s1=S1L.S1Copy(theta, chunk=int(os.environ.get('TS_S1CHUNK', 2048)), params=p0, consts=G8.M1CONSTS), s1_consts=G8.M1CONSTS)
    if mode == 'E1n': kw['noise'] = 0.14
    AUD = int(os.environ.get('TS_AUDIT', 2)); ATOL = float(os.environ.get('TS_ATOL', 1e-11))
    mk = lambda **k: Rec(p0, al, E, w, chunk=WCH, mode=mode, **kw, **k)
    t0 = time.time(); ref = run(mk(), X); tref = time.time() - t0
    res[mode] = dict(oneswap_sec=tref)
    for path in paths:
        gtw = mk(ratios='twoswap', eval_path=path, tswc=TSWC, audit=AUD, audit_tol=ATOL); t0 = time.time(); got = run(gtw, X); tt = time.time() - t0
        gs = {k: v for k, v in gtw.stats().items() if k.startswith('n_fallback') or k.startswith('n_audit') or k == 'max_audit_err'}
        c = {k: cmp(got[k], ref[k]) for k in ('rate', 'dFN', 'EL', 'Eslot') + (('r',) if ref['r'] is not None else ())}
        c['lnB_re'] = cmp(got['lnB'].real, ref['lnB'].real); c['lnB_phase'] = cmp(np.exp(1j * got['lnB'].imag), np.exp(1j * ref['lnB'].imag))      # Im ln B mod 2 pi
        c['n_sign_diff'] = int((got['sign'] != ref['sign']).sum()) if ref['sign'] is not None else 0
        c['max_scale'] = max(v['scale'] for k_, v in c.items() if isinstance(v, dict) and 'scale' in v and k_ != 'Eslot'); c['sec'] = tt   # the E_L slot at tiny-|r1| endpoints (E_L(y) ~ 1/|r1|) is reported, not gated: it enters the rates as r1 f(y); c['guard'] = gs
        res[mode][path] = c
        print(mode, path, 'max_scale %.3e' % c['max_scale'], {k: '%.2e/%.2e' % (v['scale'], v['elem']) for k, v in c.items() if isinstance(v, dict) and 'scale' in v}, 'n_sign_diff', c['n_sign_diff'], 'guard', gs, 'sec %.1f (oneswap %.1f)' % (tt, tref), flush=True)
    if mode != 'P0':       # BROKEN: b,c swapped in the division (first path only)
        try:
            got = run(mk(ratios='twoswap', eval_path=paths[0], tswc=TSWC, broken='bc_swap', audit=0), X)   # the guard off: it would repair the broken division
            c = {k: cmp(got[k], ref[k]) for k in ('rate', 'dFN', 'EL', 'Eslot')}; c['max_scale'] = max(v['scale'] for v in c.values()); res[mode]['broken_bc_swap'] = c
            print(mode, 'BROKEN bc_swap max_scale %.3e' % c['max_scale'], {k: '%.2e' % v['scale'] for k, v in c.items() if isinstance(v, dict)}, flush=True)
        except FloatingPointError as e: res[mode]['broken_bc_swap'] = dict(raised=str(e)); print(mode, 'BROKEN bc_swap raised', e, flush=True)
tol = 1e-10
res['PASS'] = bool(all(res[m_][p]['max_scale'] <= tol and res[m_][p]['n_sign_diff'] == 0 for m_ in modes for p in paths) and
                   all((m_ == 'P0') or ('raised' in res[m_]['broken_bc_swap']) or res[m_]['broken_bc_swap']['max_scale'] > 1e-3 for m_ in modes))
json.dump(res, open(outj, 'w'), indent=1, default=float); print('TWOSWAP_KNOWN_CASE_A', 'PASS' if res['PASS'] else 'FAIL', 'wrote', outj)
