"""f32_check.py: KNOWN CASE A for P1Guide(ratios='twoswap', precision='f32') + f64 guard (8x8 stage 1).
usage: f32_check.py POOL_NPZ NCONF THETA OUTJSON VARIANTS [MODES]
  VARIANTS: comma list  name:k:tol[:sel]   (k = guard endpoints per walker, 0 = guard off; tol relative; sel target|maxr1|random, default target), e.g. noguard:0:1e-6,k2:2:1e-6,k4:4:1e-6,k2_t3:2:1e-3
  MODES (default K,E1,E1n,EJ0,EJ4,EJ13,EB0,EB4,EB13,S1).
NCONF pool configurations (beta = 1, seed 7, as twoswap_check.py), rows() on batches of TS_ROWBATCH walkers.  REFERENCE = the default one-swap path (f64 lemma at x and every endpoint, 1 + n_anti evaluations) computed ONCE per batch and shared by all modes
(the f64 tails see the same (ln B, R) as in the default path; checked against the unshared default rows() for mode K on the first batch: 'ref_consistency').  The f32 two-swap pass + guard of each variant is also computed once per batch and shared by the modes
(the lemma output and the guard do not depend on the mode).  Metrics = ANALYSIS_BRIEF.md: rate (row-relative), d_FN, E_L (relative), ln B (Re relative, Im absolute mod 2 pi), signs; plus the older 'scale'."""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL
pool, nconf, theta, outj, vspec = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
modes = (sys.argv[6] if len(sys.argv) > 6 else 'K,E1,E1n,EJ0,EJ4,EJ13,EB0,EB4,EB13,S1').split(',')
variants = []
for v in vspec.split(','):
    f = v.split(':'); variants.append(dict(name=f[0], k=int(f[1]), tol=float(f[2]), sel=f[3] if len(f) > 3 else 'target'))
unpack = lambda w: (((np.asarray(w, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
z = np.load(pool); m = z['beta'] == 1.0; Xall = unpack(z['words'][m]); rng = np.random.default_rng(7)
X = Xall[np.sort(rng.choice(len(Xall), nconf, replace=False))]
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8)
WCH = int(os.environ.get('TS_WCHUNK', 256)); TSWC = int(os.environ.get('TS_TSWC', 32)); RB = int(os.environ.get('TS_ROWBATCH', 100))


class Sh(G2.P1Guide):
    """P1Guide whose lemma output is shared: refpre (one-swap f64 (ln B, R) of [x; y_b]) when ratios = oneswap; the _two_pre result cached per batch (cache dict, key bkey) when twoswap."""
    refpre = None; cache = None; bkey = None
    def amp(self, Z, pre=None):
        if pre is None and self.refpre is not None: pre = self.refpre
        l, E = super().amp(Z, pre); self.stash.append(dict(l=l, s=None if self._s is None else np.array(self._s), r=None if self.s1 is None else np.array(self._r))); return l, E
    def _two_pre(self, s, anti, wi, bi, Y):
        if self.cache is not None:
            if self.bkey not in self.cache: self.cache[self.bkey] = super()._two_pre(s, anti, wi, bi, Y)
            return self.cache[self.bkey]
        return super()._two_pre(s, anti, wi, bi, Y)


def mk(mode, **k):
    kw = {}
    if mode == 'S1':
        import s1_8x8_lib as S1L; kw = dict(s1=S1L.S1Copy(theta, chunk=int(os.environ.get('TS_S1CHUNK', 2048)), params=p0, consts=G8.M1CONSTS), s1_consts=G8.M1CONSTS)
    if mode == 'E1n': kw['noise'] = 0.14
    g = Sh(p0, al, E, w, chunk=WCH, mode=mode, **kw, **k); g.stash = []; return g


def rows(g, s_batch):
    r, d = g.rows(s_batch); st = g.stash[-1]; g.stash.clear(); return r, d, st


refg = {md: mk(md) for md in modes}
gv = {}
caches = {v['name']: {} for v in variants}
for v in variants:
    gv[v['name']] = {md: mk(md, ratios='twoswap', eval_path='dedup', tswc=TSWC, audit=v['k'], audit_tol=v['tol'], precision='f32', guard_sel=v['sel']) for md in modes}
    for md in modes: gv[v['name']][md].cache = caches[v['name']]
acc = {(md, 'ref'): dict(rate=[], dFN=[], l=[], s=[], r=[]) for md in modes}
for v in variants:
    for md in modes: acc[(md, v['name'])] = dict(rate=[], dFN=[], l=[], s=[], r=[])
sec = {v['name']: 0.0 for v in variants}; sec['ref'] = 0.0; consist = None
nb = (len(X) + RB - 1) // RB
for ib in range(nb):
    xb = X[ib * RB:(ib + 1) * RB]; s = xb.astype(np.float64); B = len(xb)
    anti = xb[:, refg[modes[0]].BI] != xb[:, refg[modes[0]].BJ]; wi, bi = np.nonzero(anti); Y = s[wi].copy(); q = np.arange(len(wi)); Y[q, refg[modes[0]].BI[bi]] = s[wi, refg[modes[0]].BJ[bi]]; Y[q, refg[modes[0]].BJ[bi]] = s[wi, refg[modes[0]].BI[bi]]
    Z = np.concatenate([s, Y]); pad = (-len(Z)) % WCH; Zp = np.concatenate([Z, np.repeat(Z[:1], pad, 0)]) if pad else Z
    t0 = time.time(); L_, R_, _ = refg[modes[0]]._chunks(Zp, refg[modes[0]]._lem, 3); pre = (L_[:len(Z)], R_[:len(Z)]); sec['ref'] += time.time() - t0
    for md in modes:
        refg[md].refpre = pre; r, d, st = rows(refg[md], xb)
        a = acc[(md, 'ref')]; a['rate'].append(r); a['dFN'].append(d); a['l'].append(st['l']); a['s'].append(st['s']); a['r'].append(st['r'])
        if ib == 0 and md == 'K':          # the shared reference against the unshared default rows() (its own one-swap lemma + tails in one jit)
            gd = mk('K'); rd_, dd_, std_ = rows(gd, xb); consist = dict(rate=float(np.max(np.abs(rd_ - r)) / np.max(np.abs(rd_))), dFN=float(np.max(np.abs(dd_ - d) / np.abs(dd_))), lnB=float(np.max(np.abs(std_['l'] - st['l']))), n_sign_diff=int((std_['s'] != st['s']).sum()) if std_['s'] is not None else 0)
            print('ref_consistency (shared reference vs default rows(), batch 0, K):', consist, flush=True)
    for v in variants:
        for md in modes:
            g = gv[v['name']][md]; g.bkey = ib; t0 = time.time(); r, d, st = rows(g, xb)
            if md == modes[0]: sec[v['name']] += time.time() - t0
            a = acc[(md, v['name'])]; a['rate'].append(r); a['dFN'].append(d); a['l'].append(st['l']); a['s'].append(st['s']); a['r'].append(st['r'])
    print('batch', ib + 1, '/', nb, 'done', {k: round(v_, 1) for k, v_ in sec.items()}, flush=True)


def cat(a, k): return np.concatenate(a[k]) if a[k][0] is not None else None


def metrics(t, ref):
    rate, rr = cat(t, 'rate'), cat(ref, 'rate'); dF, dFr = cat(t, 'dFN'), cat(ref, 'dFN')
    EL, ELr = dF - rate.sum(1), dFr - rr.sum(1); l, lr = cat(t, 'l'), cat(ref, 'l')
    mx = np.abs(rr).max(1); dd = np.abs(rate - rr).max(1); okrow = mx > 0
    out = dict(rate_row_rel=float((dd[okrow] / mx[okrow]).max()) if okrow.any() else 0.0, n_zero_ref_nonzero_test=int((~okrow & (np.abs(rate).max(1) > 0)).sum()),
               rate_scale=float(np.abs(rate - rr).max() / np.abs(rr).max()), dFN_rel=float((np.abs(dF - dFr) / np.abs(dFr)).max()), EL_rel=float((np.abs(EL - ELr) / np.abs(ELr)).max()),
               lnB_re_rel=float((np.abs(l.real - lr.real) / np.abs(lr.real)).max()), lnB_im_abs=float(np.abs(np.angle(np.exp(1j * (l.imag - lr.imag)))).max()),
               n_sign_diff=int((cat(t, 's') != cat(ref, 's')).sum()) if cat(ref, 's') is not None else 0, n_pattern_diff=int(((rate > 0) != (rr > 0)).sum()))   # sign of every guide ratio rr < 0 <=> rate > 0 (mode K stores no sign array: its sign differences show here)
    if cat(ref, 'r') is not None: out['S1_r_abs'] = float(np.abs(cat(t, 'r') - cat(ref, 'r')).max())
    out['n_sign_total'] = out['n_sign_diff'] + out['n_pattern_diff']
    out['max_bar'] = max(out[k] for k in ('rate_row_rel', 'dFN_rel', 'EL_rel', 'lnB_re_rel', 'lnB_im_abs')); return out


res = dict(pool=pool, n=int(nconf), theta=theta, rowbatch=RB, tswc=TSWC, wchunk=WCH, variants=variants, modes=modes, ref_consistency=consist, sec=sec)
res['guard'] = {}
for v in variants:
    nm = v['name']; res['guard'][nm] = gv[nm][modes[0]].stats()
    res[nm] = {md: metrics(acc[(md, nm)], acc[(md, 'ref')]) for md in modes}
    mxk = {k: max(res[nm][md][k] for md in modes) for k in ('rate_row_rel', 'dFN_rel', 'EL_rel', 'lnB_re_rel', 'lnB_im_abs', 'max_bar')}; ns = sum(res[nm][md]['n_sign_total'] for md in modes)
    gs = res['guard'][nm]; fb = gs['n_fallback_walkers'] / max(gs['n_guarded'], 1)
    res[nm]['_summary'] = dict(max_over_modes=mxk, n_sign_diff_total=ns, fallback_frac=fb, n_fb_x=gs['n_fb_x'], n_fb_end=gs['n_fb_end'], sec_pass=sec[nm])
    print('VARIANT', nm, 'k', v['k'], 'tol', v['tol'], 'sel', v['sel'], 'max over modes', {k: '%.2e' % x for k, x in mxk.items()}, 'n_sign_diff', ns, 'fallback_frac %.3f' % fb, 'fb_x', gs['n_fb_x'], 'fb_end', gs['n_fb_end'], 'sec %.1f' % sec[nm], flush=True)
    for md in modes: print('   ', md, {k: ('%.2e' % x if isinstance(x, float) else x) for k, x in res[nm][md].items()}, flush=True)
json.dump(res, open(outj, 'w'), indent=1, default=float); print('F32_CHECK_DONE wrote', outj)
