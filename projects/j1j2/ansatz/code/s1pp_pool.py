"""s1pp_pool.py: pool for the S1_PP fit (STORAGE_PROBLEM.md 'PAIR-PRODUCT SUM AT 8x8 ... ARM REGISTERED'): the R1' pair-product-sum fit (pool_fit.py arm pp8, via b2_prep.fit) needs, per row, x, K = 2 blocked
partners y_k and the label ln T at x AND at y_k (loss e_x^2 + sum_k wb_k (e_x - e_yk)^2).  S1's targets (runs/j1j2/r8x8_stage1/S1/targets) hold c1 at x only.  This file adds the partner part:
   ln T(z) = Re ln B_0(z) + c1(z),  c1(z) = ln|1 + alpha (E_L[g](z) - E)|,  g = sgn(M1)|B_0|  (s1_8x8_lib.inputs_from_lemma / c1_from_inputs: the SAME functions that made the S1 targets; B_0 = rb8_prod)
so a fit that returns e = 0 is exactly S1's target.  Partners: b2_prep.NeighboursM1 + partners_labels (unchanged R1 code): blocked = anti-aligned and s(x)s(y) > 0 under sgn(M1), q(y|x) ~ |H_xy||B_0(y)/B_0(x)|.
Rows = ALL S1 target rows (tail: pool_s2b decades -2..-9 chains 0/1/2; bulk: pool_x beta = 1 decades >= -1 as chain 0), ho flags and lnB from the targets; decades d = floor((2 lnB - med)/ln 10), med = the targets' med2lnB (pool_s2b's).
  python s1pp_pool.py shard OUTDIR SHARD NSHARDS [--limit N]     rows i with i % NSHARDS == SHARD (sorted) -> OUTDIR/part_SHARD.npz   (one GPU job per shard; ~(1 x neighbours + 2 x labels at y) lemma calls per row)
  python s1pp_pool.py merge OUTDIR NSHARDS [--decs lo hi]          parts -> OUTDIR/pool.npz (pool_fit format), pool_summary.json, pool.npz.sha256
  python s1pp_pool.py check OUTDIR                                 label check: lnT_x of the pool vs the S1 targets (lBre + c1), counts per decade
Cost: calls/s measured on an A40 for s1_targets.py: 606 (job 18324580); 4M calls for the full pool = 1.8 A40-h."""
import os, sys, json, time, argparse, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax
jax.config.update('jax_enable_x64', True)
import s1_8x8_lib as S
import b2_prep as B2
import pool_fit as PF
import pp2_lemma as PL

TARGETS = os.environ.get('S1PP_TARGETS', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/targets')
DECS = (-9, 5)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


class C1Labels:
    """labels_fn(words, orb) -> ln T = Re ln B_0 + c1 (one one_swap_ratios call per configuration).  cache = (x_words_array, lnT): returned (no call) when called with that very array."""

    def __init__(self, p, m1, alpha, E, chunk=256, cache=None):
        self.p, self.m1, self.alpha, self.E, self.chunk, self.cache = p, m1, alpha, E, int(chunk), cache; self.n_calls = 0; self.n_clip = 0

    def __call__(self, words, orb=None):
        if self.cache is not None and words is self.cache[0]: return self.cache[1]
        w = np.asarray(words, np.uint64); out = np.empty(len(w))
        for i in range(0, len(w), self.chunk):
            X = S.unpack_words(w[i:i + self.chunk]).astype(np.float64)
            lB, r = PL.one_swap_ratios(self.p, X, 'f64', walker_chunk=self.chunk, return_logB=True); lB = np.asarray(lB); r = np.asarray(r)
            lr, sg, nclip = S.inputs_from_lemma(X, lB, r, self.m1); D0 = S.D0_of(X); c1, EL, u = S.c1_from_inputs(lr, sg, D0, self.alpha, self.E)
            self.n_clip += int(nclip); out[i:i + len(X)] = lB.real + c1
        self.n_calls += len(w)
        assert np.all(np.isfinite(out)), 'non-finite label (u = 0 exactly?)'
        return out


def load_targets():
    meta = json.load(open(f'{TARGETS}/meta.json')); n = int(meta['n']); assert json.load(open(f'{TARGETS}/progress.json'))['done'] == n
    L = lambda k: np.load(f'{TARGETS}/{k}.npy', mmap_mode='r')
    return meta, n, L


def shard(out, k, ns, limit=0, log=lambda m: print(m, flush=True)):
    T0 = time.time(); os.makedirs(out, exist_ok=True); meta, n, L = load_targets()
    idx = np.arange(k, n, ns); idx = idx[:limit] if limit else idx
    words = np.asarray(L('words')[idx], np.uint64); lB = np.asarray(L('lBre')[idx], np.float64); c1 = np.asarray(L('c1')[idx], np.float64)
    ho = np.asarray(L('ho')[idx]); ch = np.asarray(L('chain')[idx]); src = np.asarray(L('src')[idx]); rp = np.asarray(L('pool_row')[idx])
    alpha, E, w = S.load_consts(); assert abs(alpha - meta['alpha']) < 1e-15 and abs(E - meta['E']) < 1e-12
    p = S.load_B0(); m1 = S.M1SignLocal(p, w); sgn = B2.M1Sign(sign_params=p, guide=p)
    lab = C1Labels(p, m1, alpha, E, cache=(words, lB + c1)); nb = B2.NeighboursM1(p, sgn); K = 2; seed = 1 * 100000 + k
    log(f'[s1pp shard {k}/{ns}] rows {len(idx)} devices {jax.devices()} K {K} seed {seed}')
    pl = B2.partners_labels(words, lB, nb, lab, K, np.random.default_rng(seed), log)
    np.savez(f'{out}/part_{k}.npz', idx=idx, x=words, lnB_x=lB, c1_x=c1, ho=ho, chain_t=ch, src=src, pool_row=rp, k=np.int64(k), ns=np.int64(ns), n_total=np.int64(n), **pl,
             n_label_calls=np.int64(lab.n_calls), n_clip=np.int64(lab.n_clip), sec=np.float64(time.time() - T0), code_sha256=np.asarray(sha(os.path.abspath(__file__))), final=np.int64(1))
    log(f'S1PP_SHARD DONE k={k} rows={len(idx)} label_calls_at_y={lab.n_calls} nblk0={int((pl["nblk"] == 0).sum())} clip={lab.n_clip} sec={time.time() - T0:.0f}')


def merge(out, ns, decs=DECS, partial=False, log=lambda m: print(m, flush=True)):
    meta, n, L = load_targets(); parts = [np.load(f'{out}/part_{k}.npz') for k in range(ns) if (not partial) or os.path.exists(f'{out}/part_{k}.npz')]
    for k, z in enumerate(parts): assert int(z['final']) == 1 and (partial or (int(z['k']) == k and int(z['ns']) == ns))
    idx = np.concatenate([z['idx'] for z in parts]); order = np.argsort(idx); assert partial or np.array_equal(idx[order], np.arange(n)), 'parts do not cover the targets exactly once'; n = len(idx)
    cat = lambda key: np.concatenate([z[key] for z in parts])[order]
    x, lBx, ho, chain = cat('x'), cat('lnB_x'), cat('ho').astype(bool), cat('chain_t').astype(np.int8); K = 2
    P = dict(x=x, x_orb=np.zeros(n, np.int64), chain=chain, betas=np.asarray(B2.BETAS), lnB_x=lBx, y=cat('y'), y_orb=np.zeros((n, K), np.int64), lnB_y=cat('lnB_y'), WB=cat('WB'), nblk=cat('nblk'),
             lnT_x=cat('lnT_x'), lnT_y=cat('lnT_y'), rho=cat('rho'), K=np.int64(K), seed=np.int64(1), t_idx=idx[order])
    # ROW WEIGHTS = S1's (lead 2026-11-30): target density |B_0|^2 |u| via s1_weights.fn_weights, the same W as S1's fit and gate (decade masses m_d ubar_d, tail/bulk joined).  One fit group: pool 'dec' = 0 for all rows, decs_rel = [0],
    # w_in = W_train (0 on held-out rows, sums to 1); the held-out sampler uses W_ho (s1pp_fit.py).  True decades kept in 'dec_true'.
    lnBt = np.asarray(L('lnB')[P['t_idx']], np.float64); c1 = np.asarray(L('c1')[P['t_idx']], np.float64); srcr = np.asarray(L('src')[P['t_idx']]); m_d = {int(k): v for k, v in meta['px_decade_counts'].items()}
    dec_true = S.decades_of(lnBt, chain, float(meta['med2lnB'])); full = len(idx) == meta['n']
    Wtr, info_tr = S.fn_weights(lnBt, chain, B2.BETAS, dec_true, c1, ~ho, srcr, m_d); Who, info_ho = S.fn_weights(lnBt, chain, B2.BETAS, dec_true, c1, ho, srcr, m_d)
    decs_rel = sorted(info_tr)[::-1]
    P.update(dec=np.zeros(n, np.int64), dec_true=dec_true, src=srcr, med2lnB=np.float64(meta['med2lnB']), ho=ho, w_in=Wtr, W_ho=Who, decs_rel=np.zeros(1, np.int64), Wbar=np.array([float(np.sum(Wtr * P['rho'].mean(1)))]),
             ess_json=np.asarray(json.dumps({str(d): v for d, v in info_tr.items()})))
    path = f'{out}/pool.npz'; np.savez(path, **P); summ = PF.pool_summary(P)
    summ['decs_rel'] = decs_rel; summ['weights'] = 'S1 fn_weights (|B_0|^2|u|), one group'; summ['kish_ess_train'] = float(1 / np.sum(Wtr ** 2)); summ['kish_ess_ho'] = float(1 / np.sum(Who ** 2)); summ['decade_shares_train'] = {str(d): v['share'] for d, v in info_tr.items()}
    summ.update(kind='S1_PP pool (c1-only target ln T = ln|B_0| + c1 at x and at the partners)', targets=TARGETS, targets_meta=meta, decs=decs_rel, pool_sha256=sha(path), code_sha256=sha(os.path.abspath(__file__)),
                b2_code_sha256=sha(os.path.join(HERE, 'b2_prep.py')), part_sha256={f'part_{k}': sha(f'{out}/part_{k}.npz') for k in range(ns) if os.path.exists(f'{out}/part_{k}.npz')}, label_calls_at_y=int(sum(int(z['n_label_calls']) for z in parts)),
                n_clip=int(sum(int(z['n_clip']) for z in parts)), unique_x=int(np.unique(x).size))
    PF.jdump(f'{out}/pool_summary.json', summ); open(path + '.sha256', 'w').write(summ['pool_sha256'] + '  pool.npz\n')
    log(f'S1PP_POOL DONE {path} S {n} decades {decs_rel[0]}..{decs_rel[-1]} sha {summ["pool_sha256"][:12]} no_blocked {summ["no_blocked"]} kish_ess_train {summ["kish_ess_train"]:.0f} ho {summ["kish_ess_ho"]:.0f}')
    return P, summ


def check(out, log=lambda m: print(m, flush=True)):
    meta, n, L = load_targets(); P = np.load(f'{out}/pool.npz'); s = json.load(open(f'{out}/pool_summary.json'))
    ti = P['t_idx']; dx = np.abs(P['lnT_x'] - (np.asarray(L('lBre')[ti]) + np.asarray(L('c1')[ti]))).max(); rho = P['rho'][P['nblk'] > 0]
    cy = P['lnT_y'] - P['lnB_y']; dt = P['dec_true']; ho = P['ho']; srcr = P['src']
    cnt = ' '.join(f'{d}:{int(((dt == d) & ~ho).sum())}/{int(((dt == d) & ho).sum())}' for d in sorted(set(dt.tolist()))[::-1])
    ok = bool(dx < 1e-12 and np.isfinite(P['lnT_y']).all() and np.isfinite(rho).all() and abs(P['w_in'].sum() - 1) < 1e-9 and abs(P['W_ho'].sum() - 1) < 1e-9 and np.all(P['w_in'][ho] == 0) and np.all(P['W_ho'][~ho] == 0))
    wf = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/fit_lin_s1/weights.npz'
    if len(ti) == meta['n'] and os.path.exists(wf):
        zw = np.load(wf); dw = max(float(np.abs(zw['Wtr'] - P['w_in']).max()), float(np.abs(zw['Who'] - P['W_ho']).max())); ok = ok and dw < 1e-15
    else: dw = float('nan')
    log(f'S1PP_POOL_CHECK {"PASS" if ok else "FAIL"} lnT_x_vs_targets_maxdiff={dx:.2e} W_vs_S1_weights_npz_maxdiff={dw:.1e} c1_y_min={cy[P["nblk"] > 0].min():.3f} c1_y_max={cy[P["nblk"] > 0].max():.3f} bulk_weight_share_train={float(P["w_in"][srcr == 1].sum()):.3f} sumW_train={P["w_in"].sum():.6f} sumW_ho={P["W_ho"].sum():.6f} decades train/heldout {cnt}')
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd')
    a1 = sp.add_parser('shard'); a1.add_argument('out'); a1.add_argument('k', type=int); a1.add_argument('ns', type=int); a1.add_argument('--limit', type=int, default=0)
    a2 = sp.add_parser('merge'); a2.add_argument('out'); a2.add_argument('ns', type=int); a2.add_argument('--decs', type=int, nargs=2, default=list(DECS)); a2.add_argument('--partial', action='store_true')
    a3 = sp.add_parser('check'); a3.add_argument('out')
    a = ap.parse_args()
    if a.cmd == 'shard': shard(a.out, a.k, a.ns, a.limit)
    elif a.cmd == 'merge': merge(a.out, a.ns, tuple(a.decs), a.partial)
    elif a.cmd == 'check': sys.exit(0 if check(a.out) else 1)
    else: ap.print_help()
