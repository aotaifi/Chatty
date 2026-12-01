"""twoswap_time.py: timing of the endpoint amplitudes of one rows() call: one-swap path (1 + n_anti lemma evaluations per walker) vs the two-swap paths (old/pack/dedup, walker chunk tswc).
usage: twoswap_time.py X0.npy OUT.json [nwalk=64] [reps=3] [mode=K]    walkers = the first nwalk rows of X0 (real stage-1 starts), rows() on all nwalk at once (as one GFMC refresh).
Also: pure lemma timings per walker: one_swap_ratios (t1) and two_swap_ratios per path (t2), t2/t1 (the sign lead's unit, job 18230995)."""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax, gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL
x0, outj = sys.argv[1], sys.argv[2]; nw = int(sys.argv[3]) if len(sys.argv) > 3 else 64; reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3; mode = sys.argv[5] if len(sys.argv) > 5 else 'K'
X = np.load(x0).astype(np.int8)[:nw]; al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8)
res = dict(device=str(jax.devices()[0]), nwalk=nw, reps=reps, mode=mode, n_anti_mean=float((X[:, G2.PL.lattice(8, 'none').BI] != X[:, G2.PL.lattice(8, 'none').BJ]).sum(1).mean()))
def timed(f):
    f(); ts = []
    for _ in range(reps): t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), ts
pc = p0.cast('f64')
def ones(): jax.block_until_ready(PL.one_swap_ratios(p0, X.astype(np.float64), 'f64', walker_chunk=256))
t1, _ = timed(ones); res['lemma_oneswap_s_per_walker'] = t1 / nw; print('lemma one-swap s/walker', t1 / nw, flush=True)
res['lemma_twoswap'] = {}
for path, c in (('old', 32), ('pack', 32), ('pack', 64), ('dedup', 32), ('dedup', 64)):
    def two():
        d = PL.two_swap_ratios(p0, X.astype(np.float64), 'f64', walker_chunk=c, eval_path=path); jax.block_until_ready(d['r2'])
    t2, ts = timed(two); res['lemma_twoswap'][f'{path}_{c}'] = dict(s_per_walker=t2 / nw, ratio_t2_t1=t2 / t1, runs=ts); print('lemma two-swap', path, c, 's/walker', t2 / nw, 't2/t1', t2 / t1, flush=True)
kw = dict(mode=mode)
g1 = G2.P1Guide(p0, al, E, w, chunk=256, **kw)
tg1, ts = timed(lambda: g1.rows(X)); res['rows'] = {'oneswap': dict(s_per_walker=tg1 / nw, runs=ts)}; print('rows one-swap s/walker', tg1 / nw, flush=True)
for path, c in (('old', 32), ('pack', 32), ('pack', 64), ('dedup', 32), ('dedup', 64)):
    g2 = G2.P1Guide(p0, al, E, w, chunk=256, ratios='twoswap', eval_path=path, tswc=c, **kw)
    tg2, ts = timed(lambda: g2.rows(X)); res['rows'][f'twoswap_{path}_{c}'] = dict(s_per_walker=tg2 / nw, speedup_vs_oneswap=tg1 / tg2, runs=ts, sec_two_per_walker=g2.sec_two / max(g2.n_two_walkers, 1))
    print('rows two-swap', path, c, 's/walker', tg2 / nw, 'speedup', tg1 / tg2, flush=True)
g3 = G2.P1Guide(p0, al, E, w, chunk=256, ratios='twoswap', eval_path='dedup', tswc=32, audit=0, **kw); tg3, ts = timed(lambda: g3.rows(X)); res['rows']['noguard_dedup_32'] = dict(s_per_walker=tg3 / nw, speedup_vs_oneswap=tg1 / tg3, runs=ts); print('rows two-swap dedup 32 guard off s/walker', tg3 / nw, flush=True)
res['guard_stats_last'] = {k: v for k, v in g2.stats().items() if k.startswith('n_fallback') or k.startswith('n_audit') or k == 'max_audit_err'}
best = min((k for k in res['rows'] if k.startswith('twoswap_')), key=lambda k: res['rows'][k]['s_per_walker']); res['best'] = best; res['best_path'], res['best_tswc'] = best.split('_')[1], int(best.split('_')[2])
json.dump(res, open(outj, 'w'), indent=1); print('TWOSWAP_TIME_DONE best', best, 'speedup', res['rows'][best]['speedup_vs_oneswap'], flush=True)
