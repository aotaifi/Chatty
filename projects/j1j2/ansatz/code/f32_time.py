"""f32_time.py: seconds per walker of rows() (mode K) for the one-swap f64 path, the two-swap f64 path with its f64 guard (k 2, tol 1e-11), and the f32 two-swap pass without guard / with the f64 guard (k, tol).  Fallback fraction = walkers redone in f64 / walkers.
usage: f32_time.py X0.npy OUT.json [nwalk=64] [reps=3]   (walkers = the first nwalk rows of X0, real stage-1 starts; rows() on all nwalk at once as one GFMC refresh; one warm-up call each)"""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax, gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL
x0, outj = sys.argv[1], sys.argv[2]; nw = int(sys.argv[3]) if len(sys.argv) > 3 else 64; reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3
X = np.load(x0).astype(np.int8)[:nw]; al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8)
WCH = int(os.environ.get('TS_WCHUNK', 256)); TSWC = int(os.environ.get('TS_TSWC', 32))
res = dict(device=str(jax.devices()[0]), nwalk=nw, reps=reps, mode='K', tswc=TSWC, wchunk=WCH, rows={}, env=dict(tf32=os.environ.get('NVIDIA_TF32_OVERRIDE'), mm=os.environ.get('JAX_DEFAULT_MATMUL_PRECISION')))
cfg = [('oneswap_f64', dict()), ('twoswap_f64_k2_tol1e-11', dict(ratios='twoswap', eval_path='dedup', tswc=TSWC, audit=2, audit_tol=1e-11)), ('twoswap_f64_noguard', dict(ratios='twoswap', eval_path='dedup', tswc=TSWC, audit=0))]
for nm, k, t in (('f32_noguard', 0, 1e-6), ('f32_k2_tol1e-6', 2, 1e-6), ('f32_k4_tol1e-6', 4, 1e-6), ('f32_k2_tol1e-5', 2, 1e-5), ('f32_k2_tol1e-4', 2, 1e-4), ('f32_k2_tol1e-3', 2, 1e-3), ('f32_k4_tol1e-3', 4, 1e-3)):
    cfg.append((nm, dict(ratios='twoswap', eval_path='dedup', tswc=TSWC, audit=k, audit_tol=t, precision='f32')))
for nm, kw in cfg:
    g = G2.P1Guide(p0, al, E, w, chunk=WCH, mode='K', **kw); g.rows(X); ts = []; st0 = g.stats()
    for _ in range(reps):
        t0 = time.perf_counter(); g.rows(X); ts.append(time.perf_counter() - t0)
    st = g.stats(); d = {k_: st[k_] - st0[k_] for k_ in ('n_fallback_walkers', 'n_guarded', 'n_audit_evals', 'n_fb_x', 'n_fb_end', 'sec_guard', 'sec_fallback', 'sec_f32', 'sec_two')}
    r = dict(s_per_walker=float(np.median(ts)) / nw, runs=ts, **d, fallback_frac=d['n_fallback_walkers'] / d['n_guarded'] if d['n_guarded'] else (st['n_fallback_walkers'] - st0['n_fallback_walkers']) / (reps * nw))
    if nm == 'twoswap_f64_k2_tol1e-11': r['fallback_frac'] = d['n_fallback_walkers'] / (reps * nw)
    res['rows'][nm] = r; print(nm, 's/walker %.4f' % r['s_per_walker'], 'fallback %.3f' % r['fallback_frac'], {k_: round(v, 3) for k_, v in d.items()}, flush=True)
b = res['rows']['oneswap_f64']['s_per_walker']
for nm in res['rows']: res['rows'][nm]['speedup_vs_oneswap_f64'] = b / res['rows'][nm]['s_per_walker']
json.dump(res, open(outj, 'w'), indent=1); print('F32_TIME_DONE')
