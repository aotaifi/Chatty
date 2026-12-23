#!/usr/bin/env python3
"""prof_k5.py: efficiency-audit profile of the production K5 FN-GFMC walker (k5_chain.py -> s3_grade.py -> gfmc_aug8.run_chain, K5Guide 1024 images, 8x8).
  prof_k5.py micro OUT.json [--chunks 8,16,32,64,128] [--dmax 160] [--reps 3]
      core seconds per call for k5lib 't' (production), k5fast sym 't', and 'p0' (tables + one exchange only), at fixed dmax, on production walkers (k5/grade/t/ST_0 walkers.npy).
  prof_k5.py chain OUTDIR --blocks 4 [--sym] [--bucket]
      the production chain (cfg_T.json, X0_pair_0, seed 3101, M 256, dtau 0.1) for a few blocks through the unchanged s3_grade/run_chain, with the per-call log
      (rows, padded rows, dmax, seconds) -> OUTDIR/calls.json; E_mix per block in OUTDIR/blocks.jsonl (repr floats) for the fixed-seed comparison."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'k5'))
R0 = os.environ.get('AUDIT_R0', '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/')     # data root (Paderborn: a copy with the same layout)


def cfg():
    c = json.load(open(R0 + 'k5/inputs/cfg_T.json')); c['f_npz'] = c['f_npz'].replace('/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/', R0); return c


def micro(a):
    import k5fast as KF, k5lib as K5
    from k4lib import jax, jnp
    c = cfg(); f = np.array(np.load(c['f_npz'])['f'], float)
    W = np.load(R0 + 'k5/grade/t/ST_0/walkers.npy', mmap_mode='r'); X = np.asarray(W[100:110]).reshape(-1, 64).astype(np.float64)
    g = KF.K5Fast(f, 8, 'full', c['b1'], c['b2'], c['E1'], c['E2'], mode='t', gc=8)
    out = dict(device=str(jax.devices()[0]), dmax=a.dmax, chunks={}, nant_mean=float(np.mean(np.sum(X[:, g.BI] != X[:, g.BJ], 1))))
    fj = g.f
    variants = dict(t_orig=lambda: K5._make_core5(g.lat, g.n, a.dmax, 8, 't'), t_sym=lambda: KF._make_core5_sym(g.lat, g.n, a.dmax, 8), p0=lambda: K5._make_core5(g.lat, g.n, a.dmax, 8, 'p0'))
    if a.gc32: variants['t_orig_gc32'] = lambda: K5._make_core5(g.lat, g.n, a.dmax, 32, 't'); variants['t_sym_gc32'] = lambda: KF._make_core5_sym(g.lat, g.n, a.dmax, 32)
    for name, mk in variants.items():
        core = mk()
        for ch in [int(s) for s in a.chunks.split(',')]:
            xb = jnp.asarray(X[:ch]); t0 = time.perf_counter(); r = core(fj, xb); jax.block_until_ready(r[4]); tc = time.perf_counter() - t0
            ts = []
            for _ in range(a.reps):
                t0 = time.perf_counter(); r = core(fj, xb); jax.block_until_ready(r[4]); ts.append(time.perf_counter() - t0)
            out['chunks'].setdefault(name, {})[ch] = dict(first_s=tc, s=float(np.median(ts)), ms_per_row=1e3 * float(np.median(ts)) / ch)
            print(name, ch, out['chunks'][name][ch], flush=True)
            json.dump(out, open(a.out, 'w'), indent=1)
    try: out['mem'] = {k: v for k, v in (jax.devices()[0].memory_stats() or {}).items() if 'peak' in k}
    except Exception: pass
    json.dump(out, open(a.out, 'w'), indent=1)


def chain(a):
    c = cfg()
    os.environ.update(K5_B1=repr(c['b1']), K5_B2=repr(c['b2']), K5_E1=repr(c['E1']), K5_E2=repr(c['E2']), K5_F=c['f_npz'], K5_ARM='audit')
    import k5_chain as KC          # sets up sys.path exactly as production, patches s3_lib.make_guide
    import k5fast as KF
    G, L = KC.G, KC.L
    box = {}
    def make_guide(kind, base, wchunk=64, **kw):
        f = np.array(np.load(os.environ['K5_F'])['f'], float)
        g = KF.K5Fast(f, 8, 'full', b1=c['b1'], b2=c['b2'], E1=c['E1'], E2=c['E2'], mode='t', wchunk=wchunk, gc=8, sym=a.sym, bucket=a.bucket, log=True)
        box['g'] = g
        return g, dict(kind='K5_t_audit', **base.info(), sym=a.sym, bucket=a.bucket)
    L.make_guide = make_guide
    K4I = R0 + 'k4/inputs/'; X0 = R0 + 'r4/grade_seed/inputs/X0_pair_0.npy'
    t0 = time.perf_counter()
    G.main([a.outdir, '--kind', 'P0', '--params', K4I + 'psi3_params.npz', '--consts', K4I + 'consts_k4.json', '--X0', X0, '--M', str(a.M), '--blocks', str(a.blocks), '--burn', '0', '--seed', '3101', '--wchunk', '64'])
    g = box['g']; calls = np.array(g.calls)
    json.dump(dict(wall=time.perf_counter() - t0, stats=g.stats(), calls=calls.tolist()), open(os.path.join(a.outdir, 'calls.json'), 'w'))
    print('CALLS rows', int(calls[:, 0].sum()), 'padded', int(calls[:, 1].sum()), 'core_s', float(calls[:, 3].sum()), 'dmax', np.unique(calls[:, 2], return_counts=True), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd')
    m = sp.add_parser('micro'); m.add_argument('out'); m.add_argument('--chunks', default='8,16,32,64,128'); m.add_argument('--dmax', type=int, default=160); m.add_argument('--reps', type=int, default=3); m.add_argument('--gc32', action='store_true')
    c_ = sp.add_parser('chain'); c_.add_argument('outdir'); c_.add_argument('--blocks', type=int, default=4); c_.add_argument('--sym', action='store_true'); c_.add_argument('--bucket', action='store_true'); c_.add_argument('--M', type=int, default=256)
    a = ap.parse_args()
    micro(a) if a.cmd == 'micro' else chain(a)
