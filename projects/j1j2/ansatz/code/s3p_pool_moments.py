#!/usr/bin/env python3
"""s3p_pool_moments.py: the vmc_moments.py estimator (p = 0 and p = 1 Lanczos moments of the real guide v = Re[w psi]; alpha_1, E, var, Ritz E_1) evaluated on the beta = 1 (Born) rows of a
pool instead of on its own Metropolis chains.  CPU only.  Code of vmc_moments.py is imported unchanged (config_quantities, analyse, series): nothing re-implemented but the row feeding.

  task    s3p_pool_moments.py task  --raw POOL_RAW/out_T.npz --params P.npz --w RE IM --out OUT/mom_T.npz [--stride 1] [--nmax N] [--flip]
          rows of beta == 1 of one pool task (sampled ~ |psi|^2), every stride-th one; per row vt, h1, h2 (vmc_moments.config_quantities; 1 + n_anti evaluations per row),
          plus chain, tblock and a check that Re ln psi at x equals the pool's lnB (max abs diff, must be < 1e-5).
  combine s3p_pool_moments.py combine --dir OUT --out R.json [--G 16] [--w_json F] [--consts F]
          two halves of the chains (global chain id below / at or above the median) = two 'seeds'; per half and pooled: E, var, alpha, E1_ritz, jackknife (over chain groups) errors
          (vmc_moments.analyse), check_h2 = <h1'^2>/<vt h2'> (must be 1 within its error), the quotable gate on the per-time-block E0 series of the two halves.
Writes the constants file next to R.json ( alpha, E (energy of v), w, source) when --consts is given.
"""
import sys, os, json, argparse, glob, time
import numpy as np
CODE = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/gfmc_fn_lattice'
sys.path.insert(0, CODE)


def unpack(words):
    w = np.asarray(words, np.uint64)
    return (((w[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.float64) * 2 - 1)


def task(a):
    os.chdir(CODE)
    import vmc_moments as V
    from rbmpp_lib import Lattice
    z = np.load(a.params); lat = Lattice(8, 0.5, 'translations')
    sm = V.Sampler({k: z[k] for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}, lat, bool(z['rbm']), 256)
    r = np.load(a.raw); m = np.nonzero(r['beta'] == 1.0)[0][::a.stride]
    if a.nmax: m = m[:a.nmax]
    X = unpack(r['words'][m]); chain = r['chain'][m]; tb = r['tblock'][m]; lnB = r['lnB'][m]
    if a.flip:   # BROKEN version: E_L = D + O fed to the estimator as D - O = 2D - E_L (every evaluation, at x and at the neighbours y)
        ax, ay = sm.at_x, sm.at_y
        sm.at_x = lambda Xs: (lambda r: (2 * sm.diag(Xs) - r[0], r[1], r[2]))(ax(Xs)); sm.at_y = lambda Ys: (lambda r: (2 * sm.diag(Ys) - r[0], r[1]))(ay(Ys))
    w = complex(a.w[0], a.w[1]); t0 = time.time()
    E, l, rP = sm.at_x(X[:256]); lndev = float(np.max(np.abs(l.real - lnB[:256])))
    assert lndev < 1e-5, f'Re ln psi differs from pool lnB by {lndev}: site/bit convention or params mismatch'
    print(f'PROGRESS lnB check ok (max diff {lndev:.2e}) after {time.time() - t0:.0f}s, n_rows {len(X)}', flush=True)
    vt, h1, h2, dev = [], [], [], 0.0
    for i in range(0, len(X), 256):
        a_, b_, c_, d_ = V.config_quantities(sm, X[i:i + 256], w); vt.append(a_); h1.append(b_); h2.append(c_); dev = max(dev, d_)
        print(f'PROGRESS {i + 256}/{len(X)} {time.time() - t0:.0f}s', flush=True)
    vt = np.concatenate(vt); h1 = np.concatenate(h1); h2 = np.concatenate(h2)
    diag = sm.diag(X)
    np.savez(a.out, vt=vt, h1=h1, h2=h2, diag=diag, chain=chain, tblock=tb, lndev=lndev, fastupdate_dev=dev, sec=time.time() - t0, n=len(X), stride=a.stride)
    print('S3P_POOL_MOMENTS_TASK DONE', len(X), 'rows', f'{time.time() - t0:.0f}s', 'lndev', lndev, 'fast-update dev', dev)


def combine(a):
    import vmc_moments as V
    sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools'); import quotable as Q
    fs = sorted(glob.glob(f'{a.dir}/mom_*.npz'), key=lambda f: int(f.split('_')[-1].split('.')[0]))
    D = [np.load(f) for f in fs]; N = 64
    vt = np.concatenate([d['vt'] for d in D]); h1 = np.concatenate([d['h1'] for d in D]); h2 = np.concatenate([d['h2'] for d in D]); dg = np.concatenate([d['diag'] for d in D])
    ch = np.concatenate([d['chain'] for d in D]); tb = np.concatenate([d['tblock'] for d in D]); lndev = max(float(d['lndev']) for d in D); fdev = max(float(d['fastupdate_dev']) for d in D)
    w = complex(*json.load(open(a.w_json))['w']) if a.w_json else None
    E_ref = (vt * h1).sum() / (vt * vt).sum()
    h1s = h1 - E_ref * vt; h2s = h2 - 2 * E_ref * h1 + E_ref ** 2 * vt
    q = np.stack([vt * vt, vt * h1s, h1s * h1s, h1s * h2s, h2s * h2s, vt * h2s], 1)
    med = np.median(np.unique(ch)); out = dict(n_rows=int(len(vt)), n_tasks=len(fs), lndev_max=lndev, fastupdate_dev_max=fdev, E_ref=float(E_ref)); series = {}; sums_by = {}
    for nm, m in (('half1', ch < med), ('half2', ch >= med), ('pooled', np.ones(len(ch), bool))):
        cu = np.unique(ch[m]); T = int(tb.max()) + 1; G = a.G
        sums = np.zeros((T, G, 6)); gi = np.searchsorted(cu, ch[m]) % G
        np.add.at(sums, (tb[m], gi), q[m])
        res = V.analyse(sums, E_ref, N, 1, 1); out[nm] = dict(n=int(m.sum()), E_site=res['per_site']['E'], var_site=res['per_site']['var'], alpha=res['alpha'], E1_site=res['per_site']['E1'], var1_site=res['per_site']['var1'],
                                                            mu3=res['mu3'], mu4=res['mu4'], check_h2=res['check_h2'], E_ritz_site=float(res['E1']['value'] / N))
        sums_by[nm] = sums
    for nm in ('half1', 'half2'):
        s = sums_by[nm].sum(1); series[nm] = np.array([E_ref / N + t[1] / t[0] / N for t in s])
    rc, lines = Q.check_series('E of v (p=0) per site, two halves of the chains', [series['half1'], series['half2']], names=['half1', 'half2'])
    out['quotable_rc'] = rc; out['quotable_verdict'] = lines[0]; print(lines[0])
    P = out['pooled']; out['alpha_halves_agree_z'] = float((out['half1']['alpha']['value'] - out['half2']['alpha']['value']) / np.hypot(out['half1']['alpha']['err'], out['half2']['alpha']['err']))
    json.dump(out, open(a.out, 'w'), indent=1, default=float)
    print(f'pooled: E/N {P["E_site"]["value"]:.6f} +- {P["E_site"]["err"]:.1e}  var/N {P["var_site"]["value"]:.4e} +- {P["var_site"]["err"]:.1e}  alpha {P["alpha"]["value"]:.5f} +- {P["alpha"]["err"]:.1e}  E1_ritz/N {P["E_ritz_site"]:.6f}  check_h2 {P["check_h2"]["s2_over_s2b"]:.4f} +- {P["check_h2"]["err"]:.4f}')
    if a.consts:
        json.dump(dict(alpha=P['alpha']['value'], alpha_err=P['alpha']['err'], E=P['E_site']['value'] * N, E_err=P['E_site']['err'] * N, E1_ritz=P['E_ritz_site'] * N, var=P['var_site']['value'] * N, w=list(json.load(open(a.w_json))['w']) if a.w_json else None,
                       source=os.path.abspath(a.out), quotable=lines[0], note='alpha_1, E (energy of v = Re[w psi]), Ritz E1 and var from the pool beta=1 rows with the vmc_moments estimator (s3p_pool_moments.py); w from stage A'), open(a.consts, 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd')
    t = sub.add_parser('task'); t.add_argument('--raw', required=True); t.add_argument('--params', required=True); t.add_argument('--w', type=float, nargs=2, required=True); t.add_argument('--out', required=True)
    t.add_argument('--stride', type=int, default=1); t.add_argument('--nmax', type=int, default=0); t.add_argument('--flip', action='store_true')
    c = sub.add_parser('combine'); c.add_argument('--dir', required=True); c.add_argument('--out', required=True); c.add_argument('--G', type=int, default=16)
    c.add_argument('--w_json', default=None); c.add_argument('--consts', default=None)
    a = ap.parse_args(); task(a) if a.cmd == 'task' else combine(a)

