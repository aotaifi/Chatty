"""ws8pb_build.py DAT OUT: PROPAGATOR BACKFLOW columns (item 95e) on the same psi_3 rows (needs ws8bf_build base.npz).  Writes DAT/pb_cols.npz (c2, c1, labels) and OUT/pb_known.json."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W, ppsum8lib as S, ws8pb_lib as P, ws8bf_build as BB
log = W.log; STEP = 1024


def main():
    DAT, OUT = sys.argv[1], sys.argv[2]
    z = np.load(BB.PSI); f = np.array(z['f']); q = np.load(f'{DAT}/base.npz'); w = q['w']; Pv = q['P']; O = q['O']; Fj = q['Fj']; n = len(w); c = float(z['c'])
    sp = P.specs(); cu, cf, lb, _ = sp; nc = len(cu); log(f'columns {nc}: plain u 0.5,1,2,4 then 20 features x u 1,2')
    kn = {}
    # ---- known cases on a few rows (dense reference, independent of the series kernel)
    rng = np.random.default_rng(95); ks = rng.choice(n, 6, replace=False); v, C2, C1, ns = P.prop_cols(f, w[ks], sp); fd = []; t0 = []
    for r_, k in enumerate(ks):
        code = int(w[k]); psi = v[r_] * 1.0
        for col in (1, 3, 4 + 3, 4 + 20 + 7):
            u = -np.log(cu[col]); ft = None if cf[col] < 0 else int(cf[col]); a0 = P.dense_amp(f, code, 0.0, u, ft); t0.append(abs(a0 / psi - 1))
            d = [(P.dense_amp(f, code, h, u, ft) + P.dense_amp(f, code, -h, u, ft) - 2 * a0) / h ** 2 / psi for h in (0.004, 0.002)]; rich = (4 * d[1] - d[0]) / 3
            d1 = (P.dense_amp(f, code, 0.0005, u, ft) - P.dense_amp(f, code, -0.0005, u, ft)) / 0.001 / psi
            fd.append(dict(row=int(k), col=int(col), fd_h004=float(d[0]), fd_h002=float(d[1]), richardson=float(rich), series=float(C2[r_, col]), rel_err_series_vs_richardson=float(abs(rich - C2[r_, col]) / abs(C2[r_, col])),
                           rel_halving_change=float(abs(d[1] - d[0]) / abs(d[1])), d1_fd=float(d1), d1_series=float(C1[r_, col])))
    kn['tau0_amp_over_psi_minus_1_max'] = float(max(t0)); kn['fd_checks'] = fd; kn['fd_step'] = [0.004, 0.002]; kn['fd_max_rel_err'] = float(max(x['rel_err_series_vs_richardson'] for x in fd))
    vb, C2b, C1b, _ = P.prop_cols(f, w[ks], sp, broken=1); kn['broken_weight_c2_rel_change_median'] = float(np.median(np.abs(C2b[:, :4] - C2[:, :4]) / np.abs(C2[:, :4])))
    log('KNOWN1 ' + json.dumps({k: v for k, v in kn.items() if k != 'fd_checks'}))
    json.dump(kn, open(f'{OUT}/pb_known.json', 'w'), indent=1)
    fn = f'{DAT}/pb_c2.npy'; pf = f'{DAT}/pb_progress'; done = int(open(pf).read()) if os.path.exists(pf) else 0
    mm2 = np.lib.format.open_memmap(fn, mode='r+' if os.path.exists(fn) else 'w+', dtype=np.float64, shape=(n, nc)); mm1 = np.lib.format.open_memmap(f'{DAT}/pb_c1.npy', mode='r+' if os.path.exists(fn) and done else 'w+', dtype=np.float64, shape=(n, nc))
    for a in range(done, n, STEP):
        t0_ = time.time(); v, C2, C1, ns = P.prop_cols(f, w[a:a + STEP], sp); assert np.allclose(v * c, Pv[a:a + STEP], rtol=1e-9)
        mm2[a:a + STEP] = C2; mm1[a:a + STEP] = C1; mm2.flush(); mm1.flush(); open(pf, 'w').write(str(min(n, a + STEP))); log(f'PROGRESS pb {min(n, a + STEP)}/{n} nsing {ns} {time.time() - t0_:.0f}s')
    # ---- known case 2: first derivative in tau lies in span{1, old tangent, Jastrow}; broken weights do not (8192-row subset, ridge 1e-10)
    sel = np.sort(rng.choice(n, 8192, replace=False)); A = np.concatenate([np.ones((len(sel), 1)), O[sel], Fj[sel]], 1); G = A.T @ A; sc = np.trace(G) / G.shape[0]; Gi = np.linalg.solve(G + 1e-10 * sc * np.eye(G.shape[0]), A.T)
    c1 = np.array(mm1[sel][:, :4]); vb, C2b, C1b, _ = P.prop_cols(f, w[sel], P.specs(us_plain=(1.0,), us_env=()), broken=1); c1b = C1b[:, :1]
    rel = lambda Y: [float(np.linalg.norm(Y[:, j] - A @ (Gi @ Y[:, j])) / np.linalg.norm(Y[:, j] - Y[:, j].mean())) for j in range(Y.shape[1])]
    kn['first_derivative_in_span'] = dict(n_rows=int(len(sel)), rel_residual_plain_u05_1_2_4=rel(c1), rel_residual_broken_weight_u1=rel(c1b))
    json.dump(kn, open(f'{OUT}/pb_known.json', 'w'), indent=1); log('KNOWN2 ' + json.dumps(kn['first_derivative_in_span']))
    np.savez(f'{DAT}/pb_meta.npz', labels=np.array([str(x) for x in lb])); log('PB BUILD DONE')


if __name__ == '__main__': main()
