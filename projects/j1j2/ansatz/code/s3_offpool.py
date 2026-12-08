"""s3_offpool.py OUTDIR --consts B0_CONSTS [--params B0] [--thetas_prev t2,..,t_{k-1}] --theta_k t_k.npy --consts_k CK.json --walkers W1.npy[,W2.npy,...] --pool_d d_all.npy [--n_el 4096] [--n_d 65536]
Off-pool check BEFORE any grade of psi_k = psi_{k-1} (1 + d_k) (STORAGE poor-start block; AMENDMENT 5: on |d_k|).
  walkers: saved walker configurations of psi_{k-1}'s grade (s3_grade.py walkers.npy, (blocks, M, 64) int8, or any (n, 64) array); post-burn blocks only if --burn given.
  (1) |d_k| on up to n_d walker configs (B_0 one-swap lemma at x, the d-net inputs) vs the pool: q9999 = 99.99% quantile of |d_k| over the pool rows (fit d_all.npy, unweighted).
  (2) E_L[psi_k] on n_el walker configs (two-swap pass, as the grader), sigma_EL = standard deviation of E_L[psi_{k-1}] over the SAME configs, E = E_k of consts_k.
  STOP if any walker |d_k| > 3 q9999, or any |E_L[psi_k] - E_k| > 50 sigma_EL.  Also printed: walker max|d_k|, walker q9999, the number of configs over each line, t_k < 0 share on walkers.
Last lines: 'OFFPOOL PASS|STOP ...', 'COST stage offpool ...'.  OUTDIR/offpool.json."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--params', default='/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz'); ap.add_argument('--consts', required=True)
ap.add_argument('--thetas_prev', default=''); ap.add_argument('--theta_k', required=True); ap.add_argument('--consts_k', required=True); ap.add_argument('--walkers', required=True); ap.add_argument('--burn', type=int, default=0)
ap.add_argument('--pool_d', required=True); ap.add_argument('--n_el', type=int, default=4096); ap.add_argument('--n_d', type=int, default=65536); ap.add_argument('--seed', type=int, default=3)
ap.add_argument('--d_factor', type=float, default=3.0);
ap.add_argument('--broken', default='none', choices=['none', 'notin', 'range'], help='TEST ONLY broken d: notin = d + c 1[x not in pool keys]; range = d + c max(0, |lr|_max(x) - pool max |lr|_max), zero on pool rows. Applied to the d check only.')
ap.add_argument('--broken_c', type=float, default=0.0, help='c in absolute units of d (notin) or per unit of |lr| excess (range)'); ap.add_argument('--broken_c_x_line', type=float, default=0.0, help='notin: c = this x d_line; range: c such that the largest walker excess gives this x d_line')
ap.add_argument('--pool_dir', default='', help='pool targets dir (words.npy, lr.npy) for the broken versions'); ap.add_argument('--skip_el', action='store_true', help='skip the E_L check (broken versions test the d line only)'); ap.add_argument('--keep_all_d', action='store_true'); ap.add_argument('--walkers_swaps', type=int, default=0, help='TEST ONLY: apply this many random up/down site exchanges to every walker row (known cases: the X0 walkers are rows of the pool, so nothing is off-pool until they are moved)')
ap.add_argument('--el_sigmas', type=float, default=50.0); ap.add_argument('--chunk', type=int, default=256)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); T_WALL = time.time()
import s3_lib as L
base = L.Base(a.params, a.consts); prev = [t for t in a.thetas_prev.split(',') if t]; ck = json.load(open(a.consts_k)); Ek = float(ck['E'])
Ws = []
for f in a.walkers.split(','):
    w = np.load(f, mmap_mode='r'); w = np.asarray(w[a.burn:]).reshape(-1, w.shape[-1]) if w.ndim == 3 else np.asarray(w); Ws.append(w)
Xall = np.concatenate(Ws).astype(np.int8); rng = np.random.default_rng(a.seed)
for _ in range(a.walkers_swaps):                                  # Sz-conserving: exchange one random up and one random down spin per row
    iu = np.argmax(np.where(Xall > 0, rng.random(Xall.shape), -1.0), 1); idn = np.argmax(np.where(Xall < 0, rng.random(Xall.shape), -1.0), 1); r = np.arange(len(Xall)); Xall[r, iu] = -1; Xall[r, idn] = 1
Xd = Xall[np.sort(rng.choice(len(Xall), min(a.n_d, len(Xall)), replace=False))]; Xe = Xall[np.sort(rng.choice(len(Xall), min(a.n_el, len(Xall)), replace=False))]
pool_d = np.abs(np.load(a.pool_d).astype(np.float64)); q_pool = float(np.quantile(pool_d, 0.9999))
gd, _ = L.make_guide('T', base, thetas=[a.theta_k], ratios='oneswap', rec=False)            # d_k at x only: one lemma call per row (amp on the rows themselves)
dw = []; lrmax_w = []
for i in range(0, len(Xd), a.chunk):
    Z = Xd[i:i + a.chunk].astype(np.float64); gd.amp(Z); dw.append(gd._dvals[:, 0].copy())
    if a.broken == 'range': lr_i = np.asarray(gd.last_inputs[0], np.float64); lr_i = np.where(np.isfinite(lr_i), np.abs(lr_i), 0.0); lrmax_w.append(lr_i.max(1))
dsg = np.concatenate(dw); t_d = time.time() - T_WALL; bro = {}
if a.broken != 'none':
    d_line = a.d_factor * q_pool
    if a.broken == 'notin':
        pw = np.load(f'{a.pool_dir}/words.npy', mmap_mode='r'); pk = np.unique(np.asarray(pw)); xw = (((Xd > 0).astype(np.uint64)) << np.arange(Xd.shape[1], dtype=np.uint64)[None]).sum(1).astype(np.uint64)
        extra = (~np.isin(xw, pk)).astype(np.float64); c = a.broken_c if a.broken_c_x_line == 0 else a.broken_c_x_line * d_line
        bro = dict(kind='notin', c=c, c_x_line=c / d_line, n_pool_keys=int(len(pk)), n_walkers_not_in_pool=int(extra.sum()), n_walkers=len(extra))
    else:
        lrp = np.load(f'{a.pool_dir}/lr.npy', mmap_mode='r'); pmax = 0.0
        for i in range(0, len(lrp), 100000): b = np.asarray(lrp[i:i + 100000], np.float64); pmax = max(pmax, float(np.where(np.isfinite(b), np.abs(b), 0.0).max()))
        lw = np.concatenate(lrmax_w); extra = np.maximum(0.0, lw - pmax); em = float(extra.max())
        c = a.broken_c if a.broken_c_x_line == 0 else (a.broken_c_x_line * d_line / em if em > 0 else a.broken_c_x_line * d_line)
        bro = dict(kind='range', c=c, c_x_line=(c * em / d_line if em > 0 else float('nan')), pool_lrmax=pmax, walker_lrmax_max=float(lw.max()), max_excess=em, n_walkers_nonzero_range_term=int(np.sum(extra > 0)), n_walkers=len(extra))
    dsg = dsg + c * extra; bro['n_walkers_nonzero_extra'] = int(np.sum(extra > 0))
dw = np.abs(dsg)
gk, _ = L.make_guide('T', base, thetas=prev + [a.theta_k], rec=False); gp, _ = L.make_guide('T', base, thetas=prev, rec=False)
elk, elp = [], []
for i in range(0, 0 if a.skip_el else len(Xe), a.chunk):
    Z = Xe[i:i + a.chunk]; elk.append(L.el_of_guide(gk, Z)); elp.append(L.el_of_guide(gp, Z))
if a.skip_el: elk = elp = np.full(1, Ek)
else: elk = np.concatenate(elk); elp = np.concatenate(elp)
sig = float(np.std(elp)) if not a.skip_el else 1.0; dev = np.abs(elk - Ek)
n_d_over = int(np.sum(dw > a.d_factor * q_pool)); n_el_over = int(np.sum(dev > a.el_sigmas * sig)); stop = n_d_over > 0 or n_el_over > 0
res = dict(walkers=a.walkers, n_walker_configs=len(Xall), n_d=len(Xd), n_el=len(Xe), pool_q9999=q_pool, pool_max=float(pool_d.max()), walker_max_absd=float(dw.max()), walker_q9999=float(np.quantile(dw, 0.9999)),
           d_line=a.d_factor * q_pool, n_d_over=n_d_over, E_k=Ek, sigma_EL_prev=sig, max_dev_EL_k=float(dev.max()), max_dev_in_sigma=float(dev.max() / sig), el_line_sigmas=a.el_sigmas, n_el_over=n_el_over,
           mean_EL_k_site=float(elk.mean() / 64), mean_EL_prev_site=float(elp.mean() / 64), walker_share_t_k_neg=float(np.mean(1.0 + dsg < 0)),
           broken=bro, skip_el=bool(a.skip_el), verdict='STOP' if stop else 'PASS', theta_k=os.path.abspath(a.theta_k), theta_k_sha256=L.sha(a.theta_k), sec_d=t_d, wall_s=time.time() - T_WALL)
json.dump(res, open(f'{a.out}/offpool.json', 'w'), indent=1, default=float)
print(f'OFFPOOL {res["verdict"]} walker max|d_k| {res["walker_max_absd"]:.4g} (q9999 {res["walker_q9999"]:.4g}) vs pool q9999 {q_pool:.4g} x {a.d_factor:g} = {res["d_line"]:.4g}: {n_d_over} over; '
      f'max|E_L[psi_k] - E_k| {res["max_dev_EL_k"]:.4g} = {res["max_dev_in_sigma"]:.2f} sigma_EL (sigma {sig:.4g}): {n_el_over} over {a.el_sigmas:g} sigma; n_d {len(Xd)} n_el {len(Xe)}', flush=True)
if bro: print('OFFPOOL_BROKEN ' + json.dumps(bro, default=float), flush=True)
print(f'COST stage offpool wall_s {time.time() - T_WALL:.0f} n_d {len(Xd)} n_el {len(Xe)} {L.device_line()}', flush=True)
