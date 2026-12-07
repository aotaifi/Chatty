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
ap.add_argument('--d_factor', type=float, default=3.0); ap.add_argument('--el_sigmas', type=float, default=50.0); ap.add_argument('--chunk', type=int, default=256)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); T_WALL = time.time()
import s3_lib as L
base = L.Base(a.params, a.consts); prev = [t for t in a.thetas_prev.split(',') if t]; ck = json.load(open(a.consts_k)); Ek = float(ck['E'])
Ws = []
for f in a.walkers.split(','):
    w = np.load(f, mmap_mode='r'); w = np.asarray(w[a.burn:]).reshape(-1, w.shape[-1]) if w.ndim == 3 else np.asarray(w); Ws.append(w)
Xall = np.concatenate(Ws).astype(np.int8); rng = np.random.default_rng(a.seed)
Xd = Xall[np.sort(rng.choice(len(Xall), min(a.n_d, len(Xall)), replace=False))]; Xe = Xall[np.sort(rng.choice(len(Xall), min(a.n_el, len(Xall)), replace=False))]
pool_d = np.abs(np.load(a.pool_d).astype(np.float64)); q_pool = float(np.quantile(pool_d, 0.9999))
gd, _ = L.make_guide('T', base, thetas=[a.theta_k], ratios='oneswap', rec=False)            # d_k at x only: one lemma call per row (amp on the rows themselves)
dw = []
for i in range(0, len(Xd), a.chunk):
    Z = Xd[i:i + a.chunk].astype(np.float64); gd.amp(Z); dw.append(gd._dvals[:, 0].copy())
dsg = np.concatenate(dw); dw = np.abs(dsg); t_d = time.time() - T_WALL
gk, _ = L.make_guide('T', base, thetas=prev + [a.theta_k], rec=False); gp, _ = L.make_guide('T', base, thetas=prev, rec=False)
elk, elp = [], []
for i in range(0, len(Xe), a.chunk):
    Z = Xe[i:i + a.chunk]; elk.append(L.el_of_guide(gk, Z)); elp.append(L.el_of_guide(gp, Z))
elk = np.concatenate(elk); elp = np.concatenate(elp); sig = float(np.std(elp)); dev = np.abs(elk - Ek)
n_d_over = int(np.sum(dw > a.d_factor * q_pool)); n_el_over = int(np.sum(dev > a.el_sigmas * sig)); stop = n_d_over > 0 or n_el_over > 0
res = dict(walkers=a.walkers, n_walker_configs=len(Xall), n_d=len(Xd), n_el=len(Xe), pool_q9999=q_pool, pool_max=float(pool_d.max()), walker_max_absd=float(dw.max()), walker_q9999=float(np.quantile(dw, 0.9999)),
           d_line=a.d_factor * q_pool, n_d_over=n_d_over, E_k=Ek, sigma_EL_prev=sig, max_dev_EL_k=float(dev.max()), max_dev_in_sigma=float(dev.max() / sig), el_line_sigmas=a.el_sigmas, n_el_over=n_el_over,
           mean_EL_k_site=float(elk.mean() / 64), mean_EL_prev_site=float(elp.mean() / 64), walker_share_t_k_neg=float(np.mean(1.0 + dsg < 0)),
           verdict='STOP' if stop else 'PASS', theta_k=os.path.abspath(a.theta_k), theta_k_sha256=L.sha(a.theta_k), sec_d=t_d, wall_s=time.time() - T_WALL)
json.dump(res, open(f'{a.out}/offpool.json', 'w'), indent=1, default=float)
print(f'OFFPOOL {res["verdict"]} walker max|d_k| {res["walker_max_absd"]:.4g} (q9999 {res["walker_q9999"]:.4g}) vs pool q9999 {q_pool:.4g} x {a.d_factor:g} = {res["d_line"]:.4g}: {n_d_over} over; '
      f'max|E_L[psi_k] - E_k| {res["max_dev_EL_k"]:.4g} = {res["max_dev_in_sigma"]:.2f} sigma_EL (sigma {sig:.4g}): {n_el_over} over {a.el_sigmas:g} sigma; n_d {len(Xd)} n_el {len(Xe)}', flush=True)
print(f'COST stage offpool wall_s {time.time() - T_WALL:.0f} n_d {len(Xd)} n_el {len(Xe)} {L.device_line()}', flush=True)
