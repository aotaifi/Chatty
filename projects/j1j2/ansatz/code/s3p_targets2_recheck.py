#!/usr/bin/env python3
"""s3p_targets2_recheck.py OUTDIR --pool POOLDIR --subsample sub.npz --params B0.npz --consts consts.json [--n 1024] [--seed 5]
Round-2 target pass (s3_targets.py, X1 = mode K on B_0, no d network): independent recheck of the stored EL.  n rows drawn uniformly (seed) from the rows of the subsample, E_L[X1](x) recomputed with the
PLAIN mode-K P1Guide on the ONE-SWAP path (s3_lib.make_guide 'X1', ratios='oneswap'; not the TGuide two-swap builder of the pass), compared with OUTDIR/EL.npy:
rel = |EL_stored - EL_oneswap| / max(1, |EL_oneswap|); gate line <= 1e-9.  Writes OUTDIR/recheck.json and recheck_rows.npz (rows, EL_stored, EL_oneswap).  --guide M0 (bad-sign start pass, s3_targets.py --guide M0): E_L[M0](x) recomputed with mode M0 (one lemma call per row at x, no two-swap pass, no endpoint E_L) instead of X1.
Last line S3P_TARGETS2_RECHECK DONE."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--pool', required=True); ap.add_argument('--subsample', required=True); ap.add_argument('--params', required=True); ap.add_argument('--consts', required=True)
ap.add_argument('--guide', choices=('X1', 'M0'), default='X1'); ap.add_argument('--msign', choices=('marshall', 'B'), default='marshall'); ap.add_argument('--nb_rows', type=int, default=0, help='--guide M0: also recheck nbEL on this many of the rows (E_L[M0] at every endpoint y_b on the one-swap M0 path, sum_b HW_b m(x)m(y)|B(y)/B(x)| E_L(y_b))'); ap.add_argument('--n', type=int, default=1024); ap.add_argument('--seed', type=int, default=5); ap.add_argument('--chunk', type=int, default=256)
ap.add_argument('--row_start', type=int, default=0); ap.add_argument('--row_end', type=int, default=0, help='split run: OUTDIR holds the part [row_start,row_end) of the subsample rows; the n recheck rows are drawn from that range (default: all rows)')
a = ap.parse_args(); log = lambda m: print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {m}', flush=True)
import jax
if 'cuda' not in str(jax.devices()[0]).lower() and not os.environ.get('G8_ALLOW_CPU'): sys.exit('no CUDA device; set G8_ALLOW_CPU=1 for a CPU test')
import s3_lib as L, s1_8x8_lib as S1L
t0 = time.time(); SUB = np.load(a.subsample); idx = SUB['idx']; n = len(idx); words = np.load(f'{a.pool}/words.npy', mmap_mode='r')
RS = a.row_start; RE = a.row_end or n; EL = np.load(f'{a.out}/EL.npy', mmap_mode='r'); assert len(EL) == RE - RS, f'EL.npy has {len(EL)} rows, expected {RE - RS} (range {RS}:{RE} of {n})'
rows = RS + np.sort(np.random.default_rng(a.seed).choice(RE - RS, a.n, replace=False)); X = S1L.unpack_words(np.asarray(words[idx[rows]])).astype(np.int8)
base = L.Base(a.params, a.consts); gX, _ = L.make_guide(a.guide, base, ratios='oneswap', rec=False, **({'msign': a.msign} if a.guide == 'M0' else {}))
ref = np.concatenate([L.el_of_guide(gX, X[i:i + a.chunk]) for i in range(0, len(X), a.chunk)]); st = np.asarray(EL[rows - RS], np.float64)
rel = np.abs(st - ref) / np.maximum(1.0, np.abs(ref)); iw = int(np.argmax(rel)); np.savez(f'{a.out}/recheck_rows.npz', rows=rows, EL_stored=st, EL_oneswap=ref)
res = dict(n=int(len(rows)), row_start=RS, row_end=RE, seed=a.seed, max_rel=float(rel.max()), worst_row=int(rows[iw]), n_over_1e9=int((rel > 1e-9).sum()), finite=bool(np.isfinite(ref).all() and np.isfinite(st).all()), sec=time.time() - t0,
           path=('ONE-SWAP plain mode-K P1Guide (make_guide X1, ratios oneswap)' if a.guide == 'X1' else 'mode M0 P1Guide (make_guide M0: one lemma call at x, m |r_b| ratios)'), params_sha256=base.params_sha, consts_sha256=base.consts_sha, device=L.device_line())
if a.guide == 'M0' and a.nb_rows:
    NB = np.load(f'{a.out}/nbEL.npy', mmap_mode='r'); Xn = X[:a.nb_rows]; Xs = Xn.astype(np.float64); anti = Xn[:, base.BI] != Xn[:, base.BJ]; wi, bi = np.nonzero(anti)
    Y = Xs[wi].copy(); q_ = np.arange(len(wi)); Y[q_, base.BI[bi]] = Xs[wi, base.BJ[bi]]; Y[q_, base.BJ[bi]] = Xs[wi, base.BI[bi]]
    vx = gX.values(Xs); vy = gX.values(Y); ELy = np.concatenate([L.el_of_guide(gX, Y[i:i + a.chunk]) for i in range(0, len(Y), a.chunk)])
    qv = vy['sign'] * vx['sign'][wi] * np.exp(vy['logabs'] - vx['logabs'][wi]); nbr = np.bincount(wi, weights=base.HW[bi] * qv * ELy, minlength=len(Xn)); nbs = np.asarray(NB[rows[:a.nb_rows] - RS], np.float64)
    res.update(nb_rows=int(a.nb_rows), nb_max_rel=float(np.max(np.abs(nbs - nbr) / np.maximum(1.0, np.abs(nbr)))), nb_path='E_L[M0](y_b) by el_of_guide on mode M0 at every endpoint (one-swap), q from values()')
    log(f'nbEL recheck {a.nb_rows} rows max_rel {res["nb_max_rel"]:.3e}')
json.dump(res, open(f'{a.out}/recheck.json', 'w'), indent=1); log(f'S3P_TARGETS2_RECHECK DONE n {res["n"]} max_rel {res["max_rel"]:.3e} over_1e-9 {res["n_over_1e9"]} wall_s {res["sec"]:.0f} {res["device"]}')
