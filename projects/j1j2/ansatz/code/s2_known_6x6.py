"""s2_known_6x6.py OUTJSON [--k 4000] [--full]: KNOWN CASE of the round-2 target builder (s2_lib.el_from_r path) at 6x6.
psi_1 = the 6x6 lin_s1 ratnet copy (consol_6x6/ratnet/lin_s1 theta_last.npy, seed 1, retention_N 0.8956), base A_0 = c1_cplx_s1/round_1/la_table.npy, sign s2.
EXACT reference: the FULL psi_1 table T = TAB0 + r over ALL 15,804,956 orbits (float64 net), E_L[psi_1](x) = D0 + sum_b h_b s2(x) s2(y_b) exp(T[y_b] - T[x]) with lookups at nb[x] only.
BUILDER: s2_lib.Builder6.eval_rows (features of y_b from nb[y_b], r at x and y_b, el_from_r).  Must agree to 1e-9.
BROKEN: 'no_net' (psi_1 -> B_0) and 'wrong_hop' (r_y of the neighbouring bond): must differ by O(the net's step); the scale reference is |E_L[psi_1] - E_L[B_0]|.
Also: stored la_table.npy of lin_s1 (float32 net) vs the float64 table (is theta the stored net), and the float32 builder vs the float64 exact."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s2_lib as L
import ratnet_lib as RN
import jax, jax.numpy as jnp

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--k', type=int, default=4000); ap.add_argument('--full', action='store_true', help='full table (default)'); ap.add_argument('--ntab', type=int, default=0, help='TEST: table over the first ntab orbits only is NOT allowed for the gate')
ap.add_argument('--chunk', type=int, default=2048); ap.add_argument('--tab_cache', default='')
a = ap.parse_args(); t00 = time.time(); log = lambda m: print(f'{time.strftime("%H:%M:%S")} {m}', flush=True)
LIN = '/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/ratnet/lin_s1'; OUTS = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ratnet/lin_s1'
NBD = '/scratch/a/A.Otaifi/ansatz_runs/c2_t0b_6x6/tables'
reps = np.load('/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz')['reps']
TAB0 = np.load('/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/la_table.npy')
s2 = np.load('/project/theorie/a/A.Otaifi/Chatty/runs/compress6/runs/refresh_17409419/s2.npy').astype(np.float32)
theta = np.load(f'{OUTS}/theta_last.npy'); D = reps.size; log(f'D {D} theta {theta.size}')
nb = RN.NbMM(f'{NBD}/nb_J1.npy', f'{NBD}/nb_J2.npy'); A, Bm = nb.a, nb.b
b64 = L.Builder6(reps, TAB0, s2, nb, theta, dtype=jnp.float64, batch=a.chunk)
# ---- full table, float64, contiguous blocks
if a.tab_cache and os.path.exists(a.tab_cache): T = np.load(a.tab_cache); log('table from cache')
else:
    r_full = np.empty(D, np.float64); t0 = time.time(); ch = a.chunk; core = b64.core
    for i in range(0, D, ch):
        j = min(D, i + ch); m = j - i; q = np.arange(i, j, dtype=np.int32); nbr = np.concatenate([A[i:j], Bm[i:j]], 1)
        if m < ch: q = np.concatenate([q, np.repeat(q[:1], ch - m)]); nbr = np.concatenate([nbr, np.repeat(nbr[:1], ch - m, 0)])
        r_full[i:j] = np.asarray(core.r_jit(b64.theta, jnp.asarray(q), jnp.asarray(nbr.astype(np.int32))), np.float64)[:m]
        if (i // ch) % 400 == 0: log(f'table {j}/{D} {time.time() - t0:.0f}s')
    T = TAB0 + r_full
    if a.tab_cache: np.save(a.tab_cache, T)
log(f'full table done {time.time() - t0 if not a.tab_cache else 0:.0f}s')
stored = np.load(f'{OUTS}/la_table.npy', mmap_mode='r'); dst = float(np.max(np.abs(np.asarray(stored) - T))); log(f'stored lin_s1 la_table (float32 net) vs float64 table: max |diff| {dst:.3e}')
# ---- sample: 3000 random orbits + k/4 of the lowest ln A_0 (cancellation / deep tail), all distinct
rng = np.random.default_rng(7); K = a.k; low = np.argsort(TAB0)[:K // 4]; rnd = rng.choice(D, K - K // 4, replace=False); idx = np.unique(np.concatenate([low, rnd])); idx = idx[rng.permutation(idx.size)]
def exact_el(ids, tab):
    nbx = np.asarray(nb[ids]); v = nbx >= 0; iy = np.where(v, nbx, ids[:, None]); D0 = 27.0 - 0.5 * (v * RN.JW[None, :]).sum(1)
    sg = s2[ids].astype(np.float64)[:, None] * s2[iy].astype(np.float64)
    return D0 + (v * RN.HW[None, :] * sg * np.exp(tab[iy] - tab[ids][:, None])).sum(1)
ex = exact_el(idx, T); ex0 = exact_el(idx, TAB0)
res = dict(n_orbits=int(D), k=int(idx.size), stored_vs_f64_table_max=dst, el_range=[float(ex.min()), float(ex.max())])
t0 = time.time(); bu = b64.eval_rows(idx); res['builder_sec'] = time.time() - t0
d = np.abs(bu['EL'] - ex); rel = d / np.maximum(np.abs(ex), 1.0)
res['true'] = dict(max_abs=float(d.max()), max_rel=float(rel.max()), median_abs=float(np.median(d)))
res['scale'] = dict(max_abs_EL1_minus_EL0=float(np.max(np.abs(ex - ex0))), rms_EL1_minus_EL0=float(np.sqrt(np.mean((ex - ex0) ** 2))), max_abs_r=float(np.max(np.abs(bu['r_x']))))
for nm in ('no_net', 'wrong_hop'):
    bb = b64.eval_rows(idx, broken=nm); db = np.abs(bb['EL'] - ex); res[nm] = dict(max_abs=float(db.max()), rms=float(np.sqrt(np.mean(db ** 2))), frac_rows_off_gt_1em6=float(np.mean(db > 1e-6)))
# the broken 'no_net' is B_0's E_L: must equal the exact table E_L of TAB0 (the r = 0 case of the same builder)
res['no_net_equals_EL_of_B0'] = float(np.max(np.abs(L.Builder6.eval_rows(b64, idx, broken='no_net')['EL'] - ex0)))
b32 = L.Builder6(reps, TAB0, s2, nb, theta, dtype=jnp.float32, batch=a.chunk); b3 = b32.eval_rows(idx); res['float32_builder_vs_f64_exact_max_abs'] = float(np.max(np.abs(b3['EL'] - ex)))
res['PASS'] = bool(res['true']['max_rel'] <= 1e-9 and res['no_net']['max_abs'] > 1e-4 and res['wrong_hop']['max_abs'] > 1e-4 and res['no_net_equals_EL_of_B0'] <= 1e-9)
res['sec'] = time.time() - t00; json.dump(res, open(a.out, 'w'), indent=1); print(json.dumps(res, indent=1))
print('S2_KNOWN_6x6 ' + ('PASS' if res['PASS'] else 'FAIL'))
