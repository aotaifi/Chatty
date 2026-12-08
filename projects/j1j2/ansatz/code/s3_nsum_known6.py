#!/usr/bin/env python3
"""s3_nsum_known6.py OUTDIR [--rounds 0,1,2]: known cases (a) and (b) of the neighbour-sum sign of s3_targets --sign nsum (STORAGE 'POOR-START STORED LOOP' AMENDMENT 6),
on the 6x6 exact orbit tables of cycle6_lagged_r1.py (mode lagged, run /project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/cycle6_lagged/lagged, job 18508671).
Round k: psi_{k-1} = Sref * exp(la), Sref = s2 (k = 0) or the recorded S_{k-1}; la = chi_6 (k = 0) or the recorded map{k}/lA_next.npy.
(a) s3_lib.nsum_flip(E_L, H_xx) on the exact E_L gives S_k = Sref * s_flip; must equal the recorded S_k{k}.npy row by row (0 differing orbits).
    BROKEN (toggle convention, review 4b): S_tog = Sref * sgn(u_k) * s_flip (the neighbour-sum flip applied as a toggle after the Lanczos toggle), u_k = 1 + alpha (E_L - E_state)
    with the recorded alpha_used / E_state; must differ from the recorded set, exactly on the rows with u_k < 0.
(b) s3_lib.flipset_dE (W = n a^2 exact, in-set bond term from the full neighbour tables: every pair present) vs the exact change of <H> when the whole set F = {s_flip = -1} of psi_{k-1}
    is flipped: dE_exact = (<G'|H|G'> - <G|H|G>)/<G|G>, G' = G - 2 G_F, evaluated as -4<G_F|H|G> + 4<G_F|H|G_F> (no cancellation) with q0r's Hv (orbit tables), plus the direct
    difference E[G'] - E[G] as a check at its own floating-point floor. Must agree to <= 1e-10 relative.  BROKEN: drop the in-set bond term (drop_pair) must differ.
Last line 'S3_NSUM_KNOWN6 PASS' or 'S3_NSUM_KNOWN6 FAIL ...'; json OUTDIR/known6.json."""
import os, sys, json, time, hashlib, argparse
import numpy as np
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import s3_lib as L
import bond_split as BS
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--rounds', default='0,1,2'); ap.add_argument('--tol', type=float, default=1e-10); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
ARM = '/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/cycle6_lagged/lagged/result_arm.json'
DAT = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/cycle6_lagged/armlagged'
CHI6 = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ref2hop/NNx/x1/x1fit/tables/t_R.npy'
S2P = '/project/theorie/a/A.Otaifi/Chatty/runs/compress6/runs/refresh_17409419/s2.npy'
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
rec = json.load(open(ARM)); assert rec['status'] == 'DONE' and rec['arm'] == 'lagged'
R = 65536
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); D = len(n); assert n.sum() == 9075135300
t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); HW = np.asarray(BS.HW, np.float64); JW = np.asarray(BS.JW, np.float64)
ip = lambda x, y: float((n * x * y).sum())   # q0r's inner product (orbit sizes)
S2 = np.load(S2P).astype(np.float64)
res = dict(arm_json=ARM, host=os.uname().nodename, job=os.environ.get('SLURM_JOB_ID'), code_sha256={f: L.sha(os.path.join(CODE, f)) for f in ('s3_lib.py', 's3_nsum_known6.py', 'bond_split.py')}, rounds=[])
def dump(): res['sec'] = time.time() - T0; json.dump(res, open(f'{a.out}/known6.json.tmp', 'w'), indent=1, default=float); os.replace(f'{a.out}/known6.json.tmp', f'{a.out}/known6.json')

def blocks():
    for i0 in range(0, D, R):
        i1 = min(D, i0 + R); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; yield i0, i1, va, np.where(va, t, 0)

ok_all = True
for k in [int(x) for x in a.rounds.split(',')]:
    tk = time.time(); sr = rec['signs_per_round'][k]; assert sr['k'] == k and sr['mode'] == 'lagged'
    Sref = S2 if k == 0 else np.load(f'{DAT}/S_k{k - 1}.npy').astype(np.float64)
    tab = CHI6 if k == 0 else f'{DAT}/map{k}/lA_next.npy'; la = np.load(tab).astype(np.float64); assert la.shape == (D,)
    Srec_p = f'{DAT}/S_k{k}.npy'; assert md5(Srec_p) == sr['md5'], 'recorded S_k changed'; Srec = np.load(Srec_p).astype(np.float64)
    amp = np.exp(la - la.max()); G = Sref * amp
    # pass 1: H_xx and exact E_L = H_xx + sum_b HW_b G(y_b)/G(x)  (cycle6 parts(): E_L = Hxx + VA - SK)
    Hxx = np.empty(D); EL = np.empty(D)
    for i0, i1, va, tt in blocks():
        Hxx[i0:i1] = 27.0 - 0.5 * (va * JW[None, :]).sum(1)
        EL[i0:i1] = Hxx[i0:i1] + (va * HW[None, :] * (Sref[tt] * Sref[i0:i1, None]) * np.exp(np.clip(la[tt] - la[i0:i1, None], -700, 700))).sum(1)
    s, B, ties = L.nsum_flip(EL, Hxx); F = s < 0; Snew = Sref * s
    nd_a = int((Snew != Srec).sum()); dB = np.abs(B[Snew != Srec]); log(f'round {k}: max |B| on differing orbits {float(dB.max()) if nd_a else 0.0:.3e}')
    E_state = float((n * amp ** 2 * EL).sum() / (n * amp ** 2).sum()); li = sr['lag_info']; al = sr['lanczos_adjacency']['alpha_used']
    u = 1.0 + al * (EL - li['E_state']); Stog = Sref * np.sign(u) * s; dtog = Stog != Srec; uneg = u < 0
    ra = dict(k=k, table=tab, n_flip=int(F.sum()), n_flip_recorded=li['n_mask'], ties=ties, n_rows_differ_true=nd_a, E_state=E_state, E_state_recorded=li['E_state'],
              broken_toggle=dict(alpha_used=al, n_u_neg=int(uneg.sum()), n_u_neg_recorded=sr['lanczos_adjacency']['n_lanczos_flip_rows'], n_rows_differ=int(dtog.sum()),
                                 differ_exactly_on_u_neg=bool(np.array_equal(dtog, uneg)), w_rows_differ=float((n * amp ** 2)[dtog].sum() / (n * amp ** 2).sum())))
    ra['a_pass'] = bool(nd_a == 0 and ra['n_flip'] == li['n_mask'])
    ra['a_broken_fails'] = bool(ra['broken_toggle']['n_rows_differ'] > 0 and ra['broken_toggle']['differ_exactly_on_u_neg'])
    log(f'round {k} (a): nsum sign vs recorded S_k{k}: {nd_a} orbits differ (n_flip {ra["n_flip"]} recorded {li["n_mask"]}, ties {ties}); toggle broken: {ra["broken_toggle"]}')
    # pass 2: in-set bond term (all pairs present), Hv(G), Hv(G_F), Hv(G') in one sweep of the tables
    GF = np.where(F, G, 0.0); Gp = G - 2.0 * GF
    C_in = np.zeros(D); nhF = np.zeros(D, np.int32); nh = np.zeros(D, np.int32); HG = np.empty(D); HGF = np.empty(D); HGp = np.empty(D)
    for i0, i1, va, tt in blocks():
        Hd = Hxx[i0:i1]; vh = va * HW[None, :]
        HG[i0:i1] = Hd * G[i0:i1] + (vh * G[tt]).sum(1); HGF[i0:i1] = Hd * GF[i0:i1] + (vh * GF[tt]).sum(1); HGp[i0:i1] = Hd * Gp[i0:i1] + (vh * Gp[tt]).sum(1)
        f = F[i0:i1]
        if f.any():
            sub = np.nonzero(f)[0]; vv = va[sub]; ts = tt[sub]; inF = vv & F[ts]; xi = i0 + sub
            ratio = (Sref[ts] * Sref[xi, None]) * np.exp(np.clip(la[ts] - la[xi, None], -700, 700))
            C_in[xi] = (inF * HW[None, :] * ratio).sum(1); nhF[xi] = inF.sum(1); nh[xi] = vv.sum(1)
    W = n * amp ** 2; nG = ip(G, G)
    dEx = (-4.0 * ip(GF, HG) + 4.0 * ip(GF, HGF)) / nG; Eb = ip(G, HG) / nG; Ea = ip(Gp, HGp) / ip(Gp, Gp); ddir = Ea - Eb
    est = L.flipset_dE(W, B, F, C_in, BS.NS, n_held_F=nhF, n_held=nh, n_bond=nh, nblk=50); brk = L.flipset_dE(W, B, F, C_in, BS.NS, nblk=50, drop_pair=True)
    rel = abs(est['dE'] / dEx - 1.0); relb = abs(brk['dE'] / dEx - 1.0)
    rb = dict(dE_exact_identity=dEx, E_before=Eb, E_after=Ea, dE_direct=ddir, rel_direct_vs_identity=abs(ddir / dEx - 1.0), fp_floor_direct=2.2e-16 * abs(Eb) / abs(dEx),
              estimator=est, rel_estimator=rel, broken_drop_pair=dict(dE=brk['dE'], rel=relb))
    rb['b_pass'] = bool(rel <= a.tol); rb['b_broken_fails'] = bool(relb > max(1e3 * a.tol, 1e-7))
    log(f'round {k} (b): dE exact {dEx:.12e} (direct E_after - E_before {ddir:.12e}, fp floor rel {rb["fp_floor_direct"]:.1e}) estimator {est["dE"]:.12e} rel {rel:.2e}; '
        f'dE_1 {est["dE_1"]:.6e} pair {est["dE_pair"]:.6e}; broken (no in-set bond term) {brk["dE"]:.6e} rel {relb:.2e}; share F rows with flipped nbr {est["share_F_rows_with_flipped_nbr"]:.4f}')
    ra.update(b=rb, sec=time.time() - tk); res['rounds'].append(ra); dump()
    ok = ra['a_pass'] and ra['a_broken_fails'] and rb['b_pass'] and rb['b_broken_fails']; ok_all &= ok
    print(f'KNOWN6 round {k} a_true_rows_differ={nd_a} a_broken_rows_differ={ra["broken_toggle"]["n_rows_differ"]} (u<0 rows {ra["broken_toggle"]["n_u_neg"]}, exactly those {ra["broken_toggle"]["differ_exactly_on_u_neg"]}) '
          f'b_true_rel={rel:.2e} b_broken_rel={relb:.2e} dE_site={est["dE_site"]:.6e} dE_1_site={est["dE_1_site"]:.6e} pair_site={est["dE_pair_site"]:.6e} -> {"PASS" if ok else "FAIL"}', flush=True)
    del G, GF, Gp, HG, HGF, HGp, C_in, EL, Hxx, B, W
res['status'] = 'PASS' if ok_all else 'FAIL'; dump()
print(f'S3_NSUM_KNOWN6 {res["status"]} wall_s {time.time() - T0:.0f}', flush=True)
