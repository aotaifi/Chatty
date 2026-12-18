"""ws8r5.py OUT DAT [--phases sample,data,analysis]: ROUND 5 PRE-SCORE 8x8 (no fit, no FN grade).  Existing machinery (ws8sdlib, ws8seed, ws8pool task pool) + the ops of ws8r5ops.py; analysis in ws8r5lib.py.
psi_4 = r4/fit_seed/loop_seed.npz (Phi = P D_f + sum_j a_j P D_{f'_j}, 16 bond copies tied to f), psi_3 = r3 stored state (r3/fit/loop_r3.npz = DAT psi3_ctrl.npz).
 sample : fresh Born rows of psi_4: 1024 walkers started on psi_3 Born rows (last row of each walker of the r4 pool rnd_r4_pool.npz), burn NBURN sweeps, NS rows every THIN sweeps (ws8r5ops walkrows -> ppsum8lib.walk, 17 terms).
          psi_3 pool = the EXISTING r4 fit rows rnd_r4_c0.npz (1024 walkers x 32 rows, burn 100 from psi_0 pool rows, THIN 4; reused, not redrawn).  Both saved to OUT/pool_psi{3,4}.npz with the train / held index (walker gid % 20 >= 17 held, as ws8r2.groups).
 data   : on the psi_4 rows: H psi (hpsiT), Jacobian + copy values (sdjac), raw bond-exchange amplitudes of all 17 pair products (zbraw, 256 bonds each), two-hop data (nbr) on NSUB rows; on the psi_3 rows: H psi_3 and H psi_4 (reweighting cross-check).
 analysis: tasks 1-4 and the known cases, OUT/ws8r5_results.json (master CPU only)."""
import os, sys, json, time, argparse, threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W
import ppsum8lib as S
import ws8sdlib as SD
import ws8pool as PL
import ws8r5lib as L
log = W.log
NW = int(os.environ.get('NW4', '1024')); NS = int(os.environ.get('NS', '32')); THIN = 4; NBURN = int(os.environ.get('NBURN', '40')); NSUB = int(os.environ.get('NSUB', '800')); PER = 6
PREV = '/scratch/a/A.Otaifi/wsloop_8x8_data/r4fit'
SEEDNPZ = '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/r4/fit_seed/loop_seed.npz'; PSI3NPZ = '/scratch/a/A.Otaifi/wsloop_8x8_data/psi3_ctrl.npz'
E_CONST_R4 = -31.92169; ALPHA_R4 = -0.184232170203215


def chunks(n, k): return [(a, min(n, a + k)) for a in range(0, n, k)]


def load_states():
    z = np.load(SEEDNPZ, allow_pickle=True); f = np.array(z['f'], float); a = np.array(z['a'], float); bonds = np.array(z['bonds']); sd = SD.Seeds('bond', bonds=bonds); fs, cs = sd.terms(f, a, 1.0)
    f3 = np.array(np.load(PSI3NPZ)['f'], float); return f, a, bonds, sd, fs, cs, f3


def bond_ids(bonds):
    pos = {(int(i), int(j)): q for q, (i, j) in enumerate(zip(S.BI, S.BJ))}; return [pos[(int(i), int(j))] if (int(i), int(j)) in pos else pos[(int(j), int(i))] for i, j in bonds]


class Cache:
    def __init__(s, d): s.d = d
    def has(s, n): return os.path.exists(f'{s.d}/{n}')
    def p(s, n): return f'{s.d}/{n}'


def phase_sample(OUT, DAT, pool, f, fs, cs, f3):
    C = Cache(DAT); rng = np.random.default_rng(20261217)
    c0 = np.load(f'{PREV}/rnd_r4_c0.npz'); r3 = c0['rows'].astype(np.uint64); g3 = c0['gid']; assert len(r3) == NW * 32 and np.array_equal(g3, np.tile(np.arange(NW), 32))
    if not C.has('r5_rows4.npz'):
        pl = np.load(f'{PREV}/rnd_r4_pool.npz'); gp = pl['gid']; nsp = len(gp) // NW; assert np.array_equal(gp, np.tile(np.arange(NW), nsp)); starts = pl['rows'].astype(np.uint64).reshape(nsp, NW)[-1]
        items = [(dict(seed=int(rng.integers(1, 2 ** 31)), nburn=NBURN, nrows=NS, thin=THIN), dict(fs=fs, cs=cs, codes=starts[a:b])) for a, b in chunks(NW, PER)]
        res = pool.map('walkrows', items, tag=' walkrows'); rows = np.concatenate([r['rows'] for r in res], 1)   # (NS, NW)
        acc = sum(int(r['acc']) for r in res) / max(1, sum(int(r['att']) for r in res)); drift = max(float(r['drift']) for r in res)
        np.savez(C.p('r5_rows4.npz'), rows=rows, starts=starts, acc=acc, drift=drift); log(f'psi_4 rows {rows.shape} acc {acc:.3f} drift {drift:.1e}')
    z = np.load(C.p('r5_rows4.npz')); rows4 = z['rows'].astype(np.uint64); gid4 = np.tile(np.arange(NW), rows4.shape[0]); tr4, he4 = L.groups(gid4); tr3, he3 = L.groups(g3)
    np.savez(f'{OUT}/pool_psi4.npz', rows=rows4.ravel(), gid=gid4, train=tr4, held=he4, protocol=f'Born rows of psi_4 (r4/fit_seed/loop_seed.npz), {NW} walkers started on psi_3 Born rows, burn {NBURN} sweeps, {rows4.shape[0]} rows every {THIN} sweeps, row index = sample*{NW}+walker', acc=float(z['acc']), drift=float(z['drift']))
    np.savez(f'{OUT}/pool_psi3.npz', rows=r3, gid=g3, train=tr3, held=he3, protocol=f'REUSED existing psi_3 pool {PREV}/rnd_r4_c0.npz: Born rows of psi_3, {NW} walkers from psi_0 pool rows, burn 100 sweeps, 32 rows every {THIN} sweeps')
    return rows4.ravel(), gid4, r3, g3


def run_concurrent(jobs):
    out = {}; errs = []
    def one(k, fn):
        try: out[k] = fn()
        except Exception as ex: errs.append((k, repr(ex))); raise
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = [ex.submit(one, k, fn) for k, fn in jobs.items()]
        for fu in futs: fu.result()
    return out


def phase_data(OUT, DAT, pool, f, a, bonds, sd, fs, cs, f3, rows4, rows3):
    C = Cache(DAT); N4 = len(rows4); rng = np.random.default_rng(555); jobs = {}; fcop = sd.fprimes(f); bases = [f] + fcop
    if not C.has('r5_el.npz'):
        def el_():
            r4 = pool.map('hpsiT', [({}, dict(fs=fs, cs=cs, codes=rows4[x:y])) for x, y in chunks(N4, 300)], tag=' hpsiT4'); return np.concatenate([r['P'] for r in r4]), np.concatenate([r['H'] for r in r4])
        def el3_():
            r = pool.map('hpsi', [(dict(full=True), dict(f=f3, c=np.array(1.0), codes=rows3[x:y])) for x, y in chunks(len(rows3), 800)], tag=' hpsi3'); return np.concatenate([q['P'] for q in r]), np.concatenate([q['H'] for q in r])
        def x_():
            r = pool.map('hpsiT', [({}, dict(fs=fs, cs=cs, codes=rows3[x:y])) for x, y in chunks(len(rows3), 300)], tag=' hpsiT4on3'); return np.concatenate([q['P'] for q in r]), np.concatenate([q['H'] for q in r])
        jobs['el4'] = el_; jobs['el3'] = el3_
        if os.environ.get('X43', '1') == '1': jobs['x43'] = x_
    if not C.has('r5_jac.npz'):
        def jac_():
            r = pool.map('sdjac', [({}, dict(f=f, a=a, sd_bonds=bonds, codes=rows4[x:y])) for x, y in chunks(N4, 256)], tag=' sdjac')
            return np.concatenate([q['v'] for q in r]), np.concatenate([q['S'] for q in r]), np.concatenate([q['J'] for q in r]), sum(int(q['nsing']) for q in r)
        jobs['jac'] = jac_
    nul = None
    if not all(C.has(f'r5_zb{j}.npz') for j in range(17)):
        rr = np.random.default_rng(78); dn = []
        for q in range(len(S.BI)):
            v = np.zeros(64); v[S.BI[q]] = 1; v[S.BJ[q]] = -1; ww = -f @ v - f[S.BI[q], S.BJ[q]] * v; dn.append(np.linalg.norm(np.outer(v, ww) + np.outer(ww, v)))
        target = float(np.median(dn)); nul = np.zeros((64, 2, 64))
        for q in range(64):
            u1, u2 = rr.standard_normal(64), rr.standard_normal(64); nr = np.sqrt(2 * (u1 @ u1) * (u2 @ u2) + 2 * (u1 @ u2) ** 2); nul[q, 0] = target / nr * u1; nul[q, 1] = u2
        np.save(C.p('r5_null_uv.npy'), nul)
        for j in range(17):
            if C.has(f'r5_zb{j}.npz'): continue
            def zb_(j=j):
                r = pool.map('zbraw', [({}, dict(f=bases[j], codes=rows4[x:y], nul=(nul if j == 0 else np.zeros((0, 2, 64))))) for x, y in chunks(N4, 512)], tag=f' zb{j}')
                return np.concatenate([q['val'] for q in r]), np.concatenate([q['Z'] for q in r]), np.concatenate([q['Zn'] for q in r]) if j == 0 else None, sum(int(q['nsing']) for q in r)
            jobs[f'zb{j}'] = zb_
    if not C.has('r5_nbr.npz'):
        T = N4 // NW; wsub = rng.choice(NW, NSUB, replace=False); tsub = rng.integers(0, T, NSUB); idx = tsub * NW + wsub; np.save(C.p('r5_nbr_idx.npy'), idx)
        def nbr_():
            r = pool.map('nbr', [({}, dict(fs=fs, cs=cs, codes=rows4[idx[x:y]])) for x, y in chunks(NSUB, PER)], tag=' nbr'); return {k: np.concatenate([q[k] for q in r]) for k in ('P0', 'H0', 'Py', 'Hy')}
        jobs['nbr'] = nbr_
    if jobs:
        t0 = time.time(); out = run_concurrent(jobs); log(f'data phase pool work done in {time.time() - t0:.0f}s')
        if 'el4' in out: np.savez(C.p('r5_el.npz'), P4=out['el4'][0], H4=out['el4'][1], P3=out['el3'][0], H3=out['el3'][1], **({'P43': out['x43'][0], 'H43': out['x43'][1]} if 'x43' in out else {}))
        if 'jac' in out: np.savez(C.p('r5_jac.npz'), v=out['jac'][0], S=out['jac'][1], nsing=out['jac'][3]); np.save(C.p('r5_J.npy'), out['jac'][2])
        for j in range(17):
            if f'zb{j}' in out:
                v, Z, Zn, ns = out[f'zb{j}']; np.savez(C.p(f'r5_zb{j}.npz'), val=v, Z=Z, nsing=ns, **({'Zn': Zn} if Zn is not None else {}))
        if 'nbr' in out: np.savez(C.p('r5_nbr.npz'), **out['nbr'])


def phase_analysis(OUT, DAT, f, a, bonds, sd, fs, cs, f3, rows4, rows3):
    C = Cache(DAT); res = dict(created=time.strftime('%F %T'), NS=NS, NBURN=NBURN, NSUB=NSUB); N4 = len(rows4); T4 = N4 // NW; T3 = len(rows3) // NW
    z = np.load(C.p('r5_el.npz')); P4, H4, P3, H3 = [z[k] for k in ('P4', 'H4', 'P3', 'H3')]; has43 = 'P43' in z.files; el4 = H4 / P4; el3 = H3 / P3
    gid4 = np.tile(np.arange(NW), T4); tr, he = L.groups(gid4); gid3 = np.tile(np.arange(NW), T3); tr3, he3 = L.groups(gid3)
    # ---- task 1: energies and variances, same footing
    s4 = L.mean_err_var(el4.reshape(T4, NW)); s3 = L.mean_err_var(el3.reshape(T3, NW)); res['psi4'] = s4; res['psi3'] = s3
    import quotable as Q
    def quot(el, nm, T):
        X = el.reshape(T, NW); ch = [X[:, g::4].T.ravel() for g in range(4)]; rc, lines = Q.check_series(nm, ch, names=[f'walkers_mod4={g}' for g in range(4)]); return dict(rc=int(rc), verdict=lines[0], info=lines[1:6], note='4 chains = walkers gid mod 4, each series walker-major (independent walkers appended)')
    res['psi4']['quotable'] = quot(el4, 'EL_psi4', T4); res['psi3']['quotable'] = quot(el3, 'EL_psi3', T3)
    d = s4['mean'] - s3['mean']; de = float(np.hypot(s4['err'], s3['err'])); res['diff_E4_minus_E3_independent'] = dict(abs=d, abs_err=de, rel_K=d / abs(L.K_FN), rel_K_err=de / abs(L.K_FN))
    for nm, s in (('psi4', s4), ('psi3', s3)): res[nm].update(E_rel_K=(s['mean'] - L.K_FN) / abs(L.K_FN), E_rel_K_err=s['err'] / abs(L.K_FN), var_over_K2=s['var'] / L.K_FN ** 2)
    # reweighting cross-check on the psi_3 rows: E4 = sum w el4 / sum w, w = (psi_4/psi_3)^2, paired with E3 = mean el3 (same rows)
    if has43:
        P43, H43 = z['P43'], z['H43']
        w = (P43 / P3) ** 2; e43 = H43 / P43; ess = float(w.sum() ** 2 / (w ** 2).sum()); W3 = w.reshape(T3, NW); X3 = e43.reshape(T3, NW); Y3 = el3.reshape(T3, NW)
        est = lambda cnt: ((W3 * X3).sum(0) @ cnt) / (W3.sum(0) @ cnt) - (Y3.mean(0) @ cnt) / cnt.sum(); full = est(np.ones(NW)); bs = np.array([est(np.bincount(i, minlength=NW).astype(float)) for i in L.boot_walkers(NW, 300, 3)])
        ev = lambda cnt, V: ((W3 * V).sum(0) @ cnt) / (W3.sum(0) @ cnt)
        res['diff_E4_minus_E3_reweighted_psi3_rows'] = dict(abs=float(full), abs_err=float(bs.std()), rel_K=float(full) / abs(L.K_FN), rel_K_err=float(bs.std()) / abs(L.K_FN), ess=ess, n=int(w.size), E4_reweighted=float(ev(np.ones(NW), X3)),
                                                             note='E4 = sum w E_L4 / sum w on the psi_3 rows (w = (psi_4/psi_3)^2), minus E3 = mean E_L3 on the same rows; walker bootstrap')
    log('PROGRESS analysis: task 1 done')
    # ---- task 2: plain step from operator moments
    E0 = s4['mean']; nb = np.load(C.p('r5_nbr.npz')); idx = np.load(C.p('r5_nbr_idx.npy')); sig = S.unpack(rows4[idx]).astype(float); hxx = 0.25 * (sig[:, S.BI] * sig[:, S.BJ] * S.JB[None]).sum(1)
    P0, H0, Py, Hy = nb['P0'], nb['H0'], nb['Py'], nb['Hy']; msk = np.isfinite(Py); r = np.where(msk, Py / P0[:, None], 0.0); ey = np.where(msk, Hy / np.where(msk, Py, 1.0) - E0, 0.0); e0 = H0 / P0 - E0
    ELx = hxx + ((S.JB[None] / 2) * r).sum(1); chk_el = float(np.abs(ELx - (e0 + E0)).max() / np.abs(e0 + E0).max()); chk_same = float(np.abs(H0 / P0 - el4[idx]).max())
    def qfun(sgn=1.0): return (hxx - E0) * e0 + sgn * ((S.JB[None] / 2) * r * ey).sum(1)
    q = qfun(); res['step_checks'] = dict(E_L_from_neighbours_max_rel=chk_el, E_L_nbr_vs_hpsiT_max_abs=chk_same, mean_q=float(q.mean()), mean_e2_sub=float((e0 ** 2).mean()), n_neighbours_mean=float(msk.sum(1).mean()))
    res['step_checks']['E_L_identity_pass'] = bool(chk_el < 1e-9)
    wsub = idx % NW; res['step'] = L.step_report(el4.reshape(T4, NW), E0, wsub, e0, q, alpha_ref=ALPHA_R4); res['step']['alpha_round4_for_reference'] = ALPHA_R4
    res['step']['sampling_note'] = f'm2 from all {N4} rows, m3 = <e q> from {NSUB} rows (one row each of {NSUB} walkers) with exact two-hop sums'
    log('PROGRESS analysis: task 2 done')
    # ---- task 3: tangent share
    v = np.load(C.p('r5_jac.npz')); Phi = v['v']; Sv = v['S']; J = np.load(C.p('r5_J.npy'), mmap_mode='r'); assert np.allclose(Phi, P4, rtol=1e-9), 'Phi mismatch'
    Tg = np.concatenate([np.asarray(J) / Phi[:, None], Sv / Phi[:, None]], 1); res['tangent_n_columns'] = int(Tg.shape[1]); res['nsing_jac'] = int(v['nsing'])
    lams = [1e-4, 1e-2, 1e-1, 1.0]; scan, best, resid = L.ridge_scan(Tg, el4, tr, he, lams); ratio = {l_: float(np.sqrt(np.mean(resid[l_][he] ** 2) / np.mean(resid[l_][tr] ** 2))) for l_ in lams}; lcv = min(lams, key=lambda l_: abs(ratio[l_] - 1)); oth = 1e-2 if lcv != 1e-2 else 1e-1; sse = ratio
    res['tangent'] = dict(scan={str(k): v_ for k, v_ in scan.items()}, best_by_held=best, heldtrain_norm_ratio_of_lost_vector={str(k): v_ for k, v_ in ratio.items()}, primary_ridge=lcv, other_ridge=oth, at_cv=scan[lcv], at_best=scan[best], n_train=int(len(tr)), n_held=int(len(he)), 
                          note='share = R2 of E_L - E on [O_k (2016), S_j/Phi (16)], train-mean centred, ridge x trace/dim; best_by_held is the precedent (optimistic); cv_lambda uses train rows only')
    yp = resid[lcv]; yp_b = resid[oth]
    log('PROGRESS analysis: task 3 done')
    # ---- task 4: candidates
    Zb = [np.load(C.p(f'r5_zb{j}.npz')) for j in range(17)]; vals = np.stack([q_['val'] for q_ in Zb], 1); assert np.allclose(vals[:, 0] + Sv @ a, Phi, rtol=1e-9) and np.allclose(vals[:, 1:], Sv, rtol=1e-7, atol=1e-12 * np.abs(Sv).max()), 'copy values differ'
    present = bond_ids(bonds); cA = [b for b in range(len(S.BI)) if b not in present]; cols = []; meta = []
    for b in cA: cols.append(Zb[0]['Z'][:, b] / Phi); meta.append(('a', 0, b))
    for j in range(1, 17):
        for b in range(len(S.BI)):
            if b == present[j - 1]: continue
            cols.append(Zb[j]['Z'][:, b] / Phi); meta.append(('b', j, b))
    Zc = np.stack(cols, 1); res['n_cand'] = dict(a=len(cA), b=int(sum(1 for m in meta if m[0] == 'b')), note='(b): 16 copies x 255 bonds; b = the copy own bond gives P D_f, inside the tangent span (1 and S_j/Phi), excluded')
    # known cases (before any share is trusted)
    JBv = S.JB; c_j = np.concatenate([[1.0], a]); tot = sum(c_j[j] * (Zb[j]['Z'] @ JBv) for j in range(17)) / Phi; sJ = float(JBv.sum())
    pred = -sJ / 4 - 0.5 * tot; brk = -sJ / 4 + 0.5 * tot; relr = float(np.abs(pred - el4).max() / np.abs(el4).max())
    e_c = el4 - el4[tr].mean(); R2f = lambda p, idx: float(1 - np.sum((e_c[idx] - (p - el4[tr].mean())[idx]) ** 2) / np.sum(e_c[idx] ** 2))
    kn = dict(identity_max_rel_resid=relr, identity_R2_train=R2f(pred, tr), identity_R2_held=R2f(pred, he), broken_sign_R2_train=R2f(brk, tr), broken_sign_R2_held=R2f(brk, he), sumJ=sJ, note='E_L = -(sum J/4) - 1/2 sum_b J_b sum_j c_j P D_(Q_b f_j Q_b^T) / Phi over all 17 x 256 exchanges (c_0 = 1, c_j = a_j)')
    # closure by regression on [tangent + all candidates + the 16 own-bond columns]: least squares on train rows, R2 train / held
    allc = np.concatenate([Zc] + [(Zb[j]['Z'][:, [present[j - 1]]] / Phi[:, None]) for j in range(1, 17)], 1); Aall = np.concatenate([Tg, allc], 1); mu = Aall[tr].mean(0); sdv = Aall[tr].std(0); sdv[sdv < 1e-14] = 1.0
    Xa = (Aall - mu) / sdv; ycen = el4 - el4[tr].mean(); sol = np.linalg.lstsq(Xa[tr], ycen[tr], rcond=1e-12)[0]; pr = Xa @ sol
    kn['closure_regression'] = dict(n_columns=int(Aall.shape[1]), R2_train=r2c(ycen, pr, tr), R2_held=r2c(ycen, pr, he), note='plain least squares (rcond 1e-12) of E_L - mean on [1, tangent 2032, all candidates, own-bond columns]')
    kn['closure_regression_permuted_target_R2_held'] = r2c(np.random.default_rng(9).permutation(ycen), pr, he)
    kn['identity_pass'] = bool(relr < 1e-6 and kn['identity_R2_held'] > 0.9999 and kn['broken_sign_R2_held'] < 0.5); res['known'] = kn; log('KNOWN ' + json.dumps(kn))
    del Xa, Aall, allc
    log('PROGRESS analysis: known cases done')
    json.dump(res, open(f'{OUT}/ws8r5_results_partial.json', 'w'), indent=1, default=float)
    R, inspan = L.orth(Zc, Tg, tr); res['n_cand_in_span'] = int(inspan.sum()); live = ~inspan; Rl = R[:, live]
    if Rl.shape[1] < 20: log('too few live candidates (test size?)'); json.dump(res, open(f'{OUT}/ws8r5_results.json', 'w'), indent=1, default=float); return res
    metal = [m for m, k_ in zip(meta, live) if k_]
    # candidate-pipeline known case: target = combination of 3 live candidates (-> picked first, R2 1); permuted -> 0
    kr = np.random.default_rng(10); sel3 = kr.choice(Rl.shape[1], 3, replace=False); yk = Rl[:, sel3] @ np.array([1.0, .7, .5]); ok_, _ = L.greedy(Rl, yk, tr, 3); sh_k = L.shares(Rl, yk, tr, he, ok_, [3]); perm = kr.permutation(len(yp)); ok2, _ = L.greedy(Rl, yp[perm], tr, 4)
    res['known']['candidate_pipeline'] = dict(planted=[int(x) for x in sel3], picked=[int(x) for x in ok_], R2_at_3=sh_k.get(3), permuted_target_R2_k4=L.shares(Rl, yp[perm], tr, he, ok2, [4]).get(4))
    KS = [2, 4, 8, 16, 32]; ssum = {}
    for nm, y in (('primary_ridge', yp), ('other_ridge', yp_b)):
        order, scores = L.greedy(Rl, y, tr, 32); sh = L.shares(Rl, y, tr, he, order, KS); tan_t = 1 - (scan[lcv if nm == 'primary_ridge' else oth]['R2_train']); tan_h = 1 - (scan[lcv if nm == 'primary_ridge' else oth]['R2_held'])
        out = {}
        for k in KS:
            if k not in sh: continue
            nb_ = sum(1 for o in order[:k] if metal[o][0] == 'b'); fx = sh[k]['fixed']; bst = sh[k]['best']
            out[k] = dict(n_type_b=nb_, n_type_a=k - nb_, of_eperp_fixed=fx, of_eperp_bestheld=bst, best_lam=sh[k]['best_lam'], of_step_fixed=dict(R2_train=fx['R2_train'] * tan_t, R2_held=fx['R2_held'] * tan_h), of_step_bestheld=dict(R2_train=bst['R2_train'] * tan_t, R2_held=bst['R2_held'] * tan_h))
        ssum[nm] = dict(by_k=out, first32=[dict(type=metal[o][0], copy=metal[o][1], bond=int(metal[o][2]), sites=[int(S.BI[metal[o][2]]), int(S.BJ[metal[o][2]])], score=s) for o, s in zip(order, scores)], eperp_over_step_train=tan_t, eperp_over_step_held=tan_h)
    res['greedy'] = ssum
    log('PROGRESS analysis: greedy done')
    # null: 4 draws x 16 random symmetric rank-2 changes of f
    Zn = Zb[0]['Zn'] / Phi[:, None]; nulls = []
    for dd in range(4):
        Rn, ins = L.orth(Zn[:, 16 * dd:16 * dd + 16], Tg, tr); on, _ = L.greedy(Rn, yp, tr, 16); sn = L.shares(Rn, yp, tr, he, on, [2, 4, 8, 16]); nulls.append(dict(draw=dd, by_k={k: dict(fixed=v_['fixed'], best=v_['best']) for k, v_ in sn.items()}, n_in_span=int(ins.sum())))
    res['null'] = nulls
    json.dump(res, open(f'{OUT}/ws8r5_results.json', 'w'), indent=1, default=float); log('ANALYSIS DONE')
    return res


def r2c(yc, pred, idx): return float(1 - np.sum((yc[idx] - pred[idx]) ** 2) / np.sum(yc[idx] ** 2))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('OUT'); ap.add_argument('DAT'); ap.add_argument('--phases', default='sample,data,analysis'); a_ = ap.parse_args(); os.makedirs(a_.OUT, exist_ok=True); os.makedirs(a_.DAT, exist_ok=True)
    f, a, bonds, sd, fs, cs, f3 = load_states(); ph = a_.phases.split(',')
    # in-run stopping: cost cap.  cost = NCORES_TOTAL x elapsed while the pool is up (workers exit when STOP appears); on CAP_CORE_H touch STOP and stop
    ncores = float(os.environ.get('NCORES_TOTAL', '0')); cap = float(os.environ.get('CAP_CORE_H', '580')); t_start = time.time()
    def capwatch():
        while True:
            time.sleep(30); h = (time.time() - t_start) / 3600
            if os.environ.get('WS_POOL') and os.path.exists(os.path.join(os.environ['WS_POOL'], 'STOP')): return
            if ncores and ncores * h > cap:
                open(os.path.join(os.environ['WS_POOL'], 'STOP'), 'w').write('cap'); log(f'CAP: {ncores * h:.0f} core-h > {cap:.0f}: STOP written, exiting'); os._exit(7)
    if ncores and os.environ.get('WS_POOL'): threading.Thread(target=capwatch, daemon=True).start()
    pool = PL.Pool(os.environ['WS_POOL'], log=log) if os.environ.get('WS_POOL') else None
    rows4, gid4, rows3, gid3 = None, None, None, None
    if 'sample' in ph: rows4, gid4, rows3, gid3 = phase_sample(a_.OUT, a_.DAT, pool, f, fs, cs, f3)
    else:
        z = np.load(f'{a_.OUT}/pool_psi4.npz'); rows4 = z['rows']; rows3 = np.load(f'{a_.OUT}/pool_psi3.npz')['rows']
    if 'data' in ph: phase_data(a_.OUT, a_.DAT, pool, f, a, bonds, sd, fs, cs, f3, rows4, rows3)
    if pool is not None and 'analysis' in ph: open(os.path.join(os.environ['WS_POOL'], 'STOP'), 'w').write('pool work done'); log('STOP written (analysis is master-only)')
    if 'analysis' in ph: phase_analysis(a_.OUT, a_.DAT, f, a, bonds, sd, fs, cs, f3, rows4, rows3)
    if pool is not None and 'stop' in ph: open(os.path.join(os.environ['WS_POOL'], 'STOP'), 'w').write('done')
    log('R5 DONE')


if __name__ == '__main__': main()
