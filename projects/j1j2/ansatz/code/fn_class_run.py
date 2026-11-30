"""fn_class_run.py MODE OUTDIR : COPY-CLASS FLOOR (STORAGE_PROBLEM.md 'COPY-CLASS FLOOR, REGISTERED'). MODE = check | arms | arm3. Env: FNC_NTHR (matvec threads), FNC_DEADLINE (seconds after start; arm3 stops cleanly).
check : known-case solves, timing of one cold/warm solve and one gradient, finite-difference test of the Hellmann-Feynman gradient (2 random directions, alpha=0 and fixed alpha), writes OUTDIR/check.json.
arms  : arm 0 (w_fit0 itself), arm 1 (MSE head LS, fit0's training rows and weights), arm 2 (K-norm, violated bonds, phi = p_out), arm 2b (same, phi = FN state of T_1 at alpha 0),
        arm 4 (broken: K on kept bonds, phi = p_out); each graded by round_map's line search; T_1 graded as the grader's known case. Writes OUTDIR/arms.json and <arm>_w.npy (65 weights; tables are lB + w@FT, not stored: scratch is at the soft quota).
arm3  : L-BFGS on the exact E_FN of the Lanczos-stepped guide at fixed alpha (alpha re-searched between stages), start = arm 1's w; writes OUTDIR/arm3.json, arm3_w.npy.
All grades use fn_class_lib.Sector.search = round_map.py search() (grid, parabola) on the same operators bond_split.build (sign S_R1)."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.dont_write_bytecode = True
import numpy as np
import bond_split as BS
import fn_class_lib as L
from fn_class_lib import log
MODE, OUT = sys.argv[1], sys.argv[2]; os.makedirs(f'{OUT}/tables', exist_ok=True)
NTHR = int(os.environ.get('FNC_NTHR', '4')); DEADLINE = float(os.environ.get('FNC_DEADLINE', '1e9'))
SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'; C6 = f'{SC}/cycle6f_store'
SR1 = f'{SC}/cycle5_r1/S_R1.npy'; A0 = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/la_table.npy'
N_CHI1 = 8.201789605995676e-07; N_CHI1_A0 = 1.2680948972369304e-06; ALPHA_CHI1 = -0.057591; N_T1 = 5.942835229354337e-07
def jdump(obj, name):
    p = f'{OUT}/{name}'; json.dump(obj, open(p + '.tmp', 'w'), indent=1, default=float); os.replace(p + '.tmp', p)

def setup():
    n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); S = np.load(SR1).astype(np.float64); D = len(n); assert D == 15804956 and n.sum() == 9075135300
    K, Vm, D0 = BS.build(n, S); log(f'built K nnz {K.nnz} Vm nnz {Vm.nnz}')
    sec = L.Sector(n, K, Vm, D0, BS.E0, BS.NS, nthr=NTHR)
    lB = np.load(A0).astype(np.float64); lT = np.load(f'{C6}/map0/lA_next.npy').astype(np.float64); pout = np.load(f'{C6}/map0/p_out.npy').astype(np.float64)
    P = L.read_params(f'{C6}/fit0/fit/params.npz')
    FT, f = L.build_features(n, pout, lB, lT, P); log('features built')
    chi1 = np.load(f'{C6}/fit0/fit/tables/t_R.npy').astype(np.float64)
    rep = float(np.abs(lB + f - chi1).max()); log(f'REPRODUCTION lB + a2 w3 + b3 vs fit0 t_R.npy: max abs diff {rep:.3e}')
    wfit = np.concatenate([P['w3'], [float(P['b3'])]]); assert np.abs(lB + wfit @ FT - chi1).max() < 1e-8
    return sec, FT, lB, lT, pout, wfit, rep, S

def state(sec):  # RSS helper
    import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6

if MODE == 'check':
    sec, FT, lB, lT, pout, wfit, rep, S = setup(); res = dict(reproduction_max_abs=rep, nthr=NTHR, host=os.uname().nodename)
    la = lB + wfit @ FT
    r, v = sec.efn(la, warm=False); res['chi1_alpha0_cold'] = dict(dE_site=r['dE_site'], ref=N_CHI1_A0, rel=r['dE_site'] / N_CHI1_A0 - 1, iters=r['iters'], res=r['res'], sec=r['sec']); log(f'chi_1 alpha0 cold {res["chi1_alpha0_cold"]}')
    E_, d = sec.moments(la); lg = sec.lanc(la, d, ALPHA_CHI1)
    r, v = sec.efn(lg, warm=True); res['chi1_alpha_star_warm'] = dict(dE_site=r['dE_site'], ref=N_CHI1, rel=r['dE_site'] / N_CHI1 - 1, iters=r['iters'], res=r['res'], sec=r['sec']); log(f'chi_1 alpha* warm {res["chi1_alpha_star_warm"]}')
    t = time.time(); r, tt = sec.row_weights(la, ALPHA_CHI1); g = FT @ tt; res['gradient_one_call_sec'] = time.time() - t; res['gradient_solve'] = dict(iters=r['iters'], sec=r['sec'], dE_site=r['dE_site'])
    log(f'gradient call {res["gradient_one_call_sec"]:.1f}s, |g|max {np.abs(g).max():.3e}'); res['maxrss_GB'] = state(sec); jdump(res, 'check.json')
    # finite differences: central, h chosen so the n-weighted rms change of ln chi is 3e-3; 3 random directions per objective (alpha = 0 and fixed alpha); base solve once per alpha
    wv = sec.n * pout ** 2; rng = np.random.default_rng(11); fd = []; la0 = lB + wfit @ FT
    for alpha in (0.0, ALPHA_CHI1):
        r0, t0 = sec.row_weights(la0, alpha, tol=1e-8); g_hf = (FT @ t0) / BS.NS
        g_wrong = (FT @ r0['_asm'](-r0['_term1'] - r0['_term2'])) / BS.NS          # deliberately wrong: sign of the first violated-bond term flipped
        g_alpha0 = None
        if alpha != 0:
            r1, t1 = sec.row_weights(la0, 0.0, tol=1e-8); g_alpha0 = (FT @ t1) / BS.NS   # alpha-0 formula on the alpha != 0 objective (second broken version)
        for k in range(3):
            dw = rng.standard_normal(65); dw[64] = 0.0; dl = dw @ FT; rms = float(np.sqrt((wv * dl * dl).sum())); h = 3e-3 / rms
            Es = []
            for sgn in (+1, -1):
                lap = lB + (wfit + sgn * h * dw) @ FT
                if alpha != 0: _, dd = sec.moments(lap); lg2 = sec.lanc(lap, dd, alpha)
                else: lg2 = lap
                rr, _ = sec.efn(lg2, tol=1e-8, maxit=100); Es.append(rr['E'])
            fdv = (Es[0] - Es[1]) / (2 * h) / BS.NS; hf = float(g_hf @ dw); wr = float(g_wrong @ dw)
            rec = dict(alpha=alpha, direction=k, h=h, rms_dlnchi=rms, HF=hf, FD=fdv, rel=abs(hf - fdv) / abs(fdv), wrong_sign=wr, wrong_sign_rel=abs(wr - fdv) / abs(fdv), E_plus=Es[0], E_minus=Es[1])
            if g_alpha0 is not None: rec.update(broken_alpha0_formula=float(g_alpha0 @ dw), broken_rel=abs(float(g_alpha0 @ dw) - fdv) / abs(fdv))
            fd.append(rec); log(f'FD {rec}'); res['fd'] = fd; jdump(res, 'check.json')
    res['fd_pass'] = bool(all(x['rel'] <= 1e-4 for x in fd)); res['fd_wrong_sign_fails'] = bool(all(x['wrong_sign_rel'] > 1e-3 for x in fd)); res['fd_broken_fails'] = bool(all(x['broken_rel'] > 1e-3 for x in fd if 'broken_rel' in x))
    res['maxrss_GB'] = state(sec); res['status'] = 'DONE'; jdump(res, 'check.json')
    log(f'CHECK DONE fd_pass {res["fd_pass"]} wrong_sign_fails {res["fd_wrong_sign_fails"]} broken_fails {res["fd_broken_fails"]}')

elif MODE == 'arms':
    sec, FT, lB, lT, pout, wfit, rep, S = setup(); n = sec.n; D = sec.D; U = lT - lB; wv = n * pout ** 2; res = dict(reproduction_max_abs=rep, host=os.uname().nodename, arms={}); trm = L.train_rows(D)
    LapV = L.Lap(sec, pout, 'viol'); LapK = L.Lap(sec, pout, 'kept')
    def report(name, w, extra=None):
        la = lB + w @ FT; d = U - w @ FT; rec = dict(w_norm=float(np.linalg.norm(w)), wmse_all=float((wv * d * d).sum() / wv.sum()), wmse_train=float((wv[trm] * d[trm] ** 2).sum() / wv[trm].sum()),
                                                   Q_viol=LapV.quad(d), Q_kept=LapK.quad(d))
        rec.update(sec.search(la, name)); rec['L'] = rec['N'] - N_T1
        if extra: rec.update(extra)
        res['arms'][name] = rec; np.save(f'{OUT}/{name}_w.npy', w); res['maxrss_GB'] = state(sec); jdump(res, 'arms.json')
        log(f'ARM {name}: N {rec["N"]:.7e} alpha {rec["alpha"]} N_alpha0 {rec["N_alpha0"]:.7e} wmse {rec["wmse_all"]:.4e} Q_viol {rec["Q_viol"]:.4e} Q_kept {rec["Q_kept"]:.4e}')
        return rec
    # arm 0: fit0's own head (known case 0.8202)
    r0 = report('arm0_wfit0', wfit); r0['known_rel'] = r0['N'] / N_CHI1 - 1; res['arms']['arm0_wfit0']['known_pass'] = bool(abs(r0['known_rel']) <= 1e-6); jdump(res, 'arms.json')
    # grader known case on the target
    rt = sec.search(lT, 'T1_known'); rt['known_rel'] = rt['N'] / N_T1 - 1; res['T1_known'] = rt; jdump(res, 'arms.json'); log(f'T_1 known case: N {rt["N"]:.7e} rel {rt["known_rel"]:.2e}')
    # arm 1: weighted LS on fit0's training rows with fit0's weights
    A, b = L.wls(FT[:, trm], wv[trm], U[trm]); w1, lam, nd = L.solve_psd(A, b)
    res['arm1_normal'] = dict(cond_full=float(lam.max() / max(lam.min(), 1e-300)), min_eig=float(lam.min()), dropped=nd); jdump(res, 'arms.json')
    report('arm1_mse', w1, dict(rel_wfit_norm=float(np.linalg.norm(w1 - wfit) / np.linalg.norm(wfit))))
    # arm 2 / 4: K-norm
    def knorm(LapX, tag, U=U):
        G = np.empty((65, 65)); t = time.time()
        for k in range(65): G[:, k] = FT @ LapX(FT[k])
        bb = FT @ LapX(U); G = 0.5 * (G + G.T); log(f'{tag}: normal matrix built {time.time() - t:.0f}s')
        Gs = G[:64, :64]; lam = np.linalg.eigvalsh(Gs); sc = 1.0 / np.sqrt(np.diag(Gs)); lam2 = np.linalg.eigvalsh(Gs * sc[:, None] * sc[None, :])
        w64, _, nd = L.solve_psd(Gs, bb[:64]); w = np.concatenate([w64, [0.0]]); d = U - w @ FT; w[64] = float((wv * d).sum() / wv.sum())     # bias: free for Q and for E_FN (gauge); set to the weighted mean
        info = dict(cond=float(lam.max() / lam.min()), cond_diag_scaled=float(lam2.max() / lam2.min()), min_eig=float(lam.min()), max_eig=float(lam.max()), dropped=nd, null_check_bias=float(np.abs(G[:, 64]).max()))
        return w, info
    w2, i2 = knorm(LapV, 'arm2'); res['arm2_normal'] = i2; report('arm2_Knorm_viol', w2, i2)
    w4, i4 = knorm(LapK, 'arm4'); res['arm4_normal'] = i4; report('arm4_broken_Knorm_kept', w4, i4)
    # arm 2b: phi = FN state of H_FN[T_1] at alpha 0 (the literal 'FN state of T_1')
    r, v = sec.efn(lT, warm=False); phi = v / sec.sn; phi = phi / np.sqrt((n * phi * phi).sum()); del v
    Lb = L.Lap(sec, phi, 'viol'); G = np.empty((65, 65))
    for k in range(65): G[:, k] = FT @ Lb(FT[k])
    bb = FT @ Lb(U); G = 0.5 * (G + G.T); w64, _, nd = L.solve_psd(G[:64, :64], bb[:64]); w2b = np.concatenate([w64, [0.0]]); w2b[64] = float((wv * (U - w2b @ FT)).sum() / wv.sum())
    report('arm2b_Knorm_viol_phiT1alpha0', w2b, dict(cond=float(np.linalg.cond(G[:64, :64])), dropped=nd))
    # span control (lead's gate ii): target T' = lB + F w0 inside the class; arms 1 and 2 must recover w0 and N(chi) = N(T') (alpha-0 solves; identical tables => identical energies)
    rng = np.random.default_rng(3); w0 = wfit + 0.05 * rng.standard_normal(65); Up = w0 @ FT; Tp = lB + Up
    A_, b_ = L.wls(FT[:, trm], wv[trm], Up[trm]); w1c, _, _ = L.solve_psd(A_, b_); w2c, _ = knorm(LapV, 'span_arm2', U=Up)
    ctl = dict(w_err_arm1=float(np.abs(w1c[:64] - w0[:64]).max()), w_err_arm2=float(np.abs(w2c[:64] - w0[:64]).max()), table_maxdiff_arm1=float(np.abs(w1c @ FT - Up).max()), table_maxdiff_arm2=float(np.abs((w2c - w0) @ FT - (w2c[64] - w0[64])).max()))
    rT, _ = sec.efn(Tp, warm=False); rc1, _ = sec.efn(lB + w1c @ FT, warm=True); rc2, _ = sec.efn(lB + w2c @ FT, warm=True)
    ctl.update(N_Tprime_alpha0=rT['dE_site'], N_arm1_alpha0=rc1['dE_site'], N_arm2_alpha0=rc2['dE_site'], loss_arm1=rc1['dE_site'] - rT['dE_site'], loss_arm2=rc2['dE_site'] - rT['dE_site'])
    ctl['pass'] = bool(ctl['table_maxdiff_arm1'] < 1e-6 and ctl['table_maxdiff_arm2'] < 1e-6 and abs(ctl['loss_arm1']) <= 5e-9 and abs(ctl['loss_arm2']) <= 5e-9)   # 5e-9/site = 0.005e-6, the grader's own solve noise scale
    res['span_control'] = ctl; log(f'SPAN CONTROL {ctl}')
    res['status'] = 'DONE'; jdump(res, 'arms.json'); log('ARMS DONE')

elif MODE == 'arm3':
    from scipy.optimize import minimize
    import scipy; sec, FT, lB, lT, pout, wfit, rep, S = setup(); n = sec.n
    arms = json.load(open(f'{OUT}/arms.json')); w = np.load(f'{OUT}/arm1_mse_w.npy'); alpha = float(arms['arms']['arm1_mse']['alpha']); STAGES = int(os.environ.get('FNC_STAGES', '2')); PER = int(os.environ.get('FNC_PER_STAGE', '75'))
    ALPHA0_OBJ = os.environ.get('FNC_ALPHA0', '0') == '1'
    if ALPHA0_OBJ: alpha = 0.0
    res = dict(start='arm1_mse', N_arm1=arms['arms']['arm1_mse']['N'], alpha_start=alpha, objective='E_FN[chi(w)] alpha=0' if ALPHA0_OBJ else 'E_FN[lanc(chi(w), alpha)] at fixed alpha, alpha re-searched between stages', log=[], stages=[])
    tag = 'arm3' + ('_a0' if ALPHA0_OBJ else '')
    nev = [0]; hist = []
    def fun(x, alpha):
        la = lB + x @ FT; t = time.time(); r, tt = sec.row_weights(la, alpha); g = (FT @ tt) / BS.NS * 1e6; f = r['dE_site'] * 1e6; nev[0] += 1
        rec = dict(eval=nev[0], N_alpha_e6=f, iters=r['iters'], res=r['res'], sec=time.time() - t, gnorm=float(np.linalg.norm(g))); res['log'].append(rec); log(f'EVAL {rec}')
        return f, g
    class Stop(Exception): pass
    for st in range(STAGES):
        prev = [None]; it = [0]; best = [None, None]
        def cb(xk):
            it[0] += 1; fcur = res['log'][-1]['N_alpha_e6']
            np.save(f'{OUT}/{tag}_w.npy', xk)
            log(f'STEP stage {st} iter {it[0]} N_alpha {fcur:.6f}e-6 (gain {None if prev[0] is None else prev[0] - fcur})')
            if time.time() - T_START > DEADLINE: raise Stop('deadline')
            if prev[0] is not None and prev[0] - fcur < 0.005: raise Stop('gain < 0.005e-6')
            prev[0] = fcur
        T_START = L.T0; why = 'maxiter'
        try:
            o = minimize(fun, w, args=(alpha,), jac=True, method='L-BFGS-B', callback=cb, options=dict(maxiter=PER, maxfun=PER * 3, maxcor=10, ftol=0, gtol=1e-12))
            w = o.x
        except Stop as e:
            why = str(e); w = np.load(f'{OUT}/{tag}_w.npy')
        res['stages'].append(dict(stage=st, alpha=alpha, iters=it[0], stop=why, N_alpha_last=prev[0])); np.save(f'{OUT}/{tag}_w.npy', w); jdump(res, f'{tag}.json')
        if why == 'deadline': break
        if ALPHA0_OBJ: break
        if st + 1 < STAGES:
            g = sec.search(lB + w @ FT, f'{tag}_stage{st}_search'); alpha = float(g['alpha']); res['stages'][-1]['search'] = g; jdump(res, f'{tag}.json')
    la = lB + w @ FT; fin = sec.search(la, f'{tag}_final'); fin['L'] = fin['N'] - N_T1
    res['final'] = fin; res['R'] = (fin['N'] - N_T1) / (N_CHI1 - N_T1); res['n_evals'] = nev[0]; res['maxrss_GB'] = state(sec); res['status'] = 'DONE'; jdump(res, f'{tag}.json'); log(f'ARM3 DONE N {fin["N"]:.7e} R {res["R"]:.3f}')
