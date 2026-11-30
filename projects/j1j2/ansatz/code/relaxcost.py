#!/usr/bin/env python3
"""relaxcost.py: relaxed cost of a wrong sign = deletion of the wrong rows (STORAGE_PROBLEM.md 'RELAXED COST OF A WRONG SIGN, REGISTERED';
docs/theory/2026-11-26_resting_energy.md last sections). Exact CPU evaluation on the 6x6 orbit table, six cases:
  (1) copy S_avg2 x chi_6 vs target T_s2_chi_6 x chi_6   (measured 0.474e-6, c6_signbound/result.json)
  (2-6) copy S x |psi0| vs the exact psi0, S in avg2, seed0, seed1, s2, C  (measured x(S) = E_FN[S|psi0|]-E0, xpsi0/result.json)
Definitions (rotated basis of bond_split: kept bond <=> s_x s_y < 0, H_xy = HW > 0; phi normalised sum_orbits n phi^2 = 1):
  phi    = FN ground state of the TARGET (case 1: H_FN[T x chi_6] by delta0.efn_vec; cases 2-6: the exact psi0, which is the exact FN eigenvector of H_FN[psi0] at E0, checked by residual)
  W_x    = H_xx + v_x - E = D0_x + sum_{y: viol bond of the target at x, incl. self-loop entries as in bond_split.build} HW |a_y|/|a_x| - E,  a = target amplitude,
           E = FN energy of the target (case 1: E of the solve; cases 2-6: E0).  This is the diagonal of H_FN[target] at x minus E (the 'den' of signdepth fJ_of).
  wrong rows: case 1 S != T (as signbound); cases 2-6 wrong_mask of xpsi0 (S != sgn psi0, complemented when it differs on > half of the Born weight).
  P_W    = sum_wrong n phi^2 W_x / 36
  P_born = 4 sum over bonds kept by the target, whose copy-sign differs at exactly one end (signbound case 3), |H| phi_wrongend^2 / 36   (reproduces signbound 'wrong end' 0.614e-6 on case 1)
  also: bare = sum_wrong n phi^2 (dimensionless, not per site), born_smaller/larger/right end (signbound variants), born_allkept (4 sum_{wrong x, all target-kept bonds} n_x |H| phi_x^2 / 36).
usage: relaxcost.py run RUNDIR | gate RUNDIR | smoke RUNDIR (timing of a few chunks)"""
import os, sys, json, time, hashlib
sys.dont_write_bytecode = True
import numpy as np
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
NS = 36
SD = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
RJ = '/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6'
PSI = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz'
P = dict(T=f'{SD}/signdepth/T_s2_chi_6.npy', chi=f'{SD}/ref2hop/NNx/x1/x1fit/tables/t_R.npy', S_avg2=f'{SD}/cycle2_ssign/S_avg2.npy',
         seed0=f'{SD}/signcopy/seed0.npy', seed1=f'{SD}/signcopy/seed1.npy', C=f'{SD}/cycle1/armC/sign_C.npy',
         s2='/project/theorie/a/A.Otaifi/Chatty/runs/compress6/runs/refresh_17409419/s2.npy', psi=PSI)
RES = dict(xpsi0=f'{RJ}/xpsi0/result.json', signbound=f'{RJ}/c6_signbound/result.json')
MD5 = dict(xpsi0='b0f877777518d3e7e375897512373799', signbound='dada31a39af4a9bde997ec2851bb926a')
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 24), b''): h.update(ch)
    return h.hexdigest()

# ---------------------------------------------------------------- toy: leading-order deletion cost of a weakly coupled row
def toy_check():
    """H symmetric, one row x coupled to the rest with strength eps. Delete row x (wall): dE_exact vs phi_x^2 / R_xx, R_xx = sum_{m>0} phi_m(x)^2/(E_m - E).
    Broken: phi_x^2 alone (no resolvent), and phi_x^2 / R_xx with R_xx's sign flipped."""
    rng = np.random.default_rng(11); worst = 0.0; worst_b = []; ok_n = 0
    for trial in range(40):
        n = 30; A = rng.normal(size=(n, n)); H = (A + A.T) / 2; H[np.abs(H) < 0.8] = 0; H = (H + H.T) / 2
        x = 0; eps = 10 ** rng.uniform(-3, -1.7); H[x, :] *= eps; H[:, x] *= eps; H[x, x] = rng.uniform(-1, 1)
        w, U = np.linalg.eigh(H); E = w[0]; phi = U[:, 0]
        keep = np.arange(1, n); E2 = np.linalg.eigvalsh(H[np.ix_(keep, keep)])[0]; dE = E2 - E
        if abs(phi[x]) < 1e-12: continue
        Rxx = (U[x, 1:] ** 2 / (w[1:] - E)).sum()
        pred = phi[x] ** 2 / Rxx; rel = abs(pred / dE - 1); worst = max(worst, rel); ok_n += 1
        worst_b.append((abs(phi[x] ** 2 / dE - 1), abs(-pred / dE - 1)))
    wb = np.array(worst_b)
    return dict(instances=ok_n, worst_rel_err_phi2_over_Rxx=worst, median_rel_err_bare_phi2=float(np.median(wb[:, 0])), median_rel_err_sign_flipped=float(np.median(wb[:, 1])),
                passed=bool(ok_n > 20 and worst < 0.05 and np.median(wb[:, 0]) > 0.3 and np.median(wb[:, 1]) > 1.5))

# ---------------------------------------------------------------- the table job
GL = {}
def _w(i0): return GL['work'](i0)
KEYS = ['PW', 'bare', 'born_wrong', 'born_right', 'born_small', 'born_large', 'born_allkept', 'nwrong', 'n_c3_bonds', 'Wmin_wrong', 'nWbad_wrong']
def new_c(): return {k: 0.0 for k in KEYS}

def run(RUN, smoke=False):
    import multiprocessing as mp
    import bond_split as BS
    import delta0 as D0M
    os.makedirs(RUN, exist_ok=True); OUT = f'{RUN}/result.json' if not smoke else f'{RUN}/smoke.json'
    res = dict(job=os.environ.get('SLURM_JOB_ID'), host=os.uname().nodename, status='RUNNING', smoke=smoke, inputs={k: md5(p) for k, p in P.items()}, code_sha256=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest())
    def dump(): res['sec'] = time.time() - T0; json.dump(res, open(OUT + '.tmp', 'w'), indent=1, default=float); os.replace(OUT + '.tmp', OUT)
    res['result_md5'] = {k: md5(p) for k, p in RES.items()}
    assert all(res['result_md5'][k] == MD5[k] for k in MD5), res['result_md5']
    xp = json.load(open(RES['xpsi0'])); sb = json.load(open(RES['signbound']))
    res['measured_src'] = dict(case1=('c6_signbound/result.json measured.loss', sb['measured']['loss']),
                               **{nm: (f'xpsi0/result.json {k}.{nm}.x', (xp['signs'].get(nm) or xp['known'].get(nm))['x']) for k, nm in (('signs', 'S_avg2'), ('signs', 'seed0'), ('signs', 'seed1'), ('known', 's2'), ('signs', 'C'))})
    res['x_T_chi_6'] = xp['known']['T_s2_chi_6']['x']
    D1src = xp['D']; res['D1_src'] = {nm: D1src[nm]['all']['D1']['total'] for nm in ('S_avg2', 'seed0', 'seed1', 'C')}; res['D1_src']['s2'] = D1src['s2_vs_T']['D1']['total']
    res['D1_def'] = 'xpsi0/result.json D.<name>.all.D1.total (s2: D.s2_vs_T.D1.total); first-order flip energy e*_x of the rows where the copy differs from T_s2_chi_6 (gauge-fixed), NOT from sgn psi0'
    res['toy'] = toy_check(); dump(); log(f'toy {res["toy"]}')
    if not res['toy']['passed']: res['status'] = 'TOY FAILED'; dump(); sys.exit(2)
    n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); D = len(n); assert n.sum() == 9075135300
    sT = np.load(P['T']).astype(np.float64); la = np.load(P['chi']).astype(np.float64)
    z = np.load(PSI); amp = z['amp'].astype(np.float64); assert np.array_equal(z['orbit'].astype(np.float64), n) and abs(float(z['E0']) - BS.E0) < 1e-9; del z
    apsi = np.abs(amp); sg_psi = np.sign(amp); assert (apsi > 0).all(); w_psi = n * apsi ** 2; w_psi /= w_psi.sum()
    phiP = apsi / np.sqrt((n * apsi ** 2).sum())
    # ---- target T: phi = FN ground state of T x chi_6, E its FN energy
    if not smoke:
        t = time.time(); K, Vm, D0 = BS.build(n, sT); log(f'built K,Vm for T {time.time() - t:.0f}s')
        t = time.time(); r, v = D0M.efn_vec(K, Vm, D0, n, la, tol=1e-9, maxit=200); del K, Vm; import gc; gc.collect()
        res['F_t_mine'] = dict(dE_site=r['dE_site'], E=r['E'], res=r['res'], iters=r['iters'], rel_vs_signbound=abs(r['dE_site'] / sb['F_t_mine']['dE_site'] - 1), sec=time.time() - t); dump()
        phiT = np.abs(v) / np.sqrt(n); phiT /= np.sqrt((n * phiT ** 2).sum()); del v; ET = r['E']
    else:
        phiT = phiP.copy(); ET = BS.E0; res['F_t_mine'] = dict(smoke=True)
    aT = BS.guide(la, n)
    # ---- copies (gauge-fixed) and wrong masks
    def wrong_psi(S):   # xpsi0.wrong_mask
        d = S != sg_psi
        return ~d if w_psi[d].sum() > 0.5 else d
    cp = {nm: np.load(P[nm]).astype(np.float64) for nm in ('S_avg2', 'seed0', 'seed1', 's2', 'C')}
    for S in cp.values(): assert set(np.unique(S)) == {-1.0, 1.0}
    dd = sT != cp['S_avg2']; assert dd.sum() < 0.5 * D     # case 1: raw gauge as signbound
    rng = np.random.default_rng(3); fl = rng.random(D) < 0.01
    CASES = {  # name: (target tag, wrong mask)
        'case1_avg2_vs_T': ('T', dd), 'case2_avg2': ('P', wrong_psi(cp['S_avg2'])), 'case3_seed0': ('P', wrong_psi(cp['seed0'])), 'case4_seed1': ('P', wrong_psi(cp['seed1'])),
        'case5_s2': ('P', wrong_psi(cp['s2'])), 'case6_C': ('P', wrong_psi(cp['C'])),
        'known_copy_eq_target_T': ('T', np.zeros(D, bool)), 'known_copy_eq_target_P': ('P', np.zeros(D, bool)),
        'ctl_1pct_flips_T': ('T', fl), 'ctl_1pct_flips_P': ('P', fl)}
    res['wrong_rows'] = {k: int(v.sum()) for k, (_, v) in CASES.items()}
    res['wrong_born_weight_psi0'] = {k: float(w_psi[v].sum()) for k, (_, v) in CASES.items() if k.startswith('case') and k != 'case1_avg2_vs_T'}
    TG = {'T': dict(sig=sT, a=aT, phi=phiT, E=ET), 'P': dict(sig=sg_psi, a=apsi, phi=phiP, E=BS.E0)}
    t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); HW = BS.HW; JW = BS.JW
    R = 8192; NCH = (D + R - 1) // R
    def work(i0):
        i1 = min(D, i0 + R); tt_ = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); valid = tt_ >= 0; tt = np.where(valid, tt_, 0)
        d0 = 27.0 - 0.5 * (valid * JW[None, :]).sum(1); rr, kk = np.nonzero(valid); x = rr + i0; y = tt[rr, kk]; H = HW[kk]; nx = n[x]; out = {}
        for tag, g in TG.items():
            sig, a, phi, E = g['sig'], g['a'], g['phi'], g['E']
            ss = sig[i0:i1, None] * sig[tt]; blk = valid & (ss > 0); kept = valid & (ss < 0)
            VA = (blk * HW[None, :] * (a[tt] / a[i0:i1, None])).sum(1); W = d0 + VA - E
            resid = W * phi[i0:i1] - (kept * HW[None, :] * phi[tt]).sum(1)
            out[f'resid_{tag}'] = float((n[i0:i1] * resid ** 2).sum()); out[f'Wmin_{tag}'] = float(W.min()); out[f'nWbad_{tag}'] = int((W <= 0).sum())
            kt = sig[x] * sig[y] < 0; px = phi[x]; py = phi[y]
            for nm, (tg, wr) in CASES.items():
                if tg != tag: continue
                c = new_c(); wrc = wr[i0:i1]
                c['PW'] = float((n[i0:i1] * phi[i0:i1] ** 2 * W * wrc).sum()); c['bare'] = float((n[i0:i1] * phi[i0:i1] ** 2 * wrc).sum()); c['nwrong'] = int(wrc.sum())
                if wrc.any():
                    c['Wmin_wrong'] = float(W[wrc].min()); c['nWbad_wrong'] = int((W[wrc] <= 0).sum())
                    wrx = wr[x]; wry = wr[y]; c3 = kt & (wrx != wry); m = 0.5 * nx   # copy-violating, target-kept bond: exactly one end is wrong (copy sign = target sign flipped on wrong rows)
                    pw = np.where(wrx, px, py); pr = np.where(wrx, py, px)
                    c['born_wrong'] = float((m * 4 * H * pw ** 2 * c3).sum()); c['born_right'] = float((m * 4 * H * pr ** 2 * c3).sum())
                    c['born_small'] = float((m * 4 * H * np.minimum(px, py) ** 2 * c3).sum()); c['born_large'] = float((m * 4 * H * np.maximum(px, py) ** 2 * c3).sum())
                    c['born_allkept'] = float((nx * 4 * H * px ** 2 * (kt & wrx)).sum()); c['n_c3_bonds'] = int(c3.sum())
                    c['Wmin_wrong'] = float(W[wrc].min())
                out[nm] = c
        return out
    GL['work'] = work
    def merge(parts):
        tot = {}
        for p in parts:
            for k, v_ in p.items():
                if isinstance(v_, dict):
                    d = tot.setdefault(k, {})
                    for kk_, vv in v_.items(): d[kk_] = min(d.get(kk_, 1e300), vv) if kk_.startswith('Wmin') else d.get(kk_, 0) + vv
                else: tot[k] = min(tot.get(k, 1e300), v_) if k.startswith('Wmin') else tot.get(k, 0) + v_
        return tot
    log('streaming'); t = time.time(); ctx = mp.get_context('fork'); nproc = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    chunks = list(range(0, D, R)); chunks = chunks[:nproc * 6] if smoke else chunks
    with ctx.Pool(nproc) as pool:
        parts = []
        for i, o in enumerate(pool.imap(_w, chunks, chunksize=4)):
            parts.append(o)
            if i % 100 == 0: log(f'chunk {i}/{len(chunks)}')
            if len(parts) >= 200: parts = [merge(parts)]
    tot = merge(parts); res['stream_sec'] = time.time() - t; res['n_chunks_done'] = len(chunks); res['n_chunks_total'] = NCH
    if smoke:
        res['status'] = 'SMOKE'; res['sec_per_chunk_wall'] = res['stream_sec'] / len(chunks); res['est_full_stream_sec'] = res['stream_sec'] / len(chunks) * NCH; dump(); log(f'SMOKE {res["sec_per_chunk_wall"]:.3f} s/chunk wall, full {res["est_full_stream_sec"]:.0f}s'); return
    res['residual'] = {tg: dict(rms=float(np.sqrt(tot[f'resid_{tg}'])), Wmin=tot[f'Wmin_{tg}'], nWbad=tot[f'nWbad_{tg}']) for tg in TG}
    f = 1.0 / NS; cases = {}
    for nm, (tg, wr) in CASES.items():
        c = tot[nm]; cases[nm] = dict(target=tg, n_wrong_rows=int(c['nwrong']), bare_n_phi2_wrong=c['bare'], P_W_site=c['PW'] * f, W_mean_wrong=(c['PW'] / c['bare'] if c['bare'] > 0 else None), Wmin_wrong=c['Wmin_wrong'] if c['nwrong'] else None, n_W_nonpositive_wrong=int(c['nWbad_wrong']),
                                      P_born_site=c['born_wrong'] * f, born_right_end_site=c['born_right'] * f, born_smaller_end_site=c['born_small'] * f, born_larger_end_site=c['born_large'] * f, born_allkept_site=c['born_allkept'] * f, n_case3_bonds=int(c['n_c3_bonds']))
    c1 = cases['case1_avg2_vs_T']; ms = {nm: res['measured_src'][nm][1] for nm in res['measured_src']}
    names = {'case1_avg2_vs_T': 'case1', 'case2_avg2': 'S_avg2', 'case3_seed0': 'seed0', 'case4_seed1': 'seed1', 'case5_s2': 's2', 'case6_C': 'C'}
    for nm, short in names.items():
        c = cases[nm]; c['measured_site'] = ms[short]; c['D1_site'] = res['D1_src'].get(short)
        c['ratio_meas_over_P_W'] = c['measured_site'] / c['P_W_site']; c['ratio_meas_over_P_born'] = c['measured_site'] / c['P_born_site']
        c['ratio_meas_over_bare_per_site'] = c['measured_site'] / (c['bare_n_phi2_wrong'] * f) if c['bare_n_phi2_wrong'] else None
        if c['D1_site']: c['ratio_meas_over_D1'] = c['measured_site'] / c['D1_site']; c['ratio_meas_minus_xT_over_D1'] = (c['measured_site'] - res['x_T_chi_6']) / c['D1_site']
    res['cases'] = cases; res['status'] = 'DONE'; dump()
    log('DONE ' + json.dumps({nm: dict(meas=cases[nm]['measured_site'], P_W=cases[nm]['P_W_site'], P_born=cases[nm]['P_born_site']) for nm in names})); log('VERDICT_RELAXCOST DONE')

def gate(RUN):
    d = json.load(open(f'{RUN}/result.json')); ok = True; msgs = []
    def chk(name, cond, info=''):
        nonlocal ok; ok &= bool(cond); msgs.append(f'GATE {"PASS" if cond else "FAIL"} {name} {info}')
    chk('status DONE', d.get('status') == 'DONE', d.get('status'))
    if d.get('status') != 'DONE': print('\n'.join(msgs)); sys.exit(1)
    sb = json.load(open(RES['signbound']))['broken_born_site']; C = d['cases']
    chk('toy deletion cost phi^2/R_xx; bare phi^2 and sign-flipped versions fail', d['toy']['passed'], str({k: d['toy'][k] for k in ('worst_rel_err_phi2_over_Rxx', 'median_rel_err_bare_phi2', 'median_rel_err_sign_flipped')}))
    chk('F[T x chi_6] solve = signbound solve (rel 1e-6)', d['F_t_mine']['rel_vs_signbound'] < 1e-6, f'{d["F_t_mine"]["rel_vs_signbound"]:.2e}')
    for tg in ('T', 'P'): chk(f'FN eigen-residual of phi with W-diagonal, target {tg} (rms < 1e-8; psi0 < 1e-10)', d['residual'][tg]['rms'] < (1e-8 if tg == 'T' else 1e-10), f'rms {d["residual"][tg]["rms"]:.2e} Wmin {d["residual"][tg]["Wmin"]:.3f}')
    c1 = C['case1_avg2_vs_T']
    chk('case 1 P_born wrong-end = signbound 0.6140e-6 (rel 1e-6)', abs(c1['P_born_site'] / sb['case3_with_4H_phi2_wrong_end'] - 1) < 1e-6, f'{c1["P_born_site"] * 1e6:.6f}e-6 vs {sb["case3_with_4H_phi2_wrong_end"] * 1e6:.6f}e-6')
    chk('case 1 smaller end = signbound 0.5529e-6 (rel 1e-6)', abs(c1['born_smaller_end_site'] / sb['case3_with_4H_phi2_smaller_end'] - 1) < 1e-6, f'{c1["born_smaller_end_site"] * 1e6:.6f}e-6')
    chk('BROKEN larger end reproduces signbound ~1503e-6 and is >1000x the measured', abs(c1['born_larger_end_site'] / sb['case3_with_4H_phi2_larger_end'] - 1) < 1e-6 and c1['born_larger_end_site'] > 1000 * c1['measured_site'], f'{c1["born_larger_end_site"] * 1e6:.2f}e-6')
    chk('case 1 bare sum n phi^2 wrong = signbound 0.3786e-6', abs(c1['bare_n_phi2_wrong'] / sb['wrong_row_Born_weight_n_phi2'] - 1) < 1e-6, f'{c1["bare_n_phi2_wrong"]:.6e}')
    for k in ('known_copy_eq_target_T', 'known_copy_eq_target_P'):
        v = C[k]; chk(f'known {k}: empty wrong set and all predictions 0', v['n_wrong_rows'] == 0 and v['P_W_site'] == 0 and v['P_born_site'] == 0 and v['bare_n_phi2_wrong'] == 0)
    for k in ('ctl_1pct_flips_T', 'ctl_1pct_flips_P'):
        v = C[k]; chk(f'control {k}: 1% random flips give nonzero P_W and P_born', v['P_W_site'] > 0 and v['P_born_site'] > 0, f'P_W {v["P_W_site"]:.3e} P_born {v["P_born_site"]:.3e}')
    chk('W > 0 on all wrong rows of the six cases', all(C[k]['n_W_nonpositive_wrong'] == 0 for k in C if k.startswith('case')), str({k: C[k]['Wmin_wrong'] for k in C if k.startswith('case')}))
    names = [k for k in C if k.startswith('case')]
    msgs.append('GATE INFO per case (1e-6/site): ' + ' | '.join(f'{k}: meas {C[k]["measured_site"] * 1e6:.4f} P_W {C[k]["P_W_site"] * 1e6:.4f} P_born {C[k]["P_born_site"] * 1e6:.4f} r_W {C[k]["ratio_meas_over_P_W"]:.3f} r_born {C[k]["ratio_meas_over_P_born"]:.3f}' for k in names))
    rw = [C[k]['ratio_meas_over_P_W'] for k in names]; rb = [C[k]['ratio_meas_over_P_born'] for k in names]
    msgs.append(f'GATE INFO bar (not pass/fail of the gate): P_W within 2x on all six = {all(0.5 <= r <= 2 for r in rw)}; P_born within 2x on all six = {all(0.5 <= r <= 2 for r in rb)}')
    print('\n'.join(msgs)); print('GATE ' + ('ALL PASS' if ok else 'FAILED')); sys.exit(0 if ok else 1)

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'run': run(sys.argv[2])
    elif cmd == 'smoke': run(sys.argv[2], smoke=True)
    else: gate(sys.argv[2])
