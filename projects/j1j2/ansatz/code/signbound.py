#!/usr/bin/env python3
"""signbound.py: per-bond signed-copy bound on F[b] - F[t] (docs/theory/2026-11-26_resting_energy.md 'WHAT A SIGNED COPY MUST GET RIGHT'),
evaluated exactly on the 6x6 orbit table for the stored-sign arm of cycle2_ssign (copy b = S_avg2 x chi_6, target t = T[s2,chi_6] x chi_6).
usage: signbound.py run RUNDIR     (CPU job: toy self-test, FN solve of t, streamed bond sums, result.json)
       signbound.py gate RUNDIR    (reads result.json, checks known cases / toy / bars, prints GATE lines, exit 1 on failure)
Definitions are those of docs/theory/checks/2026-11-30_signed_copy_bound.py (kept: psi_x H_xy psi_y < 0; r = |psi_y/psi_x|):
  case 2 viol/viol : |H| [ (rb-rt) phi_x^2 + (1/rb-1/rt) phi_y^2 ]
  case 3 kept(t) -> viol(b) : |H| ( sqrt(rb) phi_x + phi_y/sqrt(rb) )^2   (>= 4 w)
  case 4 viol(t) -> kept(b) : -|H| ( sqrt(rt) phi_x - phi_y/sqrt(rt) )^2   (<= 0)
  case 1 kept/kept : 0.   w = |H| phi_x phi_y, phi = |ground state of H_FN[t]| per configuration (sum_orbits n phi^2 = 1).
Orbit bookkeeping as bond_split.cost_pass: total = 0.5 sum_r n_r sum_columns(...); per site = total / 36.  Rotated basis: kept <=> s_x s_y < 0."""
import os, sys, json, time, hashlib
sys.dont_write_bytecode = True
import numpy as np
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
NS = 36
KAPPAS = (3.0, 4.0)

# ---------------------------------------------------------------- core (vectorised over bonds)
def terms(H, kt, kb, rt, rb, px, py):
    """per-bond case terms (arrays); H = |H_xy| >= 0, kt/kb bool (kept in target/copy), r = |psi_y/psi_x|, p = phi."""
    c2 = np.where(~kt & ~kb, H * ((rb - rt) * px ** 2 + (1 / rb - 1 / rt) * py ** 2), 0.0)
    srb = np.sqrt(rb); srt = np.sqrt(rt)
    c3 = np.where(kt & ~kb, H * (srb * px + py / srb) ** 2, 0.0)
    c4 = np.where(~kt & kb, -H * (srt * px - py / srt) ** 2, 0.0)
    return c2, c3, c4

def direct_v(H, kept, r, px, py, sig):
    """Rayleigh-quotient contribution of a bond (ordered pair x->y, weight 0.5 n_x) for the SIGNED trial Phi = sign(t) phi (the toy's Phi):
    kept hop 2 H_xy Phi_x Phi_y = 2 H sig px py with sig = sign(t_x) sign(t_y) (H_xy > 0 in the S^z basis); violating H (r px^2 + py^2/r)."""
    return np.where(kept, 2 * H * sig * px * py, H * (r * px ** 2 + py ** 2 / r))

def new_acc():
    keys = ['c1', 'c2', 'c3', 'c4', 'W3', 'W4', 'born_small', 'born_large', 'born_wrong_end', 'born_right_end', 'direct', 'maxbond_res', 'maxbond_scale']
    a = {k: 0.0 for k in keys}
    for k in KAPPAS: a[f'c2cap{k:g}'] = 0.0; a[f'c3cap{k:g}'] = 0.0; a[f'c3ncap{k:g}'] = 0
    a.update(n2=0, n3=0, n4=0); return a

def accumulate(acc, m, H, kt, kb, rt, rb, px, py, sig, wrong_x=None):
    """add weighted sums to acc (dict of floats). m = 0.5 n_x per bond."""
    c2, c3, c4 = terms(H, kt, kb, rt, rb, px, py); w = H * px * py
    acc['c2'] += float((m * c2).sum()); acc['c3'] += float((m * c3).sum()); acc['c4'] += float((m * c4).sum())
    m2 = ~kt & ~kb; m3 = kt & ~kb; m4 = ~kt & kb
    for k in KAPPAS:
        acc[f'c2cap{k:g}'] += float((m * np.minimum(c2, k * w) * m2).sum())
        acc[f'c3cap{k:g}'] += float((m * np.minimum(c3, k * w) * m3).sum())
        acc[f'c3ncap{k:g}'] += int(((c3 > k * w) & m3).sum())
    acc['W3'] += float((m * w * m3).sum()); acc['W4'] += float((m * w * m4).sum())
    acc['n2'] += int(m2.sum()); acc['n3'] += int(m3.sum()); acc['n4'] += int(m4.sum())
    if wrong_x is not None:
        pw = np.where(wrong_x, px, py); pr = np.where(wrong_x, py, px)
        acc['born_wrong_end'] += float((m * 4 * H * pw ** 2 * m3).sum()); acc['born_right_end'] += float((m * 4 * H * pr ** 2 * m3).sum())
    acc['born_small'] += float((m * 4 * H * np.minimum(px, py) ** 2 * m3).sum()); acc['born_large'] += float((m * 4 * H * np.maximum(px, py) ** 2 * m3).sum())
    dv = direct_v(H, kb, rb, px, py, sig) - direct_v(H, kt, rt, px, py, sig)
    acc['direct'] += float((m * dv).sum()); acc['maxbond_res'] = max(acc['maxbond_res'], float(np.abs(c2 + c3 + c4 - dv).max(initial=0.0)))
    acc['maxbond_scale'] = max(acc['maxbond_scale'], float(np.abs(dv).max(initial=0.0)))

# ---------------------------------------------------------------- toy cross-check (reference = toy's own bound_terms, copied verbatim)
def toy_check():
    def hfn(H, psi):
        n = len(psi); Hf = np.diag(np.diag(H)).astype(float)
        for x in range(n):
            for y in range(x + 1, n):
                h = H[x, y]
                if h == 0: continue
                if psi[x] * h * psi[y] < 0: Hf[x, y] = Hf[y, x] = h
                else: Hf[x, x] += abs(h) * abs(psi[y] / psi[x]); Hf[y, y] += abs(h) * abs(psi[x] / psi[y])
        return Hf
    def gs(Hf):
        w, U = np.linalg.eigh(Hf); return w[0], U[:, 0]
    def bound_terms(H, t, b, Phi, flip_D=1.0):
        n = len(t); B = C = Dd = 0.0; phi = np.abs(Phi)
        for x in range(n):
            for y in range(x + 1, n):
                h = H[x, y]
                if h == 0: continue
                kt_ = t[x] * h * t[y] < 0; kb_ = b[x] * h * b[y] < 0
                rt_ = abs(t[y] / t[x]); rb_ = abs(b[y] / b[x]); a = abs(h)
                if (not kt_) and (not kb_): B += a * ((rb_ - rt_) * phi[x] ** 2 + (1 / rb_ - 1 / rt_) * phi[y] ** 2)
                elif kt_ and (not kb_): C += a * (np.sqrt(rb_) * phi[x] + phi[y] / np.sqrt(rb_)) ** 2
                elif (not kt_) and kb_: Dd += -flip_D * a * (np.sqrt(rt_) * phi[x] - phi[y] / np.sqrt(rt_)) ** 2
        return B, C, Dd
    rng = np.random.default_rng(7); worst_cf = 0.0; worst_dir = 0.0; nfl = 0; viol = 0; broken_fail = 0; tot = 0
    for trial in range(120):
        n = 24; A = rng.normal(size=(n, n)); H = (A + A.T) / 2; H[rng.random((n, n)) < 0.6] = 0; H = np.triu(H, 1); H = H + H.T; np.fill_diagonal(H, rng.normal(size=n))
        t = rng.normal(size=n); t[np.abs(t) < 0.05] = 0.05; scale = rng.choice([0.02, 0.1, 0.3, 1.0])
        b = t + scale * rng.normal(size=n) * np.abs(t) ** rng.choice([0.0, 1.0]); b[np.abs(b) < 1e-3] = 1e-3
        Ft, Phi = gs(hfn(H, t)); Fb, _ = gs(hfn(H, b)); phi = np.abs(Phi)
        ref = bound_terms(H, t, b, Phi); refb = bound_terms(H, t, b, Phi, flip_D=-1.0)
        xs, ys = np.nonzero(np.triu(H != 0, 1)); h = H[xs, ys]
        kt = t[xs] * h * t[ys] < 0; kb = b[xs] * h * b[ys] < 0
        c2, c3, c4 = terms(np.abs(h), kt, kb, np.abs(t[ys] / t[xs]), np.abs(b[ys] / b[xs]), phi[xs], phi[ys])
        mine = (c2.sum(), c3.sum(), c4.sum()); worst_cf = max(worst_cf, max(abs(a_ - b_) for a_, b_ in zip(mine, ref)))
        direct = Phi @ hfn(H, b) @ Phi - Ft; worst_dir = max(worst_dir, abs(sum(mine) - direct))
        tot += 1; nfl += int((np.sign(t) != np.sign(b)).sum() > 0); viol += int((Fb - Ft) > sum(mine) + 1e-10)
        broken_fail += int(abs((refb[0] + refb[1] + refb[2]) - direct) > 1e-8 or (Fb - Ft) > sum(refb) + 1e-10)
    return dict(instances=tot, with_sign_changes=nfl, max_diff_vs_toy_bound_terms=worst_cf, max_diff_vs_direct_rayleigh=worst_dir, bound_violated=viol,
                broken_D_sign_flipped_detected=broken_fail, passed=bool(worst_cf < 1e-12 and worst_dir < 1e-9 and viol == 0 and broken_fail > 0))

# ---------------------------------------------------------------- the table job
GL = {}
def _w(i0): return GL['work'](i0)
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 24), b''): h.update(ch)
    return h.hexdigest()

def run(RUN):
    import multiprocessing as mp
    import bond_split as BS
    import delta0 as D0M
    os.makedirs(RUN, exist_ok=True); OUT = f'{RUN}/result.json'
    SD = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
    P = dict(T=f'{SD}/signdepth/T_s2_chi_6.npy', S=f'{SD}/cycle2_ssign/S_avg2.npy', chi=f'{SD}/ref2hop/NNx/x1/x1fit/tables/t_R.npy',
             c2=f'/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/cycle2_ssign/result.json')
    res = dict(job=os.environ.get('SLURM_JOB_ID'), host=os.uname().nodename, status='RUNNING', inputs={k: md5(p) for k, p in P.items()}, code_sha256=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest())
    def dump(): res['sec'] = time.time() - T0; json.dump(res, open(OUT + '.tmp', 'w'), indent=1, default=float); os.replace(OUT + '.tmp', OUT)
    assert res['inputs']['c2'] == 'e11fb334bbeba961e2d719ec21302095' and res['inputs']['S'].startswith('dbe7160e') and res['inputs']['T'].startswith('c1187fc6')
    c2 = json.load(open(P['c2'])); S_r = c2['arms']['S']['rounds'][0]; K_r = c2['arms']['K']['rounds'][0]
    res['measured'] = dict(F_b_key='result.json arms.S.rounds[0].E_FN_alpha0', F_b=S_r['E_FN_alpha0'], F_t_key='result.json arms.K.rounds[0].E_FN_alpha0 (= cycle1 arm A round 0)', F_t=K_r['E_FN_alpha0'],
                           loss=S_r['E_FN_alpha0'] - K_r['E_FN_alpha0'], N_b_key='arms.S.rounds[0].N', N_b=S_r['N'], N_t_key='arms.K.rounds[0].N', N_t=K_r['N'], loss_at_best_alpha=S_r['N'] - K_r['N'])
    res['toy'] = toy_check(); dump(); log(f'toy {res["toy"]}')
    if not res['toy']['passed']: res['status'] = 'TOY FAILED'; dump(); sys.exit(2)
    n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); D = len(n); assert n.sum() == 9075135300
    sT = np.load(P['T']).astype(np.float64); sS = np.load(P['S']).astype(np.float64); la = np.load(P['chi']).astype(np.float64)
    assert set(np.unique(sT)) == {-1.0, 1.0} and set(np.unique(sS)) == {-1.0, 1.0}
    res['n_sign_diff_rows'] = int((sT != sS).sum()); res['n_sign_diff_orbit_weight_frac'] = float(n[sT != sS].sum() / n.sum())
    # --- phi: exact FN ground state of t = T x chi_6 (grader's solver delta0.efn_vec, tol 1e-9, 4+ cpus)
    t = time.time(); K, Vm, D0 = BS.build(n, sT); log(f'built K,Vm for T {time.time() - t:.0f}s')
    t = time.time(); r, v = D0M.efn_vec(K, Vm, D0, n, la, tol=1e-9, maxit=200); del K, Vm; import gc; gc.collect()
    res['F_t_mine'] = dict(dE_site=r['dE_site'], E=r['E'], res=r['res'], iters=r['iters'], rel_vs_recorded=abs(r['dE_site'] / K_r['E_FN_alpha0'] - 1), sec=time.time() - t); dump(); log(f'F[t] mine {r["dE_site"]:.9e} recorded {K_r["E_FN_alpha0"]:.9e} res {r["res"]:.1e} it {r["iters"]}')
    phi = np.abs(v) / np.sqrt(n); phi /= np.sqrt((n * phi ** 2).sum()); del v
    a_t = BS.guide(la, n)                                   # as the FN solver: exp(la - max)/norm, floored 1e-15
    rng = np.random.default_rng(3)
    # variants evaluated on the first NV rows only (known cases, controls): (sign copy, amplitude copy)
    NV = 1_500_000
    noise_a = np.exp(0.3 * rng.standard_normal(D)); fl = rng.random(D) < 0.01; s_noise = np.where(fl, -sT, sT)
    VAR = {'copy_eq_target': (sT, a_t), 'copy_eq_const_x_target': (sT, 7.3 * a_t), 'copy_eq_minus_target': (-sT, a_t),
           'ctl_amp_noise': (sT, a_t * noise_a), 'ctl_sign_flips_1pct': (s_noise, a_t), 'ctl_both': (s_noise, a_t * noise_a)}
    t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); HW = BS.HW; JW = BS.JW
    R = 8192
    def work(i0):
        i1 = min(D, i0 + R)
        tt_ = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); valid = tt_ >= 0; tt = np.where(valid, tt_, 0)
        rr, kk = np.nonzero(valid); x = rr + i0; y = tt[rr, kk]; H = HW[kk]; m = 0.5 * n[x]; px = phi[x]; py = phi[y]
        d0 = 27.0 - 0.5 * (valid * JW[None, :]).sum(1)
        out = {}
        kt = sT[x] * sT[y] < 0; rt = a_t[y] / a_t[x]
        # F[t] check: <phi|H_FN[t]|phi> = sum n D0 phi^2 + 0.5 sum_r n_r sum_cols v_t
        out['Rt'] = float((n[i0:i1] * d0 * phi[i0:i1] ** 2).sum() + (m * direct_v(H, kt, rt, px, py, sT[x] * sT[y])).sum())
        a = new_acc(); kb = sS[x] * sS[y] < 0; accumulate(a, m, H, kt, kb, rt, rt, px, py, sT[x] * sT[y], sS[x] != sT[x]); out['main'] = a
        # per-config wrong-sign Born weight under phi (sum n phi^2 over rows where S != T)
        out['wrong_born_phi'] = float((n[i0:i1] * phi[i0:i1] ** 2 * (sT[i0:i1] != sS[i0:i1])).sum())
        # divergent-bond bookkeeping for case 3: share of c3 above kappa w from bonds where phi ratio is far from r
        if i0 < NV:
            sel = x < NV
            for name, (sb, ab) in VAR.items():
                a = new_acc(); accumulate(a, m[sel], H[sel], kt[sel], (sb[x[sel]] * sb[y[sel]] < 0), rt[sel], ab[y[sel]] / ab[x[sel]], px[sel], py[sel], (sT[x] * sT[y])[sel]); out[name] = a
        return out
    GL['work'] = work
    def merge(parts):
        tot = {}
        for p in parts:
            for k, v_ in p.items():
                if isinstance(v_, dict):
                    d = tot.setdefault(k, {})
                    for kk_, vv in v_.items(): d[kk_] = max(d.get(kk_, 0.0), vv) if kk_.startswith('maxbond') else d.get(kk_, 0) + vv
                else: tot[k] = tot.get(k, 0.0) + v_
        return tot
    log('streaming bond sums'); t = time.time()
    ctx = mp.get_context('fork'); nproc = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    with ctx.Pool(nproc) as pool:
        parts = []
        for i, o in enumerate(pool.imap(_w, range(0, D, R), chunksize=4)):
            parts.append(o)
            if i % 100 == 0: log(f'chunk {i}/{(D + R - 1) // R}')
            if len(parts) >= 200: parts = [merge(parts)]
    tot = merge(parts); res['stream_sec'] = time.time() - t
    # ------------------------------------------------------------ report (per site, units 1e-6)
    E0 = BS.E0; Et_dir = tot['Rt']
    res['Rayleigh_Ht_phi_vs_solver'] = dict(R_t_dE_site=(Et_dir - E0) / NS, solver_dE_site=r['dE_site'], abs_diff_site=abs((Et_dir - E0) / NS - r['dE_site']), rel=abs((Et_dir - E0) / NS / r['dE_site'] - 1))
    m_ = tot['main']; f = 1.0 / NS
    c2s, c3s, c4s = m_['c2'] * f, m_['c3'] * f, m_['c4'] * f
    res['sums_site'] = dict(case1_kept_kept=0.0, case2_viol_viol=c2s, case3_kept_to_viol=c3s, case4_viol_to_kept=c4s, bound=c2s + c3s + c4s,
                            direct_rayleigh_diff=m_['direct'] * f, max_bond_residual_closed_vs_direct=m_['maxbond_res'], max_bond_scale=m_['maxbond_scale'],
                            lower_bound_case3_4W=4 * m_['W3'] * f, W3_site=m_['W3'] * f, W4_site=m_['W4'] * f, n_bonds_case2=m_['n2'], n_bonds_case3=m_['n3'], n_bonds_case4=m_['n4'])
    capped = {}
    for k in KAPPAS:
        cc2, cc3 = m_[f'c2cap{k:g}'] * f, m_[f'c3cap{k:g}'] * f
        capped[f'kappa{k:g}'] = dict(case2=cc2, case3=cc3, total_case4_zero=cc2 + cc3, total_case4_exact=cc2 + cc3 + c4s, n_case3_bonds_capped=m_[f'c3ncap{k:g}'], frac_case3_bonds_capped=m_[f'c3ncap{k:g}'] / max(1, m_['n3']))
    res['capped_site'] = capped
    res['split_site'] = dict(sign_case3=c3s, amplitude_case2=c2s, sign_case3_capped={k: v['case3'] for k, v in capped.items()}, amplitude_case2_capped={k: v['case2'] for k, v in capped.items()})
    res['broken_born_site'] = dict(case3_with_4H_phi2_wrong_end=m_['born_wrong_end'] * f, case3_with_4H_phi2_right_end=m_['born_right_end'] * f, case3_with_4H_phi2_smaller_end=m_['born_small'] * f, case3_with_4H_phi2_larger_end=m_['born_large'] * f,
                                   wrong_row_Born_weight_n_phi2=tot['wrong_born_phi'], definition='4 |H| phi^2 in place of 4 w = 4 |H| phi_x phi_y on the case-3 bonds, phi = smaller/larger end, or the sign-wrong / sign-right end of the bond (exactly one end differs between S and T on a case-3 bond); plus sum n phi^2 over rows with S != T')
    res['variants_site'] = {name: dict(c2=tot[name]['c2'] * f, c3=tot[name]['c3'] * f, c4=tot[name]['c4'] * f, closed=(tot[name]['c2'] + tot[name]['c3'] + tot[name]['c4']) * f, direct=tot[name]['direct'] * f,
                                      max_bond_residual=tot[name]['maxbond_res'], max_bond_scale=tot[name]['maxbond_scale'], n_bonds=tot[name]['n2'] + tot[name]['n3'] + tot[name]['n4']) for name in VAR}
    res['status'] = 'DONE'; dump(); log('DONE ' + json.dumps(res['sums_site'])); log('VERDICT_SIGNBOUND DONE')

def gate(RUN):
    d = json.load(open(f'{RUN}/result.json')); ok = True; msgs = []
    def chk(name, cond, info=''):
        nonlocal ok; ok &= bool(cond); msgs.append(f'GATE {"PASS" if cond else "FAIL"} {name} {info}')
    chk('status DONE', d.get('status') == 'DONE', d.get('status'))
    if d.get('status') != 'DONE': print('\n'.join(msgs)); sys.exit(1)
    chk('toy: closed form = toy bound_terms = direct Rayleigh; broken (D sign flipped) detected', d['toy']['passed'], str({k: d['toy'][k] for k in ('max_diff_vs_toy_bound_terms', 'max_diff_vs_direct_rayleigh', 'bound_violated', 'broken_D_sign_flipped_detected')}))
    chk('F[t] solve reproduces recorded arm K round 0 (rel 1e-5)', d['F_t_mine']['rel_vs_recorded'] < 1e-5, f'{d["F_t_mine"]["rel_vs_recorded"]:.2e}')
    chk('Rayleigh <phi|H_FN[t]|phi> equals the solver energy (per site 1e-9 abs)', d['Rayleigh_Ht_phi_vs_solver']['abs_diff_site'] < 1e-9, f'{d["Rayleigh_Ht_phi_vs_solver"]["abs_diff_site"]:.2e}')
    sc = d['sums_site']; chk('table: closed-form four sums = direct per-bond Rayleigh difference', abs(sc['bound'] - sc['direct_rayleigh_diff']) < 1e-9 * max(1e-12, abs(sc['bound'])) + 1e-13 and sc['max_bond_residual_closed_vs_direct'] < 1e-8 * max(1e-300, sc['max_bond_scale']),
                                                                            f'bound {sc["bound"]:.6e} direct {sc["direct_rayleigh_diff"]:.6e}')
    for nm in ('copy_eq_target', 'copy_eq_const_x_target', 'copy_eq_minus_target'):
        v = d['variants_site'][nm]; chk(f'known case {nm}: all four sums zero', max(abs(v['c2']), abs(v['c3']), abs(v['c4'])) < 1e-12 and v['max_bond_residual'] < 1e-12 and v['n_bonds'] >= 0, str({k: v[k] for k in ('c2', 'c3', 'c4')}))
    for nm in ('ctl_amp_noise', 'ctl_sign_flips_1pct', 'ctl_both'):
        v = d['variants_site'][nm]; chk(f'control {nm}: nonzero and closed = direct', abs(v['closed']) > 1e-9 and abs(v['closed'] - v['direct']) < 1e-9 * abs(v['closed']) + 1e-13, f'closed {v["closed"]:.4e} direct {v["direct"]:.4e}')
    ms = d['measured']['loss']; chk('bound >= measured loss', sc['bound'] >= ms, f'bound {sc["bound"] * 1e6:.4f}e-6 measured {ms * 1e6:.4f}e-6')
    bb = d['broken_born_site']; msgs.append('GATE INFO broken Born weight (not a pass/fail line): ' + ', '.join(f'{k} {v * 1e6:.4g}e-6' for k, v in bb.items() if k.startswith('case3')) + f' | measured {ms * 1e6:.4f}e-6')
    print('\n'.join(msgs)); print('GATE ' + ('ALL PASS' if ok else 'FAILED')); sys.exit(0 if ok else 1)

if __name__ == '__main__':
    {'run': run, 'gate': gate}[sys.argv[1]](sys.argv[2])
