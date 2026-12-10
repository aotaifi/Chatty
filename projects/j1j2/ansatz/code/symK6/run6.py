"""run6.py: FN-lead check 2026-12-10 (run dir runs/j1j2/symK_6x6): does projecting a translations x flip network onto the full point group
improve its FIXED-NODE energy?  Exact tables of the T x flip sector (6x6: 126M reps), CPU, no training.
  python3 run6.py build  L DAT          reps, orbit sizes, H, point-op indices, exact GS on the T x flip states  -> DAT/*.npy
  python3 run6.py net    L DAT TAG PARAMS PROJ RUNDIR [fnp]   one stored network: psi = sum over PROJ images, P psi, energies, FN, weights, signs
PROJ 'simple' = the trained projection (translations x {E, C4} x flip).  fnp=1: also solve FN(P psi) in this space (known-case check vs table).
Per site, relative to the exact E0/N.  psi stored as the log amplitude DAT/logpsi_TAG.npy (resume).
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import symk6lib as S
E0_6 = -18.137147540071616
T0 = time.time()
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS', *a, flush=True)


def exact_inputs(L):
    if L == 6:
        z = np.load('/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz')
        return z['reps'], z['amp'], float(z['E0'])
    # small L: brute-force ED on the whole Sz=0 space (tests)
    import scipy.sparse as sp, scipy.sparse.linalg as sla
    geo = S.Geo(L, 0.5); N = L * L
    codes = np.array([c for c in range(1 << N) if bin(c).count('1') == N // 2], np.uint64); D = len(codes)
    pos = -np.ones(1 << N, np.int64); pos[codes.astype(np.int64)] = np.arange(D)
    rows, cols, vals = [], [], []; diag = np.zeros(D)
    for i, c in enumerate(codes):
        c = int(c)
        for b in range(geo.NB):
            bi = (c >> geo.BI[b]) & 1; bj = (c >> geo.BJ[b]) & 1
            if bi == bj: diag[i] += 0.25 * geo.JB[b]
            else:
                diag[i] -= 0.25 * geo.JB[b]; rows.append(i); cols.append(pos[c ^ ((1 << geo.BI[b]) | (1 << geo.BJ[b]))]); vals.append(0.5 * geo.JB[b])
    H = sp.csr_matrix((vals, (rows, cols)), (D, D)) + sp.diags(diag)
    w, V = sla.eigsh(H, k=1, which='SA'); gs = V[:, 0]
    img = lambda c, perm: sum(((c >> int(perm[s])) & 1) << s for s in range(N))
    cf = lambda c: min(min(img(img(c, p), t), ((1 << N) - 1) ^ img(img(c, p), t)) for p in geo.PG for t in range(0)) if False else None
    def canon_full(c):
        m = c
        for p in geo.PG:
            x = img(c, p)
            for t in geo.TR:
                a = img(x, t); m = min(m, a, ((1 << N) - 1) ^ a)
        return m
    cfu = np.array([canon_full(int(c)) for c in codes], np.uint64); reps = np.unique(cfu)
    amp = np.array([gs[np.where(cfu == r)[0][0]] for r in reps])
    return reps, amp, float(w[0])


def build(L, DAT):
    os.makedirs(DAT, exist_ok=True)
    geo = S.Geo(L, 0.5); full_reps, amp, E0 = exact_inputs(L)
    R = S.build_reps(geo, full_reps); log('reps', len(R))
    n = S.orbit_sizes(geo, R); tot = int(n.astype(np.int64).sum())
    from math import comb
    log('sum n', tot, 'binomial', comb(L * L, L * L // 2), 'OK' if tot == comb(L * L, L * L // 2) else 'MISMATCH'); assert tot == comb(L * L, L * L // 2)
    indptr, idx, d0 = S.build_H(geo, R, log); assert int(np.sum(idx < 0)) == 0
    pidx = S.point_index(geo, R); log('point-op index')
    gs = S.gs_on_states(R, pidx, full_reps, amp); assert not np.isnan(gs).any(); log('GS mapped')
    for k, v in dict(R=R, n=n, indptr=indptr, idx=idx, d0=d0, pidx=pidx, gs=gs).items(): np.save(f'{DAT}/{k}.npy', v)
    json.dump(dict(L=L, D=len(R), E0=E0, nnz=int(len(idx))), open(f'{DAT}/meta.json', 'w')); log('saved', DAT)


def load(L, DAT):
    meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(L, 0.5)
    a = {k: np.load(f'{DAT}/{k}.npy') for k in ('R', 'n', 'indptr', 'idx', 'd0', 'pidx', 'gs')}
    sec = S.Sector(geo, a['R'], a['n'], a['indptr'], a['idx'], a['d0'], meta['E0'])
    return geo, sec, a['pidx'], a['gs']


def split(S_, x):
    return x.real.copy(), x.imag.copy()


def net(L, DAT, tag, params_path, proj, rundir, fnp=False):
    geo, sec, pidx, gs = load(L, DAT); N = L * L; E0 = sec.E0; log('loaded', sec.D)
    rel = lambda E: (E - E0) / N
    z = np.load(params_path); use_rbm = bool(z['rbm']) if 'rbm' in z.files else True
    P = {k: z[k] for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
    res = dict(tag=tag, params=params_path, proj=proj, L=L, use_rbm=use_rbm, E0_total=E0)
    out = f'{rundir}/symK_{tag}.json'
    def dump(): json.dump(res, open(out, 'w'), indent=1, default=float)
    lp = f'{DAT}/logpsi_{tag}.npy'
    if os.path.exists(lp): l = np.load(lp); log('logpsi loaded')
    else:
        l = S.log_psi(geo, sec.R, P, proj, use_rbm); np.save(lp, l); log('logpsi computed')
    psi = np.exp(l - l.real.max()); del l
    # known case on the sample: sum over the full 576 images = 4 x P(psi simple) at random states
    rng = np.random.default_rng(3); sel = np.sort(rng.choice(sec.D, min(2000, sec.D), replace=False))
    lf = S.log_psi(geo, sec.R[sel], P, 'full', use_rbm); pf = np.exp(lf)
    re0, im0 = split(sec, psi)
    Pre = S.project(pidx, S.CHARS['A1'], re0); Pim = S.project(pidx, S.CHARS['A1'], im0); Pps = Pre + 1j * Pim
    if proj == 'simple':
        # psi was scaled by exp(-max Re l); compare ratios only
        r = (Pps[sel] / pf); res['known_Ppsi_eq_full_over4'] = dict(ratio_mean_re_im=[float(r.mean().real), float(r.mean().imag)], ratio_relspread=float(np.abs(r - r.mean()).max() / abs(r.mean())))
        log('P psi_simple vs psi_full ratio', res['known_Ppsi_eq_full_over4'])
    # ---- weights per 1D character, variational energies
    nrm = sec.dot(re0, re0) + sec.dot(im0, im0)
    comps = {}
    for nm in ('A1', 'A2', 'B1', 'B2'):
        a_ = S.project(pidx, S.CHARS[nm], re0); b_ = S.project(pidx, S.CHARS[nm], im0)
        w = (sec.dot(a_, a_) + sec.dot(b_, b_)) / nrm
        E = sec.energy([a_, b_]) if w > 1e-30 else float('nan')
        comps[nm] = dict(weight=float(w), dE_site=float(rel(E)) if w > 1e-30 else None)
        if nm == 'A1': Pre, Pim = a_, b_
    res['characters'] = comps; res['weight_2D_irrep_E'] = float(1 - sum(c['weight'] for c in comps.values()))
    Eps = sec.energy([re0, im0]); EP = sec.energy([Pre, Pim])
    res['E_var_psi_dE_site'] = float(rel(Eps)); res['E_var_Ppsi_dE_site'] = float(rel(EP)); res['var_gain'] = float(rel(Eps) - rel(EP))
    res['w_sym'] = comps['A1']['weight']; log('variational', res['E_var_psi_dE_site'], res['E_var_Ppsi_dE_site'], 'w_sym', res['w_sym']); dump()
    # ---- real guides
    g, c, imw, Ec, Er = S.real_guide(sec, re0, im0); gP, cP, imwP, EcP, ErP = S.real_guide(sec, Pre, Pim)
    res['guide_psi'] = dict(c=c.tolist(), im_weight=imw, E_complex_dE=float(rel(Ec)), E_re_dE=float(rel(Er)), E_guide_dE=float(rel(sec.energy([g]))))
    res['guide_Ppsi'] = dict(c=cP.tolist(), im_weight=imwP, E_complex_dE=float(rel(EcP)), E_re_dE=float(rel(ErP)), E_guide_dE=float(rel(sec.energy([gP]))))
    # ---- signs
    res['w_s_psi_vs_exact'] = S.wrong_sign(sec, g, gs); res['w_s_Ppsi_vs_exact'] = S.wrong_sign(sec, gP, gs)
    res['sign_disagree_psi_vs_Ppsi_by_Ppsi_Born'] = S.sign_disagree(sec, g, gP, gP)
    res['sign_disagree_psi_vs_Ppsi_by_psi_Born'] = S.sign_disagree(sec, g, gP, g)
    res['sign_disagree_psi_vs_exact_by_exact_Born_plain'] = S.sign_disagree(sec, g, gs, gs)
    res['sign_disagree_Ppsi_vs_exact_by_exact_Born_plain'] = S.sign_disagree(sec, gP, gs, gs)
    log('signs', {k: v for k, v in res.items() if k.startswith(('w_s', 'sign'))}); dump()
    # ---- fixed node
    Ef, info = sec.fn_solve(g, tol=1e-7, maxit=300, verbose=log)
    res['E_FN_psi_dE_site'] = float(rel(Ef)); res['FN_psi_info'] = info; log('FN psi', res['E_FN_psi_dE_site'], info); dump()
    if fnp:
        Ef2, info2 = sec.fn_solve(gP, tol=1e-7, maxit=300, verbose=log)
        res['E_FN_Ppsi_dE_site_thisspace'] = float(rel(Ef2)); res['FN_Ppsi_info'] = info2; log('FN Ppsi', res['E_FN_Ppsi_dE_site_thisspace'], info2); dump()
    log('DONE')


def known(L, DAT, rundir):
    """known cases on the exact GS and the character projectors (no network)."""
    geo, sec, pidx, gs = load(L, DAT); N = L * L; E0 = sec.E0
    rel = lambda E: (E - E0) / N; res = dict(L=L, E0_total=E0)
    res['sum_n_gs2'] = sec.dot(gs, gs)
    gsn = gs / np.sqrt(sec.dot(gs, gs))
    res['E_GS_dE_site'] = float(rel(sec.energy([gsn]))); log('E(GS)', res['E_GS_dE_site'])
    PA = S.project(pidx, S.CHARS['A1'], gsn)
    res['P_A1_GS_maxdiff'] = float(np.abs(PA - gsn).max()); res['E_P_A1_GS_dE_site'] = float(rel(sec.energy([PA]))); res['E_P_A1_GS_minus_E_GS'] = res['E_P_A1_GS_dE_site'] - res['E_GS_dE_site']
    res['weight_A1_GS'] = float(sec.dot(PA, PA))
    for nm in ('A2', 'B1', 'B2'):
        w = S.project(pidx, S.CHARS[nm], gsn); res[f'weight_{nm}_GS'] = float(sec.dot(w, w))
    # the GS tested as a guide: FN energy of the exact sign must reproduce E0 to the solver tolerance
    Ef, info = sec.fn_solve(gsn, tol=1e-9, maxit=300, verbose=log); res['E_FN_of_exact_GS_dE_site'] = float(rel(Ef)); res['FN_exactGS_info'] = info
    # broken: GS with 2% of its Born weight's signs flipped (random states) must raise E_FN above E0
    rng = np.random.default_rng(7); flip = rng.random(sec.D) < float(os.environ.get("FLIPFRAC", "0.002"))
    gb = gsn.copy(); gb[flip] *= -1
    Eb, infob = sec.fn_solve(gb, tol=1e-7, maxit=300); res['E_FN_broken_signs_dE_site'] = float(rel(Eb)); res['broken_flip_fraction'] = float(flip.mean())
    log('known', res)
    json.dump(res, open(f'{rundir}/symK_known.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    mode = sys.argv[1]; L = int(sys.argv[2]); DAT = sys.argv[3]
    if mode == 'build': build(L, DAT)
    elif mode == 'known': known(L, DAT, sys.argv[4])
    elif mode == 'net': net(L, DAT, sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7], len(sys.argv) > 8 and sys.argv[8] == '1')
