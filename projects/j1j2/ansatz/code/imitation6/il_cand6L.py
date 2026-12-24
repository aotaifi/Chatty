"""il_cand6L.py OUTDIR (env MODE=onestep | targetcos): the one-step piece F_L = E_L - E at exact 6x6 against the bond copies (lead's follow-up to the candidate-pieces design).
Same S6 start state, same psi^2 metric and the same projection out of the f tangent as part (A) (Cov(O,O), Cov(O,F_b) from the exact Gram G.npz; cut 1e-10, 1e-8 and
1e-12 alongside).  Computed:
 1. F_L: S_E = 2 Cov(F_L, E_L) = 2 Var(E_L), exact S_F = -Cov(F_L, L_B rho^2)/<rho^2>, broken (L_A) and leading-order (-2 Cov(F_L, L_B rho)/<rho>), m; raw and projected
    (Cov(O, F_L) = S_E[O]/2 from the Gram r column, checked against the il_six start pass c = Cov(O, E_L); S_F[O] = fs_pass gradient g).
 2. cos^2 (centred, psi^2 metric) between projected F_L and projected bond copies: Cov(F_b_perp, F_L_perp) = S_E_b_perp / 2.
 3. projected Gram of the good bond copies (projected unit gain within a factor 3 of the top): eigenvalue shares, directions for 90%, R^2 of F_L_perp on their span.
 4. known case: zeta, eta through the same contraction/scoring code against special_pieces.json.
MODE=targetcos (lead's second follow-up): walker target w = -L_B rho^2/<rho^2> (S_F[F] = <F, w>) and plain target p = 2(E_L - E) (S_E[F] = <F, p>), both centred and
projected out of the f tangent: (1) their cosine restricted to the span of the good projected bond copies, cos = a^T G^-1 c / sqrt(a^T G^-1 a c^T G^-1 c),
a = S_E_b_perp, c = S_F_b_perp (bond S_F from the part-(A) accumulators acc_partA.npz), G = projected Gram, and the fitted factor a^T G^-1 c / a^T G^-1 a; also for
the top 8; (2) the cosine in the whole space outside the tangent, <w_perp, p_perp> = 2 S_F[F_L_perp], |p_perp|^2 = 4 Var_perp(F_L), |w_perp|^2 = Var(w) - g^T C^+ g
(g = Cov(O, w) = fs_pass gradient); (3) H phi is not stored for this state: the split of S_F into E_L[phi] and Gamma_B terms is skipped.
Inputs: /scratch/a/A.Otaifi/cand6_data/{L_B_rho,L_B_rho2,L_A_rho2,zeta}.npy (il_cand6.py MODE=B), base.npz, hv.npz, G.npz, fs moments, plainA.json."""
import os, sys, json, time, glob
import numpy as np
OUT = os.path.abspath(sys.argv[1]); os.makedirs(OUT, exist_ok=True); T0 = time.time(); MODE = os.environ.get('MODE', 'onestep')
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:8.1f}s PROGRESS cand6L', *a, flush=True)
DAT = '/scratch/a/A.Otaifi/symK_6x6_data'; FS = '/scratch/a/A.Otaifi/fnslope_pp_data'; ET = '/scratch/a/A.Otaifi/exact_tables_6x6'; CK = '/scratch/a/A.Otaifi/cand6_data'
SPECIAL = '/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/special_pieces_6x6/special_pieces.json'
PLAINA = '/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/candidate_pieces_6x6/plainA.json'
PASS_V1 = '/scratch/a/A.Otaifi/imitation6_data/pass_v1_merged.npz'
CUTS = (1e-8, 1e-10, 1e-12); CUT0 = 1e-10


def contract(X, w, T):
    """the accumulation used for every piece (as in il_cand6A.py): C[col, t] = sum_rows X[row, col] w[row] T[row, t]."""
    return X.T @ (w[:, None] * T)


def scores(C, rho2m, rb, cols):
    """C (ncol, 5) with column 0 the unit column; targets (1, L_B rho^2, L_A rho^2, L_B rho, E_L); centred scores (as in il_cand6A.py)."""
    nrm = C[0, 0]; Tm = C[0] / nrm; Fm = C[cols, 0] / nrm; FT = C[cols] / nrm; cov = FT - np.outer(Fm, Tm)
    return dict(mean=Fm, S_E=2 * cov[:, 4], S_F=-cov[:, 1] / rho2m, S_F_broken=-cov[:, 2] / rho2m, S_F_lo=-2 * cov[:, 3] / rb)


# ---------------------------------------------------------------------------------------------------- full-vector contraction (all 126M reps, weights n psi^2)
n = np.load(f'{DAT}/n.npy').astype(np.float64)
z = np.load(f'{FS}/base.npz'); psi = z['psi'].astype(np.float64); phi = z['phi'].astype(np.float64); del z
psi /= np.sqrt(np.sum(n * psi * psi)); phi = np.abs(phi); phi /= np.sqrt(np.sum(n * phi * phi))
p = n * psi * psi; p /= p.sum(); rho = phi / np.maximum(np.abs(psi), 1e-15); del phi
rb = float(np.sum(p * rho)); rho2m = float(np.sum(p * rho * rho))
EL = np.load(f'{FS}/hv.npz')['gm0'].astype(np.float64); EL /= psi; E = float(np.sum(p * EL)); del psi
Lv = {k: np.load(f'{CK}/{k}.npy', mmap_mode='r') for k in ('L_B_rho2', 'L_A_rho2', 'L_B_rho')}; zeta = np.load(f'{CK}/zeta.npy', mmap_mode='r')
log('vectors', dict(E=E, rb=rb, rho2m=rho2m))
C = np.zeros((4, 5)); D = len(n); CH = 1 << 23; sw = np.zeros(2)
for lo in range(0, D, CH):
    hi = min(D, lo + CH); el = EL[lo:hi]
    T = np.stack([np.ones(hi - lo), Lv['L_B_rho2'][lo:hi], Lv['L_A_rho2'][lo:hi], Lv['L_B_rho'][lo:hi], el], 1)
    X = np.stack([np.ones(hi - lo), el - E, zeta[lo:hi], rho[lo:hi] / rb - 1.0], 1)
    C += contract(X, p[lo:hi], T); lb = T[:, 1]; sw += [float(p[lo:hi] @ lb), float(p[lo:hi] @ (lb * lb))]
log('contracted')
VarEL = float(np.sum(p * (EL - E) ** 2)); del EL, rho
Var_w = float((sw[1] - sw[0] ** 2) / rho2m ** 2)   # w = -L_B rho^2/<rho^2>
sc = scores(C, rho2m, rb, [1, 2, 3])
spj = json.load(open(SPECIAL))['pieces']; known = {}
for i, k in ((1, 'zeta'), (2, 'eta')):
    known[k] = dict(S_E=float(sc['S_E'][i]), S_F=float(sc['S_F'][i]), rel_S_E=float(abs(sc['S_E'][i] / spj[k]['S_E'] - 1)), rel_S_F=float(abs(sc['S_F'][i] / spj[k]['S_F'] - 1)))
known['zeta_minus_eta'] = dict(rel_S_E=float(abs((sc['S_E'][1] - sc['S_E'][2]) / spj['zeta_minus_eta']['S_E'] - 1)), rel_S_F=float(abs((sc['S_F'][1] - sc['S_F'][2]) / spj['zeta_minus_eta']['S_F'] - 1)))
known['max_rel'] = max(max(v['rel_S_E'], v['rel_S_F']) for v in known.values() if isinstance(v, dict)); known['PASS_1e-8'] = bool(known['max_rel'] < 1e-8)
log('known case', known)
FL_raw = dict(S_E=float(sc['S_E'][0]), S_E_check_2VarEL=2 * VarEL, S_F=float(sc['S_F'][0]), S_F_broken=float(sc['S_F_broken'][0]), S_F_lo=float(sc['S_F_lo'][0]), var=VarEL)

# ---------------------------------------------------------------------------------------------------- tangent (exact Gram) and fs gradient
g = np.load(f'{ET}/G.npz', allow_pickle=True); G = g['G']; lay = json.loads(str(g['layout']))
gv = lay['val']; gJ = slice(*lay['jac']); gS = slice(*lay['S']); r = lay['r']; gvv = G[gv, gv]
Om = G[gJ, gv] / gvv; COO = G[gJ, gJ] / gvv - np.outer(Om, Om); SE_O = 2 * G[gJ, r] / gvv; cOL = SE_O / 2
Fm = G[gS, gv] / gvv; COF = G[gJ, gS] / gvv - np.outer(Om, Fm); CFF = G[gS, gS] / gvv - np.outer(Fm, Fm); SE_B = 2 * G[gS, r] / gvv
mom = [np.load(f) for f in sorted(glob.glob(f'{FS}/moments_[0-9]*.npz'))]; g_fs = sum(m['g'] for m in mom) / sum(float(m['nrm']) for m in mom)   # S_F[O_k]
pv = np.load(PASS_V1); nrv = float(pv['nr']); Ov1 = pv['O'] / nrv; c_v1 = pv['G'][0] / nrv - float(pv['Ov'][0] / nrv) * Ov1
grad_check = dict(cov_O_EL_vs_il_six_start_pass_rel=float(np.abs(cOL - c_v1).max() / np.abs(c_v1).max()), norm_2cov=float(2 * np.linalg.norm(cOL)),
                  norm_il_six_grad0=float(json.load(open('/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/six_criterion/results.json'))['grad0']),
                  cos_cov_O_EL_vs_fs_FN_gradient=float(cOL @ g_fs / np.linalg.norm(cOL) / np.linalg.norm(g_fs)))
log('gradient check', grad_check)
pa = json.load(open(PLAINA)); pr = pa['rows']; NB = len(pr); top8 = [100, 136, 76, 104, 47, 14, 117, 93]


ra = None; SF_B_raw = SF_O_acc = None
if MODE == 'targetcos':
    ra = json.load(open('/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/candidate_pieces_6x6/partA/resultsA.json'))['rows']
    acc = np.load(f'{CK}/acc_partA.npz'); Ca = acc['C']; zr = np.load(f'{CK}/reps_partA.npz'); rho2m_a = float(zr['rho2m']); assert abs(rho2m_a / rho2m - 1) < 1e-12
    nrm_a = Ca[0, 0]; Tm_a = Ca[0] / nrm_a; covA = Ca / nrm_a - np.outer(Ca[:, 0] / nrm_a, Tm_a); SFall = -covA[:, 1] / rho2m_a
    SF_O_acc = SFall[1:1297]; SF_B_raw = SFall[1297:1297 + NB]


def at_cut(cut):
    ev, V = np.linalg.eigh(0.5 * (COO + COO.T)); keep = ev > cut * ev[-1]; Vk = V[:, keep]; ek = ev[keep]
    Pinv = lambda B: Vk @ ((Vk.T @ B) / (ek[:, None] if B.ndim == 2 else ek))
    bL = Pinv(cOL); varL = VarEL - cOL @ bL
    SEL = FL_raw['S_E'] - bL @ SE_O; SFL = FL_raw['S_F'] - bL @ g_fs
    BB = Pinv(COF); varB = np.diag(CFF) - np.einsum('kb,kb->b', COF, BB); SEB = SE_B - BB.T @ SE_O
    unit = SEB ** 2 / varB; good = np.flatnonzero(unit >= unit.max() / 3)
    cos2 = (SEB / 2) ** 2 / (varB * varL)
    M = CFF[np.ix_(good, good)] - COF[:, good].T @ BB[:, good]; M = 0.5 * (M + M.T); w, U = np.linalg.eigh(M); w = w[::-1]; U = U[:, ::-1]
    sh = w / w.sum(); n90 = int(np.searchsorted(np.cumsum(sh), 0.90) + 1)
    cg = SEB[good] / 2; R2 = {}
    for mc in (1e-10, 1e-12, 1e-14):
        k_ = w > mc * w[0]; R2[str(mc)] = float(np.sum((U[:, k_].T @ cg) ** 2 / w[k_]) / varL)
    tc = None
    if MODE == 'targetcos':
        SFB = SF_B_raw - BB.T @ SF_O_acc                                     # projected bond S_F (part-A accumulators, val metric)
        def rcos(sel):
            Gm = CFF[np.ix_(sel, sel)] - COF[:, sel].T @ BB[:, sel]; Gm = 0.5 * (Gm + Gm.T); wv, Uv = np.linalg.eigh(Gm)
            k_ = wv > 1e-12 * wv[-1]; Gi = lambda v: Uv[:, k_] @ ((Uv[:, k_].T @ v) / wv[k_])
            a_ = SEB[sel]; c_ = SFB[sel]; aa = a_ @ Gi(a_); cc = c_ @ Gi(c_); ac = a_ @ Gi(c_)
            return dict(n=int(len(sel)), cos=float(ac / np.sqrt(aa * cc)), factor=float(ac / aa), aGa=float(aa), cGc=float(cc), cond=float(wv[-1] / wv[0]), nkept=int(k_.sum()))
        bW = Pinv(g_fs); varW = Var_w - g_fs @ bW
        ipw = 2 * SFL; npp = 4 * varL; cosf = ipw / np.sqrt(npp * varW)
        tc = dict(restricted_good=rcos(good), restricted_top8=rcos(np.array(top8)),
                  full=dict(cos=float(cosf), cos2=float(cosf ** 2), inner_w_p=float(ipw), norm2_p=float(npp), var_w=Var_w, var_w_perp=float(varW), tangent_share_w=float(1 - varW / Var_w)),
                  bond_S_F_perp_vs_resultsA_max_rel=float(max(abs(SFB[b] / ra[b]['S_F_perp'] - 1) for b in range(NB))) if ra else None)
    return dict(targetcos=tc, nkeep=int(keep.sum()), F_L=dict(S_E=float(SEL), S_E_check_2var=float(2 * varL), S_F=float(SFL), m=float((SEL - SFL) / SEL), var=float(varL),
                                               tangent_share=float(1 - varL / VarEL)),
                top8_cos2={str(b): float(cos2[b]) for b in top8}, n_good=int(len(good)), good=good.tolist(),
                good_cos2_median=float(np.median(cos2[good])), good_cos2_min=float(cos2[good].min()), good_cos2_max=float(cos2[good].max()),
                gram_top_share=float(sh[0]), gram_top5_shares=[float(x) for x in sh[:5]], gram_n90=n90, gram_negative_eigs=int((w < 0).sum()),
                R2_F_L_on_good_span=R2, plainA_S_E_perp_max_rel=float(max(abs(SEB[b] / pr[b]['S_E_perp'] - 1) for b in range(NB))))
res_cut = {str(c): at_cut(c) for c in CUTS}; R0 = res_cut[str(CUT0)]
out = dict(state='S6 start', E=E, rho2m=rho2m, rb=rb, cut_used=CUT0, known=known, gradient_check=grad_check,
           F_L_raw=dict(FL_raw, m=(FL_raw['S_E'] - FL_raw['S_F']) / FL_raw['S_E'], m_broken=(FL_raw['S_E'] - FL_raw['S_F_broken']) / FL_raw['S_E'],
                        m_lo=(FL_raw['S_E'] - FL_raw['S_F_lo']) / FL_raw['S_E']),
           projected=R0, by_cut=res_cut, wall_s=time.time() - T0)
if MODE == 'targetcos': out['known_S_F_L_perp_vs_onestep_rel'] = float(abs(R0['F_L']['S_F'] / json.load(open(os.path.join(os.path.dirname(OUT), 'onestep', 'onestep.json')))['projected']['F_L']['S_F'] - 1)); out['H_phi'] = 'not stored for this state: item 3 skipped'
json.dump(out, open(os.path.join(OUT, f'{MODE}.json'), 'w'), indent=1, default=float)
log('DONE', json.dumps(dict(known=known['max_rel'], F_L_raw=out['F_L_raw'], F_L_perp=R0['F_L'], top8=R0['top8_cos2'], good=(R0['n_good'], R0['good_cos2_median'], R0['good_cos2_min']),
                            gram=(R0['gram_top_share'], R0['gram_top5_shares'], R0['gram_n90']), R2=R0['R2_F_L_on_good_span'], grad=grad_check), default=float))
