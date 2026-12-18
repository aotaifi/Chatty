"""anat_analyze2.py SIZE DIR: LOST PART ANATOMY with the definitions of theory item 91 (astra_lost_part_20261217/ANSWER.md eqs 2-6, section 6 points 1-2).
Amplitude level, on Born rows (row means of ratio products = physical-Hilbert-norm inner products):
  e = (H - E) psi / psi = E_L - E = -sum_b J_b/4 - E - 1/2 sum_b J_b z_b    (eq. 4, z_b = P D_{f+Delta_b} / P D_f, ordering sign and 1024/576-image sums included; verified in the known cases)
  T = span{psi, all pairing derivatives (ratio form O_k)}, ONE joint ridge projection on the train rows of a fold (ridge lam relative to tr(G)/p);  Pi_T acts on e and on every z_b alike;
  r = (1 - Pi_T) e = sum_b c_b z_b^perp, c_b = -J_b / 2   (eq. 6; checked numerically),  K_bc = < z_b^perp z_c^perp >_Born.
Everything held out: 5-fold cross-fit over gid%20 blocks (projection and selections fitted on train folds, scores on the held fold; mean +- SE over the 5 folds); jackknife over 40 gid batches where no fit is involved.
Reported: A decile shares of |r|^2; B covariance correlation of z^perp vs bond distance, patch regression R2 of z^perp_b on spins within distance 2; C c'Kc / sum c_b^2 K_bb and region correlations; D tangent share
(held-out R2 of e on the tangent), k_half (greedy bonds) and m_half (modes of K ordered by alignment with c) for held share 0.5, full curves.  kappa_b-only numbers (old item-89a definition) come from anat_analyze.py and are labelled."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import anat_analyze as old          # parses argv: SIZE DIR; provides lat, jk, decile_share, part_B1/B2/C (kappa only)
import anat_lib as A
SIZE = old.SIZE; DIR = old.DIR; lat = old.lat; NB = lat.nb; J = lat.JB; NJK = old.NJK
LAMS = [1e-8, 1e-4, 1e-2, 1e-1]; LAM0 = 1e-2; NF = 5


def eig_proj(O, T, tr, w=None):
    """joint projection of the columns of T on [1, O] (train fit, weights w): returns closure giving residual for a ridge lam."""
    sw = np.ones(len(O)) if w is None else np.sqrt(w)
    mo = np.average(O[tr], axis=0, weights=sw[tr] ** 2); Oc = O - mo; mt = np.average(T[tr], axis=0, weights=sw[tr] ** 2); Tc = T - mt
    X = Oc[tr] * sw[tr, None]; G = X.T @ X; sc = np.trace(G) / G.shape[0]; ev, V = np.linalg.eigh(G); B0 = V.T @ (X.T @ (Tc[tr] * sw[tr, None]))
    def resid(lam):
        beta = V @ (B0 / (ev + lam * sc)[:, None]); return Tc - Oc @ beta
    return resid, ev / sc


def curves_from_gram(Gt, Gh, c, kmax):
    """held-out share curves of r = Z c from the Gram matrices of z^perp on train (Gt) and held (Gh) rows: greedy bonds (ridge 1e-4) and modes of Gt ordered by alignment with c."""
    nb = len(c); rr = c @ Gh @ c; bt = Gt @ c; bh = Gh @ c
    Gr = Gt.copy(); br = bt.copy(); used = np.zeros(nb, bool); order = []
    for _ in range(kmax):
        sc = np.where(~used & (np.diag(Gr) > 1e-14 * np.trace(Gt) / nb), br ** 2 / np.maximum(np.diag(Gr), 1e-300), -1.0); k = int(np.argmax(sc))
        if sc[k] < 0: break
        order.append(k); used[k] = True; g = Gr[:, k].copy(); br = br - g * br[k] / g[k]; Gr = Gr - np.outer(g, g) / g[k]; Gr[k, :] = 0; Gr[:, k] = 0; br[k] = 0
    sct = np.trace(Gt) / nb; bond = []; bond_tr = []; rt = c @ Gt @ c
    for k in range(1, len(order) + 1):
        S = order[:k]; be = np.linalg.solve(Gt[np.ix_(S, S)] + 1e-4 * sct * np.eye(k), bt[S])
        bond.append(1 - (rr - 2 * be @ bh[S] + be @ Gh[np.ix_(S, S)] @ be) / rr); bond_tr.append(1 - (rt - 2 * be @ bt[S] + be @ Gt[np.ix_(S, S)] @ be) / rt)
    bond += [bond[-1]] * (nb - len(bond)); bond_tr += [bond_tr[-1]] * (nb - len(bond_tr))
    ev, U = np.linalg.eigh(Gt); proj = U.T @ c; wm = ev * proj ** 2; om = np.argsort(-wm); mode = []; mode_tr = []
    for m in range(1, nb + 1):
        Um = U[:, om[:m]]; d = c - Um @ (Um.T @ c); mode.append(1 - d @ Gh @ d / rr); mode_tr.append(1 - d @ Gt @ d / rt)
    return np.array(bond), np.array(bond_tr), np.array(mode), np.array(mode_tr), [int(x) for x in order[:16]], wm[om] / wm.sum()


def first_ge(curves, thr):
    v = [(int(np.argmax(a >= thr)) + 1) if (a >= thr).any() else np.nan for a in curves]; return v


def stats(v):
    v = np.asarray(v, float); ok = ~np.isnan(v)
    if ok.sum() == 0: return dict(per_fold=v.tolist(), mean=None, err=None, n_reached=0)
    return dict(per_fold=v.tolist(), mean=float(v[ok].mean()), err=float(v[ok].std(ddof=1) / np.sqrt(ok.sum())) if ok.sum() > 1 else None, n_reached=int(ok.sum()))


def part_D_new(P, Zs, EL0):
    am = A.anti_mask(P['codes'], lat); n = len(P['codes']); O = P['O'].astype(np.float64); gid = P['gid']; fold = (gid % 20) // 4
    EL = EL0; c = -0.5 * J; out = dict(n_rows=int(n), nbonds=int(NB), nparams=int(O.shape[1]))
    T = np.concatenate([EL[:, None], Zs], 1); res = {f'{l:g}': dict(tangent_held=[], tangent_train=[], bond=[], bond_tr=[], mode=[], mode_tr=[], closure_err=[], rank=[], mode_weights=[]) for l in LAMS}
    rres = {f'{l:g}': np.zeros(n) for l in LAMS}; tans = None
    for f in range(NF):
        te = np.flatnonzero(fold == f); tr = np.flatnonzero(fold != f); resid, evn = eig_proj(O, T, tr)
        for lam in LAMS:
            R = resid(lam); e_perp = R[:, 0]; Zp = R[:, 1:]; q = res[f'{lam:g}']; rres[f'{lam:g}'][te] = e_perp[te]
            ec = EL - EL[tr].mean(); q['tangent_held'].append(1 - np.sum(e_perp[te] ** 2) / np.sum(ec[te] ** 2)); q['tangent_train'].append(1 - np.sum(e_perp[tr] ** 2) / np.sum(ec[tr] ** 2))
            q['closure_err'].append(float(np.abs(Zp @ c - e_perp).max() / np.abs(e_perp).max())); q['rank'].append(int((evn > lam).sum()))
            Gt = Zp[tr].T @ Zp[tr] / len(tr); Gh = Zp[te].T @ Zp[te] / len(te)
            b, bt, m, mt, o16, mw = curves_from_gram(Gt, Gh, c, NB); q['bond'].append(b); q['bond_tr'].append(bt); q['mode'].append(m); q['mode_tr'].append(mt); q['mode_weights'].append(mw[:8])
            if lam == LAM0 and f == 0: out['first16_bonds_fold0'] = o16
    out['by_ridge'] = {}
    for l, q in res.items():
        B = np.array(q['bond']); M = np.array(q['mode']); kb = first_ge(B, 0.5); km = first_ge(M, 0.5)
        out['by_ridge'][l] = dict(tangent_share_held=[float(np.mean(q['tangent_held'])), float(np.std(q['tangent_held'], ddof=1) / np.sqrt(NF))], tangent_share_train=float(np.mean(q['tangent_train'])),
                                  closure_identity_max_rel_err=float(np.max(q['closure_err'])), tangent_rank_over_ridge=int(np.mean(q['rank'])),
                                  k_half_bonds=stats(kb), k_half_bonds_frac=None if stats(kb)['mean'] is None else [stats(kb)['mean'] / NB, (stats(kb)['err'] or 0) / NB],
                                  m_half_modes=stats(km), m_half_modes_frac=None if stats(km)['mean'] is None else [stats(km)['mean'] / NB, (stats(km)['err'] or 0) / NB],
                                  held_all_bonds=float(B[:, -1].mean()), mode_top8_weights=np.mean(q['mode_weights'], 0).tolist(),
                                  curve=dict(k=list(range(1, NB + 1)), bond_held_mean=B.mean(0).tolist(), bond_held_err=(B.std(0, ddof=1) / np.sqrt(NF)).tolist(), bond_train_mean=np.mean(q['bond_tr'], 0).tolist(),
                                             mode_held_mean=M.mean(0).tolist(), mode_held_err=(M.std(0, ddof=1) / np.sqrt(NF)).tolist(), mode_train_mean=np.mean(q['mode_tr'], 0).tolist()))
    return out, rres, EL


def part_A_new(P, rres, w=None, key=None):
    batch = P['gid'] % NJK; key = P['val'] ** 2 if key is None else key; out = {}
    for l, r in rres.items():
        sh, er = old.decile_share(key, r ** 2, batch, w); o = np.argsort(-r ** 2); cs = np.cumsum((r ** 2)[o]) / (r ** 2).sum()
        out[l] = dict(r_share_by_decile=sh.tolist(), err=er.tolist(), r2_top1pct_rows=float(cs[len(r) // 100]), r2_top10_rows=float(cs[9]))
    return out


def dmat():
    return old.dist_matrix()


def part_B_new(P, Zs, lam=LAM0):
    """covariance correlation of z^perp_b (projection fitted on all rows, ridge lam) and of raw centred z_b, against bond distance; jackknife over gid batches."""
    O = P['O'].astype(np.float64); n = len(Zs); batch = P['gid'] % NJK; resid, _ = eig_proj(O, Zs, np.arange(n)); Zp = resid(lam); Zraw = Zs - Zs.mean(0); out = {}
    D2 = dmat(); sel = ~np.eye(NB, dtype=bool); j1 = np.arange(NB) < lat.nn
    for nm, Z in (('projected', Zp), ('raw_centred', Zraw)):
        S = np.zeros((NJK, NB, NB)); N_ = np.zeros(NJK)
        for b in range(NJK):
            m = batch == b; S[b] = Z[m].T @ Z[m]; N_[b] = m.sum()
        def cor(drop=None):
            k = S.sum(0) - (S[drop] if drop is not None else 0); d = np.sqrt(np.diag(k)); return k / np.outer(d, d)
        full = cor(); loo = [cor(b) for b in range(NJK)]; rows = []
        for d2 in sorted(set(np.unique(D2[sel]))):
            r_ = dict(dist=float(np.sqrt(d2)))
            for sn, s_ in (('all', sel), ('J1J1', sel & j1[:, None] & j1[None])):
                mk = (D2 == d2) & s_
                if mk.sum(): r_[sn] = [float(full[mk].mean()), float(old.jk([l_[mk].mean() for l_ in loo])[1]), int(mk.sum())]
            rows.append(r_)
        out[nm] = rows
        # c-weighted: share of c'Kc carried by pairs at distance > 2 (off-diagonal part)
        c = -0.5 * J; Kf = S.sum(0) / N_.sum(); W = np.outer(c, c) * Kf; far = (np.sqrt(D2) > 2.0) & sel; near = (np.sqrt(D2) <= 2.0) & sel
        loo_far = [((np.outer(c, c) * ((S.sum(0) - S[b]) / (N_.sum() - N_[b])))[far]).sum() / ((np.outer(c, c) * ((S.sum(0) - S[b]) / (N_.sum() - N_[b]))).sum()) for b in range(NJK)]
        out[nm + '_cKc_shares'] = dict(diagonal=float(np.trace(W) / W.sum()), near_offdiag_d_le_2=float(W[near].sum() / W.sum()), far_offdiag_d_gt_2=[float(W[far].sum() / W.sum()), float(old.jk(loo_far)[1])])
    return out, Zp


def part_C_new(P, Zp):
    batch = P['gid'] % NJK; c = -0.5 * J; out = {}
    def vr(idx):
        Z = Zp[idx]; K = Z.T @ Z / len(Z); return (c @ K @ c) / (c ** 2 * np.diag(K)).sum()
    full = vr(np.arange(len(Zp))); loo = [vr(batch != b) for b in range(NJK)]; out['var_ratio_cKc_over_sum_c2Kbb'] = [float(full), float(old.jk(loo)[1])]
    L = lat.L; xs = lat.BI % L; ys = lat.BI // L; xj = lat.BJ % L; yj = lat.BJ // L
    def strip(ci, cj, lo, width): return ((ci - lo) % L < width) & ((cj - lo) % L < width)
    def corr_pair(width, sep):
        qd = []
        for orient in (0, 1):
            ci, cj = (xs, xj) if orient == 0 else (ys, yj)
            for s0 in range(L):
                Ra = strip(ci, cj, s0, width); Rb = strip(ci, cj, (s0 + width + sep) % L, width); qd.append((Zp[:, Ra] @ c[Ra], Zp[:, Rb] @ c[Rb]))
        st = lambda idx: float(np.mean([np.corrcoef(a[idx], b[idx])[0, 1] for a, b in qd]))
        return [st(np.arange(len(batch))), float(old.jk([st(batch != b) for b in range(NJK)])[1]), len(qd)]
    out['halves_adjacent'] = corr_pair(L // 2, 0)
    for g_ in range(0, (L - 4) // 2 + 1): out[f'strips_width2_gap{g_}_and_{L - 4 - g_}'] = corr_pair(2, g_)
    return out


def part_patch(P, Zp):
    """held-out R2 of z^perp_b on spin products within distance 2 of the bond sites (5-fold cross-fit over gid blocks; eq. 10-type ceiling, regression version)."""
    L = lat.L; s = A.unpack(P['codes'], lat.N); fold = (P['gid'] % 20) // 4; out = {}
    for cl in range(4):
        qs = [q for q in range(NB) if lat.cls[q] == cl]; q0 = qs[0]; i0, j0 = lat.BI[q0], lat.BJ[q0]; bx = (j0 % L - i0 % L + L // 2) % L - L // 2; by = (j0 // L - i0 // L + L // 2) % L - L // 2
        off = [(dx, dy) for dx in range(-3, 4) for dy in range(-3, 4) if min(dx * dx + dy * dy, (dx - bx) ** 2 + (dy - by) ** 2) <= 4]; no = len(off); pa, pb = np.triu_indices(no, 1); nf_ = 1 + len(pa)
        G = np.zeros((NF, nf_, nf_)); Xy = np.zeros((NF, nf_)); yy = np.zeros(NF); sy = np.zeros(NF); ny = np.zeros(NF)
        for q in qs:
            i = lat.BI[q]; xi, yi = i % L, i // L; sites = np.array([((xi + dx) % L) + L * ((yi + dy) % L) for dx, dy in off]); S_ = s[:, sites]
            X = np.concatenate([np.ones((len(S_), 1)), S_[:, pa] * S_[:, pb]], 1); y = Zp[:, q]
            for f in range(NF):
                m = fold == f; Xf = X[m]; G[f] += Xf.T @ Xf; Xy[f] += Xf.T @ y[m]; yy[f] += y[m] @ y[m]; sy[f] += y[m].sum(); ny[f] += m.sum()
        r2 = []
        for f in range(NF):
            Gt = G.sum(0) - G[f]; sc = np.trace(Gt) / nf_; be = np.linalg.solve(Gt + 1e-6 * sc * np.eye(nf_), Xy.sum(0) - Xy[f]); mu = (sy.sum() - sy[f]) / (ny.sum() - ny[f])
            sse = yy[f] - 2 * be @ Xy[f] + be @ G[f] @ be; sst = yy[f] - 2 * mu * sy[f] + mu ** 2 * ny[f]; r2.append(1 - sse / sst)
        out[['J1x', 'J1y', 'J2d+', 'J2d-'][cl]] = dict(R2_held_mean=float(np.mean(r2)), R2_held_err=float(np.std(r2, ddof=1) / np.sqrt(NF)), n_features=int(nf_), n_patch_sites=int(no))
    out['mean'] = [float(np.mean([out[k]['R2_held_mean'] for k in out])), float(np.sqrt(np.sum([out[k]['R2_held_err'] ** 2 for k in out])) / 4)]
    return out


def psi4_part(DIR8, res3_rres):
    """psi_4 form (2016 pairing derivatives with tied copies + 16 seed coefficients), importance weights (Phi_4/Phi_3)^2 on the psi_3 Born rows."""
    P4 = old.load(f'{DIR8}/pieces_psi4.npz'); gid = P4['gid'].astype(np.int64); fold = (gid % 20) // 4; n = len(gid); w = (P4['val'] / P4['v3']) ** 2; w /= w.mean(); O = P4['O'].astype(np.float64); EL = P4['EL']
    ess = float(w.sum() ** 2 / (w ** 2).sum() / n); out = dict(n_rows=int(n), ess_fraction=ess, n_tangent_columns=int(O.shape[1])); rres = {f'{l:g}': np.zeros(n) for l in (1e-4, 1e-2)}; th = {k: [] for k in rres}
    for f in range(NF):
        te = np.flatnonzero(fold == f); tr = np.flatnonzero(fold != f); resid, _ = eig_proj(O, EL[:, None], tr, w)
        mu = np.average(EL[tr], weights=w[tr])
        for lam in (1e-4, 1e-2):
            e = resid(lam)[:, 0]; rres[f'{lam:g}'][te] = e[te]; ec = EL - mu; th[f'{lam:g}'].append(1 - np.sum(w[te] * e[te] ** 2) / np.sum(w[te] * ec[te] ** 2))
    out['tangent_share_held_weighted'] = {k: [float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(NF))] for k, v in th.items()}
    batch = gid % NJK; out['A'] = {}
    for l, r in rres.items():
        sh, er = old.decile_share(P4['val'] ** 2, r ** 2, batch, w); out['A'][l] = dict(r_share_by_decile=sh.tolist(), err=er.tolist())
    # psi_3 reference on the same rows (unweighted) from the psi_3 residuals r
    return out, P4


if __name__ == '__main__':
    P = old.load(f'{DIR}/{ {8: "pieces_psi3.npz", 6: "pieces_six.npz"}[SIZE] }'); P['gid'] = P['gid'].astype(np.int64); res = dict(size=SIZE, n_rows=int(len(P['codes'])), definition='ANSWER.md (item 91) eqs 2-6; kappa-only numbers under kappa_only_item89a')
    res['nsing_images'] = int(P['nsing']); res['nsing_images_seed_frame'] = int(P['nsing_seed'])
    am_ = A.anti_mask(P['codes'], lat); Zphys = np.where(am_, 1 + P['A'] + P['D'] + P['K'], -1.0); EL0 = -J.sum() / 4 - 0.5 * (P['Zs'] * J).sum(1)
    res['check_E_L_physical_vs_seed_frame_max_rel'] = float(np.abs((-J.sum() / 4 - 0.5 * (Zphys * J).sum(1)) - EL0).max() / np.abs(EL0).max())
    for fr, Zf in (('seed_frame', P['Zs']), ('physical_bond_frame', Zphys)):
        r_ = {}
        r_['D'], rres, EL = part_D_new(P, Zf, EL0); print(fr, 'D done', flush=True)
        if fr == 'seed_frame': res['A'] = part_A_new(P, rres); print('A done', flush=True)
        r_['B_cov'], Zp = part_B_new(P, Zf); print(fr, 'B cov done', flush=True)
        r_['C'] = part_C_new(P, Zp); print(fr, 'C done', flush=True)
        r_['B_patch'] = part_patch(P, Zp); print(fr, 'patch done', flush=True)
        res[fr] = r_
        if fr == 'seed_frame': rres_keep = rres
    rres = rres_keep
    json.dump(res, open(f'{DIR}/anatomy2_{SIZE}x{SIZE}.json', 'w'), indent=1, default=float)
    ko = {}; ko['A'], _ = old.part_A(P, 'psi'); ko['B1'] = old.part_B1(P); ko['B2'] = old.part_B2(P, (P['gid'] % 20) // 4); ko['C'] = old.part_C(P); res['kappa_only_item89a'] = ko; print('kappa-only done', flush=True)
    json.dump(res, open(f'{DIR}/anatomy2_{SIZE}x{SIZE}.json', 'w'), indent=1, default=float)
    if SIZE == 8 and os.path.exists(f'{DIR}/pieces_psi4.npz'):
        res['psi4'], P4 = psi4_part(DIR, rres)
        sub = {k: v[::3] for k, v in rres.items()}; Pr = dict(val=P['val'][::3], gid=P['gid'][::3]); assert (P['codes'][::3] == P4['codes']).all()
        res['psi3_same_rows_A'] = part_A_new(Pr, sub)
        json.dump(res, open(f'{DIR}/anatomy2_{SIZE}x{SIZE}.json', 'w'), indent=1, default=float)
    print('ALL DONE')
