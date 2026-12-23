"""il_cand6A.py STAGE RUNDIR (STAGE = prep | pass | post): part (A) of the candidate-pieces design at exact 6x6
(docs/designs/2026-12-23_candidate_pieces_6x6.md; FN-lead item 154c: scoring on the tangent-projected values).

Pieces: the 144 bond copies F_b = S_b / val, S_b = sum_g e det (Q_b f Q_b^T)[U_g, D_g] (et6_lib.fused, production kernel, same call as et6_pass.py),
on the S6 start state (fnslope_pp base.npz / f_base.npy).  One pass over the 15,804,956 point-orbit representatives (weights W = n x orbit size) contracts
the columns X = [val, Jac(1296), S_b(144)] with the targets T = (1, L_B rho^2, L_A rho^2, L_B rho, E_L) under the weight W val (psi^2 metric with
psi = kappa0 val) and with r_v = (H psi - E psi)/kappa0 under W (the Gram's own S_E column, for the known case against plainA.json).
Scores, centred:  S_E = 2 Cov(F, E_L);  S_F = -Cov(F, L_B rho^2)/<rho^2>;  broken: L_A rho^2;  leading order (item 149c / 152b): -2 Cov(F, L_B rho)/<rho>;
m = (S_E - S_F)/S_E.  Projected: F minus its regression on the f tangent O_k = Jac_k/val (Cov(O,O), Cov(O,F) from the exact Gram G.npz,
pseudo-inverse with relative eigenvalue cut 1e-10; 1e-8 and 1e-12 alongside); the O_k scores come from the same contraction.
Known case: (i) S_E per bond from the contraction = plainA.json (Gram) to 1e-8 relative, raw and projected; (ii) zeta, eta through the same contraction
and scoring code against special_pieces.json; (iii) S_F of the tangent O_k against the fs_pass gradient g (amplib g_true).
Inputs: /scratch/a/A.Otaifi/cand6_data/{L_B_rho,L_B_rho2,L_A_rho2,zeta}.npy (written by il_cand6.py MODE=B, same state)."""
import os, sys, json, time, glob
import numpy as np
STAGE, RUN = sys.argv[1], os.path.abspath(sys.argv[2]); os.makedirs(RUN, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, '..')
for d in ('symK6', 'fngrad', 'exacttables', 'anatomy'): sys.path.insert(0, os.path.join(CODE, d))
T0 = time.time()
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:8.1f}s PROGRESS cand6A {STAGE}', *a, flush=True)
DAT = '/scratch/a/A.Otaifi/symK_6x6_data'; FS = '/scratch/a/A.Otaifi/fnslope_pp_data'; ET = '/scratch/a/A.Otaifi/exact_tables_6x6'; CK = '/scratch/a/A.Otaifi/cand6_data'
SPECIAL = '/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/special_pieces_6x6/special_pieces.json'
PLAINA = '/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/candidate_pieces_6x6/plainA.json'
REPS = os.environ.get('CAND6A_REPS', f'{CK}/reps_partA.npz'); ACC = os.environ.get('CAND6A_ACC', f'{CK}/acc_partA.npz')
TNAMES = ['one', 'L_B_rho2', 'L_A_rho2', 'L_B_rho', 'E_L']
CUTS = (1e-8, 1e-10, 1e-12); CUT0 = 1e-10


def contract(X, w, T):
    """the one accumulation used for every piece: C[col, t] = sum_rows X[row, col] w[row] T[row, t]."""
    return X.T @ (w[:, None] * T)


def scores(C, rho2m, rb, cols):
    """C (ncol, 5) sums with column 0 the unit column (F = X/X_0); returns centred scores of the columns cols."""
    nrm = C[0, 0]; Tm = C[0] / nrm; Fm = C[cols, 0] / nrm; FT = C[cols] / nrm
    cov = FT - np.outer(Fm, Tm)
    return dict(mean=Fm, S_E=2 * cov[:, 4], S_F=-cov[:, 1] / rho2m, S_F_broken=-cov[:, 2] / rho2m, S_F_lo=-2 * cov[:, 3] / rb)


# ------------------------------------------------------------------------------------------------------------------- prep: targets at the orbit reps
if STAGE == 'prep':
    z = np.load(f'{ET}/ids.npz'); ids, osz = z['ids'], z['osz']
    n = np.load(f'{DAT}/n.npy').astype(np.float64); W = n[ids] * osz
    zb = np.load(f'{FS}/base.npz'); psi_raw = zb['psi'].astype(np.float64); phi = zb['phi'].astype(np.float64); del zb
    hv = np.load(f'{FS}/hv.npz'); Hp = hv['gm0'].astype(np.float64); Eb = float(hv['Ebar']); del hv
    k0 = float(np.load(f'{ET}/G.npz', allow_pickle=True)['kappa0'])
    rv = (Hp[ids] - Eb * psi_raw[ids]) / k0                                  # exactly the Gram's r column (et6_pass.py)
    psi = psi_raw / np.sqrt(np.sum(n * psi_raw * psi_raw)); del psi_raw     # il_cand6.py MODE=B conventions from here
    EL = Hp / psi; del Hp
    phi = np.abs(phi); phi /= np.sqrt(np.sum(n * phi * phi)); p = n * psi * psi; p /= p.sum()
    rho = phi / np.maximum(np.abs(psi), 1e-15); del phi; rb = float(np.sum(p * rho)); rho2m = float(np.sum(p * rho * rho))
    L = {k: np.load(f'{CK}/{k}.npy', mmap_mode='r') for k in ('L_B_rho2', 'L_A_rho2', 'L_B_rho')}
    T = np.stack([np.ones(len(ids)), L['L_B_rho2'][ids], L['L_A_rho2'][ids], L['L_B_rho'][ids], EL[ids]], 1)
    zeta = np.load(f'{CK}/zeta.npy', mmap_mode='r')[ids]; eta = rho[ids] / rb - 1.0; psi_i = psi[ids]
    np.savez(REPS, ids=ids, W=W, rv=rv, T=T, zeta=zeta, eta=eta, psi=psi_i, rb=rb, rho2m=rho2m, Eb=Eb, k0=k0)
    log('DONE', dict(n_reps=len(ids), wsum=float(W.sum()), rb=rb, rho2m=rho2m, Eb=Eb, k0=k0)); sys.exit(0)

# ------------------------------------------------------------------------------------------------------------------- pass: the fused kernel over all orbit reps
if STAGE == 'pass':
    import numba, anat_lib as A, et6_lib as E
    NT = numba.get_num_threads(); BLK = int(os.environ.get('BLK', '4096')); EVERY = int(os.environ.get('EVERY', '60'))
    f = np.load(f'{FS}/f_base.npy'); lat = A.Lat(6); MSb, PSb, MMb = E.bond_tables(lat)
    Z = (np.zeros((0, 2, 4), np.int64), np.zeros((0, 2, 4), np.int64), np.zeros((0, 2), np.int64), np.zeros(0, np.int64))
    R = np.load(f'{DAT}/R.npy', mmap_mode='r'); z = np.load(REPS); ids, W, rv, T = z['ids'], z['W'], z['rv'], z['T']; NR = len(ids)
    if os.path.exists(ACC):
        a = np.load(ACC); C = a['C'].copy(); Crv = a['Crv'].copy(); nxt = int(a['next']); nsing = int(a['nsing']); log('resumed at', nxt)
    else:
        C = np.zeros((1 + 1296 + lat.nb, 5)); Crv = np.zeros(1 + 1296 + lat.nb); nxt = 0; nsing = 0
    t_start = time.time(); r_start = nxt; nb_ = 0
    def save():
        np.savez(ACC + '.tmp.npz', C=C, Crv=Crv, next=nxt, nsing=nsing); os.replace(ACC + '.tmp.npz', ACC)
    while nxt < NR:
        hi = min(NR, nxt + BLK); codes = np.ascontiguousarray(R[ids[nxt:hi]]).astype(np.uint64)
        val, Jac, S, _, ns = E.fused(f, codes, lat.IMG, lat.FL, MSb, PSb, MMb, *Z, 0)
        X = np.concatenate([val[:, None], Jac, S], 1); w = W[nxt:hi]
        C += contract(X, w * val, T[nxt:hi]); Crv += X.T @ (w * rv[nxt:hi]); nsing += int(ns); nxt = hi; nb_ += 1
        if nb_ % EVERY == 0 or nxt == NR:
            save(); rate = (time.time() - t_start) / (nxt - r_start)
            log('rows', nxt, NR, 's/row(wall)', round(rate, 6), 'eta_h', round(rate * (NR - nxt) / 3600, 2), 'core_h_full_pass', round(rate * NT * NR / 3600, 1), 'nsing', nsing)
    log('DONE', dict(rows=nxt, nsing=nsing, core_h=(time.time() - T0) / 3600 * NT)); sys.exit(0)

# ------------------------------------------------------------------------------------------------------------------- post: scores, known cases, broken, predictions
assert STAGE == 'post', STAGE
z = np.load(REPS); a = np.load(ACC); C = a['C']; Crv = a['Crv']; rho2m = float(z['rho2m']); rb = float(z['rb']); assert int(a['next']) == len(z['ids'])
NJ = 1296; NB = C.shape[0] - 1 - NJ; JC = np.arange(1, 1 + NJ); SC = np.arange(1 + NJ, 1 + NJ + NB)
g = np.load(f'{ET}/G.npz', allow_pickle=True); G = g['G']; lay = json.loads(str(g['layout']))
gv = lay['val']; gJ = slice(*lay['jac']); gS = slice(*lay['S']); gvv = G[gv, gv]
Om = G[gJ, gv] / gvv; COO = G[gJ, gJ] / gvv - np.outer(Om, Om); Fm_G = G[gS, gv] / gvv; COF = G[gJ, gS] / gvv - np.outer(Om, Fm_G)
var = np.diag(G[gS, gS]) / gvv - Fm_G ** 2
checks = dict(val_norm_vs_Gram_rel=float(C[0, 0] / gvv - 1), rv_col_vs_Gram_rel=float(np.abs(Crv - G[:1 + NJ + NB, lay['r']]).max() / np.abs(G[:1 + NJ + NB, lay['r']]).max()),
              nsing=int(a['nsing']))
sB = scores(C, rho2m, rb, SC); sO = scores(C, rho2m, rb, JC)
SE_rv_B = 2 * Crv[SC] / C[0, 0]; SE_rv_O = 2 * Crv[JC] / C[0, 0]           # the Gram's S_E (E = Ebar, r column) through the new contraction
def project(cut):
    ev, V = np.linalg.eigh(0.5 * (COO + COO.T)); keep = ev > cut * ev[-1]; Bm = V[:, keep] @ ((V[:, keep].T @ COF) / ev[keep][:, None])
    out = {k: sB[k] - Bm.T @ sO[k] for k in ('S_E', 'S_F', 'S_F_broken', 'S_F_lo')}
    out['S_E_rv'] = SE_rv_B - Bm.T @ SE_rv_O; out['var'] = var - np.einsum('kb,kb->b', COF, Bm); out['nkeep'] = int(keep.sum()); return out
P = {c: project(c) for c in CUTS}; P0 = P[CUT0]
pa = json.load(open(PLAINA)); pr = pa['rows']
known_A = dict(S_E_raw_max_rel=float(max(abs(SE_rv_B[b] / pr[b]['S_E_raw'] - 1) for b in range(NB))),
               S_E_perp_max_rel=float(max(abs(P0['S_E_rv'][b] / pr[b]['S_E_perp'] - 1) for b in range(NB))),
               S_E_psi_metric_vs_rv_max_rel=float(np.abs(sB['S_E'] / SE_rv_B - 1).max()))
known_A['PASS_1e-8'] = bool(known_A['S_E_raw_max_rel'] < 1e-8 and known_A['S_E_perp_max_rel'] < 1e-8)
mom = [np.load(f) for f in sorted(glob.glob(f'{FS}/moments_[0-9]*.npz'))]; g_fs = sum(m['g'] for m in mom) / sum(float(m['nrm']) for m in mom)
known_O = dict(S_F_tangent_vs_fs_gradient_rel=float(np.abs(sO['S_F'] - g_fs).max() / np.abs(g_fs).max()))
# zeta, eta through the same contraction and scoring (unit column 1, weight W psi^2)
Xz = np.stack([np.ones(len(z['ids'])), z['zeta'], z['eta']], 1); Cz = contract(Xz, z['W'] * z['psi'] ** 2, z['T']); sz = scores(Cz, rho2m, rb, [1, 2])
spj = json.load(open(SPECIAL))['pieces']; known_z = {}
for i, k in enumerate(('zeta', 'eta')):
    known_z[k] = dict(S_E=float(sz['S_E'][i]), S_F=float(sz['S_F'][i]), rel_S_E=float(abs(sz['S_E'][i] / spj[k]['S_E'] - 1)), rel_S_F=float(abs(sz['S_F'][i] / spj[k]['S_F'] - 1)))
known_z['zeta_minus_eta'] = dict(rel_S_E=float(abs((sz['S_E'][0] - sz['S_E'][1]) / spj['zeta_minus_eta']['S_E'] - 1)), rel_S_F=float(abs((sz['S_F'][0] - sz['S_F'][1]) / spj['zeta_minus_eta']['S_F'] - 1)))
known_z['PASS_1e-8'] = bool(max(v['rel_S_E'] for v in known_z.values() if isinstance(v, dict)) < 1e-8 and max(v['rel_S_F'] for v in known_z.values() if isinstance(v, dict)) < 1e-8)
# rows
def mm(se, sf): return (se - sf) / se
rows = []
for b in range(NB):
    r = dict(bond=b, i=pr[b]['i'], j=pr[b]['j'], J=pr[b]['J'])
    for tag, src in (('raw', dict(S_E=SE_rv_B, S_F=sB['S_F'], S_F_broken=sB['S_F_broken'], S_F_lo=sB['S_F_lo'], var=var)),
                     ('perp', dict(S_E=P0['S_E_rv'], S_F=P0['S_F'], S_F_broken=P0['S_F_broken'], S_F_lo=P0['S_F_lo'], var=P0['var']))):
        se, sf, sfb, sfl, vv = (float(src[k][b]) for k in ('S_E', 'S_F', 'S_F_broken', 'S_F_lo', 'var'))
        r.update({f'S_E_{tag}': se, f'S_F_{tag}': sf, f'S_F_broken_{tag}': sfb, f'S_F_lo_{tag}': sfl, f'var_{tag}': vv, f'm_{tag}': mm(se, sf),
                  f'm_broken_{tag}': mm(se, sfb), f'm_lo_{tag}': mm(se, sfl), f'lo_rel_err_{tag}': (sfl - sf) / sf, f'gain_unit_{tag}': se * se / vv})
    r['m_perp_cut_spread'] = float(max(abs(mm(P[c]['S_E_rv'][b], P[c]['S_F'][b]) - r['m_perp']) for c in CUTS))
    rows.append(r)
# predictions on the projected values; gain proxy (no curvature): S_E^2 / Var of the projected piece (= |S_E|^2 of the unit-variance piece, 4x4 convention);
# the unnormalised |S_E|^2 alongside
def predictions(gkey):
    gain = np.array([(r['S_E_perp'] ** 2 / r['var_perp']) if gkey == 'unit' else r['S_E_perp'] ** 2 for r in rows]); m = np.array([r['m_perp'] for r in rows])
    first = int(np.argmax(gain)); top = np.flatnonzero(gain >= gain.max() / 3); wg = gain * (1 - m) ** 2; ratio = wg / wg[first]; others = [b for b in range(NB) if b != first]
    best_other = max(others, key=lambda b: ratio[b]); lo = np.array([abs(r['lo_rel_err_perp']) for r in rows]); dmb = np.array([abs(r['m_broken_perp'] - r['m_perp']) for r in rows])
    return dict(gain=gkey, first_by_gain=first, n_within_factor3=int(len(top)), within_factor3=top.tolist(),
                P1_share_abs_m_le_0p25=float(np.mean(np.abs(m[top]) <= 0.25)), P1_held=bool(np.mean(np.abs(m[top]) <= 0.25) >= 0.75),
                median_m_top=float(np.median(m[top])), median_abs_m_top=float(np.median(np.abs(m[top]))),
                P2_first_after_weight=int(np.argmax(wg)), P2_held=bool(int(np.argmax(wg)) == first),
                P3_share_lo_within_10pct=float(np.mean(lo[top] <= 0.10)), P3_median_lo_rel=float(np.median(lo[top])), P3_held=bool(np.mean(lo[top] <= 0.10) >= 0.75),
                KILL_ratio_max=float(ratio[best_other]), KILL_best_other=int(best_other), KILL_fired=bool(ratio[best_other] >= 1.3),
                broken_median_abs_dm_top=float(np.median(dmb[top])), broken_min_abs_dm_top=float(dmb[top].min()), broken_share_dm_gt_0p2_top=float(np.mean(dmb[top] > 0.2)),
                broken_median_abs_dm_all=float(np.median(dmb)))
pred = dict(unit=predictions('unit'), plain_abs_SE2=predictions('abs'))
res = dict(design='docs/designs/2026-12-23_candidate_pieces_6x6.md', scoring='projected (item 154c)', cut_used=CUT0, nkeep={str(c): P[c]['nkeep'] for c in CUTS},
           rho2m=rho2m, rb=rb, checks=checks, known_A=known_A, known_tangent=known_O, known_special=known_z, predictions=pred, rows=rows,
           median_m_perp_all=float(np.median([r['m_perp'] for r in rows])), median_m_raw_all=float(np.median([r['m_raw'] for r in rows])))
json.dump(res, open(os.path.join(RUN, 'resultsA.json'), 'w'), indent=1, default=float)
json.dump(dict(known_A=known_A, known_tangent=known_O, known_special=known_z, checks=checks), open(os.path.join(RUN, 'known_caseA.json'), 'w'), indent=1, default=float)
json.dump({k: {kk: v[kk] for kk in v if kk.startswith('broken')} for k, v in pred.items()}, open(os.path.join(RUN, 'brokenA.json'), 'w'), indent=1)
u = pred['unit']
print(f"CAND6A VERDICT known_A {'PASS' if known_A['PASS_1e-8'] else 'FAIL'} ({known_A['S_E_raw_max_rel']:.1e}/{known_A['S_E_perp_max_rel']:.1e}) "
      f"known_special {'PASS' if known_z['PASS_1e-8'] else 'FAIL'} broken_median_dm {u['broken_median_abs_dm_top']:.3f} "
      f"P1 {u['P1_share_abs_m_le_0p25']:.2f} P2 {'held' if u['P2_held'] else 'missed'} P3 {u['P3_share_lo_within_10pct']:.2f} KILL {u['KILL_ratio_max']:.3f} {'FIRED' if u['KILL_fired'] else 'not fired'}", flush=True)
log('DONE')
