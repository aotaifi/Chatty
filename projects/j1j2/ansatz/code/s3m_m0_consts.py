#!/usr/bin/env python3
"""s3m_m0_consts.py PARTSDIR OUTDIR --rows_idx rows_m0.npz [--nparts N] [--groups 16] [--nboot 200]
Step 1 of docs/designs/2026-12-08_bad_sign_start_8x8.md: merge of the E_L[M0] pass (s3_targets.py --guide M0, one dir PARTSDIR/part_<i> per row range) and, on the beta = 1 Born rows
of r8x8_poor/pool/rows.npz (Born rows of |B_0|^2 = |M0|^2, uniform weight), the vmc_moments.py estimator of M0 (real, w = 1):
  vt = m, h1' = m (E_L - E_ref), h2' = m [(H_xx - E_ref)(E_L - E_ref) + nbEL - E_ref (E_L - H_xx)]   (nbEL = sum_b HW_b m(x) m(y_b) |B_0(y_b)/B_0(x)| E_L(y_b))
  sums (vt^2, vt h1', h1'^2, h1' h2', h2'^2, vt h2') per (time block = rows.npz tblock, chain group), vmc_moments.analyse (jackknife over --groups chain groups),
  'seeds' = the two halves of the 640 chains (sorted chain ids), pooled = both.  alpha, E, E1 (Ritz E + alpha mu2), var as in vmc_moments (alpha < 0 = code sign convention of consts.json).
Writes OUTDIR/{EL,nbEL,diag,sgn_psi,sgn_rel,lnBre,nanti,elchk}.npy (merged, rows of --rows_idx order), vmc_s1.json, vmc_s2.json, vmc_pooled.json, E0_s1.npy, E0_s2.npy, E1_s1.npy, E1_s2.npy
(per time block, all chains of the half; tools/quotable.py series input), consts.json (format of inputs/consts.json, w = [1, 0], pooled), observables.json (round-1 observables, below), merge.json.
Round-1 observables (Born rows of M0, uniform; errors = bootstrap over the 640 chains, global sign of K by weight majority per resample), K = rb8_prod params_final (sign_BK/lnB_BK.npz cache, w_K of consts/M1known):
  u = 1 + alpha (E_L - E) with the pooled (alpha, E); psi_1 = M0 u.  D_0 = weight{sgn M0 != sgn K}, near-node share of D_0 (share of D_0 on the smaller-|M0| half = smaller |B_0|);
  D_1 = weight{sgn psi_1 != sgn K} and its near-node share (smaller |B_0 u| half);  F_ns = {E_L > H_xx} (neighbour-sum flip), F_L = {u < 0} (Lanczos flip): Born weight, cure (row disagrees with K before
  the flip) / spoil split, F_ns subset-of F_L count;  step-weight share of u < 0 rows sum_{u<0} |u - 1| / sum |u - 1|;  c = 1 + alpha (H_xx - E): min, max (c < 0 everywhere with alpha < 0 => every F_ns row is in F_L).
Checks (exit 2, nothing written but merge.json): parts contiguous and complete, S3_TARGETS DONE in every part log, all columns finite, max elchk <= 2e-9 (was 1e-9; 12-09 amp lead: 1 of 519,124 rows at 1.13e-9, median 7e-15, rounding near a node), rows_idx consistent with the parts' n_total.
Last line: 'S3M_M0_CONSTS OK ...' or 'S3M_M0_CONSTS FAIL ...'."""
import os, sys, json, glob, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('parts'); ap.add_argument('out'); ap.add_argument('--rows_idx', required=True); ap.add_argument('--nparts', type=int, default=0)
ap.add_argument('--groups', type=int, default=16); ap.add_argument('--nboot', type=int, default=200); ap.add_argument('--n_expected', type=int, default=0); ap.add_argument('--partial', action='store_true', help='TEST ONLY: allow a subset of the Born rows (probe output)')
ap.add_argument('--rows', default='/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/pool/rows.npz'); ap.add_argument('--bk', default='/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/sign_BK/lnB_BK.npz')
ap.add_argument('--consts_K', default='/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/consts/M1known/out/consts.json'); ap.add_argument('--params', default='/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); N = 64
COLS = ('EL', 'nbEL', 'diag', 'sgn_psi', 'sgn_rel', 'lnBre', 'nanti', 'elchk')
def die(m): json.dump(dict(fail=m), open(f'{a.out}/merge.json', 'w')); print('S3M_M0_CONSTS FAIL ' + m); sys.exit(2)
dirs = sorted(glob.glob(f'{a.parts}/part_*'), key=lambda d: int(d.rsplit('_', 1)[1]))
if not dirs: die(f'no part_* in {a.parts}')
if a.nparts and len(dirs) != a.nparts: die(f'{len(dirs)} part dirs, expected {a.nparts}')
P = []
for d in dirs:
    try: m = json.load(open(f'{d}/meta.json')); pg = json.load(open(f'{d}/progress.json')); sm = json.load(open(f'{d}/summary.json')); lg = open(f'{d}/targets.log').read()
    except Exception as e: die(f'{d}: {type(e).__name__} {e}')
    n = m['row_end'] - m['row_start']
    if m.get('guide_kind') != 'M0': die(f'{d}: meta guide_kind {m.get("guide_kind")} != M0')
    if m['n'] != n or pg['done'] != n: die(f'{d}: meta n {m["n"]}, range {n}, progress done {pg["done"]}')
    if 'S3_TARGETS DONE' not in lg: die(f'{d}: no S3_TARGETS DONE in targets.log')
    P.append(dict(d=d, m=m, n=n, sm=sm, a=m['row_start'], b=m['row_end']))
P.sort(key=lambda p: p['a']); nt = P[0]['m']['n_total']; pos = 0
for p in P:
    if p['m']['n_total'] != nt: die(f'{p["d"]}: n_total {p["m"]["n_total"]} != {nt}')
    if p['a'] != pos: die(f'{p["d"]}: starts at {p["a"]}, expected {pos} ({"gap" if p["a"] > pos else "overlap"})')
    pos = p['b']
if pos != nt: die(f'parts end at {pos}, n_total {nt}: rows missing')
IDX = np.load(a.rows_idx)['idx']
if a.n_expected: IDX = IDX[:a.n_expected]
if len(IDX) != nt: die(f'n_total {nt} != rows_idx {len(IDX)}')
C = {c: np.concatenate([np.load(f'{p["d"]}/{c}.npy') for p in P]) for c in COLS}
for c in COLS:
    if not np.all(np.isfinite(C[c])): die(f'non-finite values in {c}')
mx_elchk = float(C['elchk'].max())
if mx_elchk > 2e-9: die(f'max elchk {mx_elchk:.2e} > 2e-9 (walker E_L != stashed E_L[M0])')
RC = []
for p in P:
    f = f'{p["d"]}/recheck.json'
    if not os.path.exists(f): die(f'{p["d"]}: no recheck.json')
    RC.append(json.load(open(f)))
rc_max = max(r['max_rel'] for r in RC); nb_max = max(r.get('nb_max_rel', 0.0) for r in RC); n_nb = sum(r.get('nb_rows', 0) for r in RC)
if rc_max > 1e-9 or nb_max > 1e-9: die(f'recheck E_L max_rel {rc_max:.2e} / nbEL max_rel {nb_max:.2e} > 1e-9')
rech = [p['sm'].get('recheck_max_rel', 0.0) for p in P]; rep = sum(p['sm']['repaired_share'] * p['sm']['rows_since_resume'] for p in P) / max(1, sum(p['sm']['rows_since_resume'] for p in P))
for c in COLS: np.save(f'{a.out}/{c}.npy', C[c])
merge = dict(recheck_EL_rows=sum(r['n'] for r in RC), recheck_EL_max_rel=rc_max, recheck_nbEL_rows=n_nb, recheck_nbEL_max_rel=nb_max, msign=P[0]['m'].get('guide', {}).get('msign', 'marshall'), n=nt, n_parts=len(P), max_elchk=mx_elchk, repaired_share=rep, recheck_max_rel=max(rech), worst_post=max(p['sm']['worst_post'] for p in P), recheck_rows=sum(p['sm']['recheck_rows'] for p in P))
json.dump(merge, open(f'{a.out}/merge.json', 'w'), indent=1)
# ---------------------------------------------------------------- Born rows: moments (vmc_moments.analyse), two halves of the chains
R = np.load(a.rows); beta = R['beta'][IDX]; born = beta == 1.0; ib_all = np.nonzero(R['beta'] == 1.0)[0]
pr = IDX[born]; srt = np.argsort(pr); pr = pr[srt]
if not a.partial and not np.array_equal(pr, ib_all): die(f'rows_idx Born rows ({len(pr)}) != all beta = 1 rows of the pool ({len(ib_all)})')
sel = np.nonzero(born)[0][srt]                                                      # positions (in the merged columns) of the Born rows, in pool order (= lnB_BK order)
EL = C['EL'][sel]; nb = C['nbEL'][sel]; Hd = C['diag'][sel]; m = C['sgn_psi'][sel].astype(np.float64); lnB = C['lnBre'][sel]
if np.max(np.abs(lnB - R['lnB'][pr])) > 1e-9: die(f'lnBre vs pool stored lnB max diff {np.max(np.abs(lnB - R["lnB"][pr])):.2e}')
chain = R['chain'][pr]; tb = R['tblock'][pr]; uc = np.unique(chain); nsw = int(tb.max()) + 1
VMD = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/gfmc_fn_lattice'; sys.path.insert(0, VMD); from vmc_moments import analyse, series   # vmc_moments.py sha256 937f0ed8... (M1's consts)
import hashlib; VM_SHA = hashlib.sha256(open(f'{VMD}/vmc_moments.py', 'rb').read()).hexdigest()
E_ref = float(EL.mean())
import s3_lib as L3
terms = L3.m0_moment_terms(EL, nb, Hd, E_ref)                                      # (vt^2, vt h1', h1'^2, h1' h2', h2'^2, vt h2') / m where linear
def sums_of(chs):
    k = np.isin(chain, chs); G = a.groups; gid = np.searchsorted(chs, chain[k]) % G; S = np.zeros((nsw, G, 6)); np.add.at(S, (tb[k], gid), terms[k]); return S, len(chs)
half = len(uc) // 2; res = {}
for nm, chs in (('s1', uc[:half]), ('s2', uc[half:]), ('pooled', uc)):
    S, nc = sums_of(chs); r = analyse(S, E_ref, N, nc, nsw); r.update(vmc_moments_sha256=VM_SHA, n_chains=nc, chains=[int(chs[0]), int(chs[-1])], sweeps=nsw, E_ref=E_ref); res[nm] = r
    json.dump(r, open(f'{a.out}/vmc_{nm}.json', 'w'), indent=1, default=float)
    if nm != 'pooled':
        E0, E1 = series(S, E_ref); np.save(f'{a.out}/E0_{nm}.npy', E0 / N); np.save(f'{a.out}/E1_{nm}.npy', E1 / N)
po = res['pooled']
consts = dict(alpha=po['alpha']['value'], E=po['E']['value'], w=[1.0, 0.0], source=f'{a.out}/vmc_pooled.json', params=a.params,
              note='M0 = Marshall x |B_0| (B_0 = rb8_prod params_00100), bad-sign start (docs/designs/2026-12-08_bad_sign_start_8x8.md step 1): vmc_moments.analyse on the 449,920 beta = 1 Born rows of r8x8_poor/pool '
                   '(E_L[M0] pass s3_targets.py --guide M0), pooled over the two chain halves; w = 1 (M0 real); E1_ritz, var in vmc_pooled.json',
              alpha_err=po['alpha']['err'], E_err=po['E']['err'], E1_ritz=po['E']['value'] + po['alpha']['value'] * po['var']['value'], E1=po['E1']['value'], E1_err=po['E1']['err'], var=po['var']['value'], var_err=po['var']['err'], check_h2=po['check_h2'])
json.dump(consts, open(f'{a.out}/consts.json', 'w'), indent=1, default=float)
# ---------------------------------------------------------------- round-1 observables
al, E = consts['alpha'], consts['E']; u = 1.0 + al * (EL - E); c = 1.0 + al * (Hd - E)
BK = np.load(a.bk); pos = np.searchsorted(ib_all, pr); assert np.array_equal(ib_all[pos], pr); BKw = BK['words'][pos]; assert np.array_equal(BKw, R['words'][pr]), 'lnB_BK words != Born rows'
lnB_K = BK['lnB_K'][pos]; lnB_B = BK['lnB_B'][pos]
wK = complex(*json.load(open(a.consts_K))['w']); sK = np.where(np.real(wK * np.exp(1j * lnB_K.imag)) >= 0, 1.0, -1.0)
wB = complex(*json.load(open('/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/inputs/consts.json'))['w']); sB = np.where(np.real(wB * np.exp(1j * lnB_B.imag)) >= 0, 1.0, -1.0)
s1 = m * np.where(u >= 0, 1.0, -1.0); a1 = np.exp(lnB - lnB.max()) * np.abs(u)
Fns = EL > Hd; FL = u < 0
idx_c = np.searchsorted(uc, chain); o_ = np.argsort(idx_c); st = np.searchsorted(idx_c[o_], np.arange(len(uc) + 1)); groups = [o_[st[k]:st[k + 1]] for k in range(len(uc))]
def obs(ix):
    sk = sK[ix]; mm = m[ix]; sk = -sk if np.sum(mm * sk) < 0 else sk                  # global sign of K by weight majority against M0
    bad0 = mm != sk; s1i = s1[ix]; bad1 = s1i != sk; n = len(ix)
    lb = lnB[ix]; small0 = lb < np.median(lb); aa = a1[ix]; small1 = aa < np.median(aa)
    fn, fl = Fns[ix], FL[ix]; uu = u[ix]
    return dict(D0=bad0.mean(), D0_nearnode_share=(bad0 & small0).sum() / max(1, bad0.sum()), D1=bad1.mean(), D1_nearnode_share=(bad1 & small1).sum() / max(1, bad1.sum()),
                D1_vs_B0=float(np.mean(s1i != sB[ix])),
                w_Fns=fn.mean(), w_Fns_cure=(fn & bad0).mean(), w_Fns_spoil=(fn & ~bad0).mean(), cure_share_Fns=(fn & bad0).sum() / max(1, fn.sum()),
                w_FL=fl.mean(), w_FL_cure=(fl & bad0).mean(), w_FL_spoil=(fl & ~bad0).mean(), cure_share_FL=(fl & bad0).sum() / max(1, fl.sum()),
                w_Fns_not_FL=(fn & ~fl).mean(), Fns_over_D0=fn.mean() / max(1e-300, bad0.mean()),
                step_share_u_neg=np.abs(uu[fl] - 1).sum() / np.abs(uu - 1).sum(), K_flipped=bool(np.sum(m[ix] * sK[ix]) < 0))
full = obs(np.arange(len(EL))); rng = np.random.default_rng(20261208); B = []
for _ in range(a.nboot): B.append(obs(np.concatenate([groups[k] for k in rng.integers(0, len(uc), len(uc))])))
OBS = {k: dict(value=float(v), err=float(np.std([b[k] for b in B], ddof=1))) for k, v in full.items() if k != 'K_flipped'}
OBS.update(K_flipped=full['K_flipped'], c_min=float(c.min()), c_max=float(c.max()), n_c_nonneg=int((c >= 0).sum()), n_Fns=int(Fns.sum()), n_FL=int(FL.sum()), n_Fns_not_FL=int((Fns & ~FL).sum()),
           alpha=al, E=E, var_site=po['per_site']['var']['value'], var_site_err=po['per_site']['var']['err'], pred_gain_site=abs(al) * po['var']['value'] / N,
           u_min=float(u.min()), u_max=float(u.max()), n_born=len(EL), n_chains=len(uc), nboot=a.nboot,
           note='Born weight of M0 (uniform on the beta = 1 rows); cure = flipped row disagrees with K (global sign by weight majority) before the flip; near-node share = share of D on the smaller-amplitude half; pred_gain_site = |alpha| var / N (FN-lead rule)')
json.dump(OBS, open(f'{a.out}/observables.json', 'w'), indent=1, default=float)
print('S3M_M0_CONSTS OK n=%d born=%d E_site=%.6f(%.0e) var_site=%.5f alpha=%.5f(%.0e) E1_site=%.6f E1ritz_site=%.6f check_h2=%.4f s1_E=%.6f s2_E=%.6f s1_alpha=%.4f s2_alpha=%.4f D0=%.4e D1=%.4e w_Fns=%.3e w_FL=%.3e c=[%.3f,%.3f] elchk=%.1e' % (
    nt, len(EL), po['per_site']['E']['value'], po['per_site']['E']['err'], po['per_site']['var']['value'], al, po['alpha']['err'], po['per_site']['E1']['value'], consts['E1_ritz'] / N,
    po['check_h2']['s2_over_s2b'], res['s1']['per_site']['E']['value'], res['s2']['per_site']['E']['value'], res['s1']['alpha']['value'], res['s2']['alpha']['value'],
    OBS['D0']['value'], OBS['D1']['value'], OBS['w_Fns']['value'], OBS['w_FL']['value'], OBS['c_min'], OBS['c_max'], mx_elchk))
