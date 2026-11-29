#!/usr/bin/env python3
"""standin_cols.py SIGMA OUTDIR [--known] : STORAGE_PROBLEM.md 'LEARNED STAND-IN FOR THE WHOLE INNER SUM, 6x6, REGISTERED'.
Step columns of round 0 under S_R1 computed on a stand-in table sigma (ln|amplitude| per rep) instead of on chi_0:
  E_L[sigma](x) = Hmag(a)/a, a = exp(sigma - max sigma) (round_map.py's own Hmag, all bonds);  d = E_L - E;
  lG = lanc(sigma, d, alpha);  c1 = lG - sigma (= round_map l_part);  c2 = 1.307 f_J[lG](E') (= round_map lA_next - sigma - l_part).
alpha, E, E' are FIXED to round 0's values on chi_0 (c6_trunc cols/cols.json: alpha -0.121589, E = moments(chi_0), E' = cycle6_store/map0
round_map.json Eprime_used), identical for every sigma, so the columns are deterministic functions of the configuration given sigma.
Machinery: the head of the unmodified round_map.py (sha 30edb2fc) exec'd under S_R1, exactly as trunc_cols.py.
Outputs OUTDIR/c1_si.npy, OUTDIR/c2_si.npy (float64), OUTDIR/cols.json.
--known: SIGMA must be chi_0 (x1fit t_R). Checks c1 vs cycle6_store/map0/l_part (ce35da48) and c2 vs c6_c2/c2_0 (ae43125f) to <= 1e-10
  (exit 2 on failure), then the broken check: +0.05 on 1% of the reps (rng 20261129), c2 must change.
  Then the edge test sigma = 0 (a constant stand-in, the far end of the shuffled arm): reports whether c1, c2 stay finite."""
import os, sys, json, time, hashlib
sys.dont_write_bytecode = True
import numpy as np
args = [a for a in sys.argv[1:] if not a.startswith('--')]; KNOWN = '--known' in sys.argv
SIG, OUT = args; OUTD = OUT; os.makedirs(OUT, exist_ok=True)       # round_map's head rebinds OUT, so outputs use OUTD
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'; sys.path.insert(0, WT)
import bond_split as BS
RMAP = f'{WT}/round_map.py'; RMAP_SHA = '30edb2fcc1c1b29b3133ab0244cb48798e2dc52f99ca1639bca493ae8d649ef1'
SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
SR1 = f'{SC}/cycle5_r1/S_R1.npy'; CHI0 = f'{SC}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'
KC2 = (f'{SC}/c6_c2/c2_0.npy', 'ae43125f4577f989af4e9374618fe00f'); KL = (f'{SC}/cycle6_store/map0/l_part.npy', 'ce35da4855b1604b70f8e3f3af382aea')
RJM = json.load(open(f'{SC}/cycle6_store/map0/round_map.json')); CJS = json.load(open(f'{SC}/c6_trunc/cols/cols.json'))
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
def md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
assert hashlib.sha256(open(RMAP, 'rb').read()).hexdigest() == RMAP_SHA, 'round_map changed'
assert md5(SR1) == 'ecb4b8b5c2f6f08a56ac0c602685387a' and md5(CHI0) == '4db4075d9b02720ca464b4fc3628c15e'
BS.S2 = SR1
sys.argv = [RMAP, CHI0, f'{OUT}/_rm']; __file__ = RMAP
src = open(RMAP).read(); head = src.split("ak, d, cache = search(lA0, 'start')")[0]; assert head != src
exec(compile(head, RMAP, 'exec'), globals())          # defines K, Vm, D0, Hmag, moments, lanc, fJ_and_VsK, s, n, lA0 (= chi_0), CJ, D
assert np.array_equal(s, np.load(SR1).astype(np.float64))
E, _d0 = moments(lA0); del _d0; al = round(float(RJM['alpha_start']), 6); Ep = RJM['Eprime_used']
assert E == CJS['E'] and al == CJS['alpha'] and Ep == CJS['Eprime'], 'alpha/E/Eprime differ from c6_trunc cols.json'
log(f'fixed constants (= c6_trunc cols.json): E {E!r} alpha {al} Eprime {Ep!r}')
def columns(sig):
    """c1, c2, nbad on a stand-in table sig (ln|amplitude|, shape (D,)); shift-invariant up to float rounding"""
    a = np.exp(sig - sig.max()); EL = Hmag(a) / a; assert np.isfinite(EL).all(), 'nonfinite E_L'
    lG = lanc(sig, EL - E, al); c1 = lG - sig; fj, _vk, nb = fJ_and_VsK(lG, Ep); c2 = CJ * fj
    return c1, c2, nb
res = dict(sigma=SIG, sigma_md5=md5(SIG), alpha=al, E=E, Eprime=Ep, S_R1=SR1, rmap_sha=RMAP_SHA, known_mode=KNOWN)
def dump(): res['sec'] = time.time() - T0; json.dump(res, open(f'{OUTD}/cols.json.tmp', 'w'), indent=1, default=float); os.replace(f'{OUTD}/cols.json.tmp', f'{OUTD}/cols.json')
sig = np.load(SIG).astype(np.float64); assert sig.shape == (D,) and np.isfinite(sig).all(), 'bad sigma table'
if KNOWN: assert res['sigma_md5'] == md5(CHI0), '--known needs SIGMA = chi_0'
c1, c2, nb = columns(sig); fin = bool(np.isfinite(c1).all() and np.isfinite(c2).all())
res.update(nbad=nb, finite=fin, c1_range=[float(np.nanmin(c1)), float(np.nanmax(c1))], c2_range=[float(np.nanmin(c2)), float(np.nanmax(c2))])
log(f'columns: nbad {nb} finite {fin} c1 range {res["c1_range"]} c2 range {res["c2_range"]}')
if not fin: dump(); log('VERDICT_SI_COLS FAILED nonfinite columns'); sys.exit(3)
np.save(f'{OUTD}/c1_si.npy', c1); np.save(f'{OUTD}/c2_si.npy', c2); res.update(c1_md5=md5(f'{OUTD}/c1_si.npy'), c2_md5=md5(f'{OUTD}/c2_si.npy')); dump()
if KNOWN:
    kc2 = np.load(KC2[0]); kl = np.load(KL[0]); assert md5(KC2[0]) == KC2[1] and md5(KL[0]) == KL[1]
    k = dict(c1_vs_l_part=float(np.abs(c1 - kl).max()), c2_vs_c2_0=float(np.abs(c2 - kc2).max()), c1_md5_equal=res['c1_md5'] == KL[1], c2_md5_equal=res['c2_md5'] == KC2[1])
    res['known'] = k; dump(); log(f'KNOWN CASE {k}')
    if not (k['c1_vs_l_part'] <= 1e-10 and k['c2_vs_c2_0'] <= 1e-10): log('VERDICT_SI_COLS FAILED known case'); sys.exit(2)
    rng = np.random.default_rng(20261129); ix = rng.choice(D, D // 100, replace=False); sp_ = sig.copy(); sp_[ix] += 0.05
    c1b, c2b, nbb = columns(sp_); dc = np.abs(c2b - c2); dc1 = np.abs(c1b - c1)
    res['broken'] = dict(n_perturbed=int(len(ix)), delta=0.05, max_abs_dc2=float(np.nanmax(dc)), rows_dc2_gt_1e10=int((dc > 1e-10).sum()), rms_dc2=float(np.sqrt(np.nanmean(dc ** 2))),
                         max_abs_dc1=float(np.nanmax(dc1)), rows_dc1_gt_1e10=int((dc1 > 1e-10).sum()), nbad=nbb); dump(); log(f'BROKEN CHECK {res["broken"]}')
    del c1b, c2b, sp_
    z1, z2, nbz = columns(np.zeros(D))
    res['edge_sigma_const'] = dict(finite_c1=bool(np.isfinite(z1).all()), finite_c2=bool(np.isfinite(z2).all()), n_nonfinite_c2=int((~np.isfinite(z2)).sum()), nbad=nbz,
                                   c1_range=[float(np.nanmin(z1)), float(np.nanmax(z1))], c2_range=[float(np.nanmin(z2)), float(np.nanmax(z2))]); dump(); log(f'EDGE sigma=0 {res["edge_sigma_const"]}')
dump(); log('VERDICT_SI_COLS DONE')
