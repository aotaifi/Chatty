#!/usr/bin/env python3
"""trunc_cols.py OUTDIR : STORAGE_PROBLEM.md 'TRUNCATED INNER SUMS FOR THE STEP COLUMNS, REGISTERED'.
Recomputes c1_0 and c2_0 of round 0 under S_R1 on chi_0 (x1fit t_R) with round_map.py's own machinery (head exec'd under S_R1, as
copyloss_c2_grades.py / ref2hop/NNw/cols.py; moments, lanc, fJ_and_VsK, round 0's alpha and E' from cycle6_store/map0/round_map.json).
ONE change: the E_L that enters lG at the NEIGHBOURS y of x (the inner sum inside c2 = 1.307 f_J) is formed from a subset of y's
off-diagonal terms, rescaled by z_y/m_y; the diagonal D0 stays full. lG at x itself (c1_0 = lG - lA0, and the denominator lG(x) of f_J)
keeps the full sum. E subtracted in d = E_L - E is the full-sum E of moments() for every rule.
Off-diagonal terms of row y (rep basis, as bond_split.build / fJ_and_VsK): bond column k in 0..143 (0..71 J1, 72..143 J2), valid if table >= 0,
term_k = (+1 if s_y s_w > 0 [violating, Vm] else -1 [kept, K]) * HW_k * exp(la_w - la_y); E_L(y) = D0(y) + sum_k term_k  (== Hmag(a)/a).
z_y = number of valid terms of row y; m_y = number selected.
Rules: all (m=z, known case), j1 (J1 columns, scale z_y/m_y with counts), q4 (hashed, m=max(1,rint(z/4))), q8 (hashed, m=max(1,rint(z/8))).
Hash: splitmix64(global rep row index * 144 + bond column) -> the m_y valid bonds with the smallest hash. Depends only on (rep index, bond index):
a property of the table row, so identical at fit and grade.
Known case: rule all must reproduce c2_0.npy (md5 ae43125f) and cycle6_store/map0/l_part.npy (md5 ce35da48) to 1e-9, else STOP (exit 2)."""
import os, sys, json, time, hashlib
sys.dont_write_bytecode = True
import numpy as np
OUT = sys.argv[1]; OUTD = OUT; os.makedirs(OUT, exist_ok=True)   # round_map's head rebinds OUT, so outputs use OUTD
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'; sys.path.insert(0, WT)
import bond_split as BS
RMAP = f'{WT}/round_map.py'; RMAP_SHA = '30edb2fcc1c1b29b3133ab0244cb48798e2dc52f99ca1639bca493ae8d649ef1'
SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
SR1 = f'{SC}/cycle5_r1/S_R1.npy'; CHI0 = f'{SC}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'
KC2 = (f'{SC}/c6_c2/c2_0.npy', 'ae43125f4577f989af4e9374618fe00f'); KL = (f'{SC}/cycle6_store/map0/l_part.npy', 'ce35da4855b1604b70f8e3f3af382aea')
RJM = json.load(open(f'{SC}/cycle6_store/map0/round_map.json'))
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)
def md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
assert hashlib.sha256(open(RMAP, 'rb').read()).hexdigest() == RMAP_SHA, 'round_map changed'
assert md5(SR1) == 'ecb4b8b5c2f6f08a56ac0c602685387a' and md5(CHI0) == '4db4075d9b02720ca464b4fc3628c15e'
BS.S2 = SR1
sys.argv = [RMAP, CHI0, f'{OUT}/_rm']; __file__ = RMAP
src = open(RMAP).read(); head = src.split("ak, d, cache = search(lA0, 'start')")[0]; assert head != src
exec(compile(head, RMAP, 'exec'), globals())          # defines K, Vm, D0, moments, lanc, fJ_and_VsK, t1, t2, HW, JW, RS, s, n, lA0, CJ
assert np.array_equal(s, np.load(SR1).astype(np.float64))
E, d = moments(lA0); al = round(float(RJM['alpha_start']), 6); Ep = RJM['Eprime_used']
log(f'E {E!r} json {RJM["start"]["E_abs_moments"]!r} diff {E - RJM["start"]["E_abs_moments"]:.3e} alpha {al} Eprime {Ep!r}')
assert abs(E - RJM['start']['E_abs_moments']) < 1e-10
lG = lanc(lA0, d, al); c1 = lG - lA0
M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
def splitmix(x):
    x = x + np.uint64(0x9E3779B97F4A7C15); x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); return x ^ (x >> np.uint64(31))
RULES = ['all', 'j1', 'q4', 'q8']; FR = {'q4': 0.25, 'q8': 0.125}
def masks(i0, va):
    """selection masks per rule for rows i0.. (va = valid terms), and z, m per rule"""
    z = va.sum(1); out = {'all': va}
    j1 = va.copy(); j1[:, 72:] = False; out['j1'] = j1
    key = (np.arange(i0, i0 + len(va), dtype=np.uint64)[:, None] * np.uint64(144) + np.arange(144, dtype=np.uint64)[None, :])
    h = splitmix(key); h[~va] = M64; rk = np.argsort(np.argsort(h, 1), 1)
    for r, f in FR.items():
        m = np.where(z > 0, np.maximum(1, np.rint(z * f).astype(np.int64)), 0); out[r] = va & (rk < m[:, None])
    return z, out
def inner_sums():
    """d_N[rule] = (D0 + z/m * sum_sel terms) - E, then lG_N[rule] = lanc(lA0, d_N, al); also per-rule m/z statistics"""
    EL = {r: np.empty(D) for r in RULES}; mz = {r: np.empty(D) for r in RULES}
    for i0 in range(0, D, RS):
        i1 = min(D, i0 + RS); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
        ss = s[i0:i1, None] * s[tt]; sg = np.where(ss > 0, 1.0, -1.0)
        ratio = np.exp(np.clip(lA0[tt] - lA0[i0:i1, None], -700, 700)); term = np.where(va, sg * HW[None, :] * ratio, 0.0)
        Dg = 27.0 - 0.5 * (va * JW[None, :]).sum(1); z, mk = masks(i0, va)
        for r in RULES:
            m = mk[r].sum(1); sc = np.where(m > 0, z / np.maximum(m, 1), 1.0); EL[r][i0:i1] = Dg + sc * (np.where(mk[r], term, 0.0)).sum(1)
            mz[r][i0:i1] = np.where(z > 0, m / np.maximum(z, 1), 1.0)
        if (i0 // RS) % 100 == 0: log(f'inner sums {i1}/{D}')
    return EL, mz
def fJ_nb(lgN, lgF, Ep):
    """fJ_and_VsK with lG at the neighbours = lgN and at x itself = lgF (identical formula; lgN is lgF for rule all)"""
    fj = np.empty(D); nbad = 0
    for i0 in range(0, D, RS):
        i1 = min(D, i0 + RS); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
        ss = s[i0:i1, None] * s[tt]; blk = va & (ss > 0); kpt = va & (ss < 0); Hxx = 27.0 - 0.5 * (va * JW[None, :]).sum(1)
        ratio = np.exp(np.clip(lgN[tt] - lgF[i0:i1, None], -700, 700)); VA = (blk * HW * ratio).sum(1); SK = (kpt * HW * ratio).sum(1)
        den = Hxx + VA - Ep; nbad += int((den <= 0).sum() + (SK <= 0).sum())
        with np.errstate(divide='ignore', invalid='ignore'): fj[i0:i1] = np.log(SK) - np.log(den)
    return fj, nbad
EL, mz = inner_sums(); log('inner sums done')
# check the masked-all E_L against Hmag(a)/a
dall = EL['all'] - E; log(f'max|E_L(all, tables) - E_L(Hmag)| = {np.abs(dall - d).max():.3e}')
stats = {}; w = n * np.exp(2 * (lA0 - lA0.max())); w = w / w.sum()
for r in RULES:
    stats[r] = dict(mean_m_over_z=float(mz[r].mean()), nweighted_mean_m_over_z=float((n * mz[r]).sum() / n.sum()), psi2_weighted_mean_m_over_z=float((w * mz[r]).sum()))
    log(f'rule {r}: mean m/z {stats[r]["mean_m_over_z"]:.5f} (n-weighted {stats[r]["nweighted_mean_m_over_z"]:.5f}, |chi|^2 n-weighted {stats[r]["psi2_weighted_mean_m_over_z"]:.5f})')
fJ_ref, _vk, nb_ref = fJ_and_VsK(lG, Ep); c2_ref = CJ * fJ_ref
res = dict(alpha=al, Eprime=Ep, E=E, chi0=CHI0, S_R1=SR1, stats=stats, rmap_sha=RMAP_SHA, sec=None, nbad_ref=nb_ref)
for r in RULES:
    lgN = lanc(lA0, EL[r] - E, al); fj, nb = fJ_nb(lgN, lG, Ep); c2 = CJ * fj
    assert np.isfinite(c2).all(), f'nonfinite c2 {r}'
    os.makedirs(f'{OUTD}/{r}', exist_ok=True); np.save(f'{OUTD}/{r}/c1_0.npy', c1.astype(np.float64)); np.save(f'{OUTD}/{r}/c2_0.npy', c2.astype(np.float64))
    res[r] = dict(nbad=nb, c2_range=[float(c2.min()), float(c2.max())], c2_md5=md5(f'{OUTD}/{r}/c2_0.npy'), c1_md5=md5(f'{OUTD}/{r}/c1_0.npy'),
                  max_abs_diff_c2_vs_full=float(np.abs(c2 - c2_ref).max()), rms_diff_c2_vs_full=float(np.sqrt(np.mean((c2 - c2_ref) ** 2))), corr_c2_vs_full=float(np.corrcoef(c2, c2_ref)[0, 1]))
    log(f'rule {r}: {res[r]}')
    if r == 'all':
        kc2 = np.load(KC2[0]); kl = np.load(KL[0]); res['known'] = dict(c2_vs_c2_0=float(np.abs(c2 - kc2).max()), c1_vs_l_part=float(np.abs(c1 - kl).max()), c2_ref_vs_c2_0=float(np.abs(c2_ref - kc2).max()),
            c2_all_vs_original_fJ=float(np.abs(c2 - c2_ref).max()), md5_c2_0=md5(KC2[0]), md5_l_part=md5(KL[0]))
        log(f'KNOWN CASE {res["known"]}'); json.dump(res, open(f'{OUTD}/cols.json', 'w'), indent=1)
        if not (res['known']['c2_vs_c2_0'] < 1e-9 and res['known']['c1_vs_l_part'] < 1e-9): log('KNOWN CASE FAILED: STOP'); sys.exit(2)
        assert md5(KC2[0]) == KC2[1] and md5(KL[0]) == KL[1]
res['sec'] = time.time() - T0; json.dump(res, open(f'{OUTD}/cols.json', 'w'), indent=1); log('VERDICT_C6T_COLS DONE')
