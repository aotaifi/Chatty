#!/usr/bin/env python3
"""marshall_loop6.py: exact 6x6 stored-sign loop from a bad start (Marshall); amplitude A fixed, sign updated each round by the Lanczos sign rule.
 psi_k = s_k A.  Round k: E_L, E under psi_k (grade_gpu.Grader.moments under sign s_k);  alpha_k = exact 2x2 variational step of psi_k in span{psi_k, (H-E)psi_k}:
   h = (H-E)psi, sig2 = <h|h>, mu3 = <h|(H-E)|h> (psi normalised, <psi|h> = 0);  dE(alpha) = (2 alpha sig2 + alpha^2 mu3)/(1 + alpha^2 sig2);  alpha_k = (mu3 - sqrt(mu3^2 + 4 sig2^3))/(2 sig2^2) < 0.
   u = 1 + alpha_k (E_L - E);  s_{k+1} = s_k sgn(u) (sgn 0 = +1).   Broken map: sgn(u) := +1 (sign never changes).
 Per round: E_FN[s_k A] (bare, grader convention: Grader.efn_vec cold start tol 1e-6 = N_alpha0 of grade_gpu faithful mode), E_var, flips (rows, Born weight n A^2), A^2-weighted agreement with sgn(psi0), S_R1, s_{k-1}.
 Arms: A1 A = |chi| (eb_tables.CHI0 is ln chi_0), A2 A = |psi0| (psi0_6x6_table.npz 'amp'); start Marshall (-1)^{n_up on x+y even}; control: A1 from S_R1 (known values of c6_kinkflip, 1e-9).
usage: marshall_loop6.py OUTDIR [--anchor=E,EA]   (anchored thresholds, STORAGE_PROBLEM.md 'ANCHORED THRESHOLD, EXACT 6x6': E = E anchored at E*=E_var[S_R1|chi|], alpha_k exact; EA = E and alpha anchored at S_R1|chi|; A1 only, broken control)
      (GPU, 160 GB host; cache of c6_kinkflip read-only, never written)"""
import os, sys, json, time, hashlib, tempfile
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eb_tables as EB, bond_split as BS
import grade_gpu as GG
import jax, jax.numpy as jnp
ARGV = [a for a in sys.argv[1:] if not a.startswith('--anchor')]; ANCHOR = next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--anchor=')), 'none')   # --anchor=none|E|EA|E,EA
assert all(x in ('none', 'E', 'EA') for x in ANCHOR.split(','))
OUT = ARGV[0] if ARGV else '/scratch/a/A.Otaifi/j1j2_runs/consol_6x6/marshall_loop'
REPS = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz'
KF = '/scratch/a/A.Otaifi/j1j2_runs/consol_6x6/c6_kinkflip'; CACHE = f'{KF}/cache'
NROUND = 6; NS = BS.NS; E0 = BS.E0; E0S = E0 / NS
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
SHM = tempfile.TemporaryDirectory(dir='/dev/shm')

# ------------------------------------------------------------------ data
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); D = len(n)
z = np.load(REPS); reps = z['reps']; amp = z['amp'].astype(np.float64); assert D == len(reps) == 15804956 and (z['orbit'] == n).all() and (amp != 0).all()
chi = np.load(EB.CHI0).astype(np.float64)
SR1 = np.load(EB.SR1); SR1dt = SR1.dtype
MA = np.uint64(sum(1 << (x_ + 6 * y_) for y_ in range(6) for x_ in range(6) if (x_ + y_) % 2 == 0))
def popcount(a):
    a = a - ((a >> np.uint64(1)) & np.uint64(0x5555555555555555)); a = (a & np.uint64(0x3333333333333333)) + ((a >> np.uint64(2)) & np.uint64(0x3333333333333333))
    a = (a + (a >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F); return ((a * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)
assert (popcount(reps) == 18).all()
MARSH = (1 - 2 * (popcount(reps & MA) & 1)).astype(SR1dt)              # Marshall sign on the orbit representative (invariant under the global flip since |A| = 18)
mf = np.load('/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/signdepth/marshall.npy'); assert np.array_equal(mf, MARSH) or np.array_equal(mf, -MARSH)
SPSI = np.where(amp > 0, 1, -1).astype(SR1dt)
w_psi = n * amp ** 2; w_psi /= w_psi.sum()
if (w_psi * SPSI * MARSH).sum() < 0: SPSI = -SPSI                       # c1_t0 convention: global sign of psi0 by Marshall majority
def orient(s): return s if (w_psi * (s == SPSI)).sum() >= 0.5 else (-s).astype(s.dtype)
SR1o = orient(SR1)
LN = {'A1': chi, 'A2': np.log(np.abs(amp))}
def born(la): a = np.exp(la - la.max()); w = n * a * a; return w / w.sum()
W = {k: born(v) for k, v in LN.items()}
def agree(s, ref, w): return float((w * (s == ref)).sum())

# ------------------------------------------------------------------ grader handling (one K on the device at a time, never written to disk)
_cur = [None, None]
def sign_path(s):
    h = hashlib.md5(np.ascontiguousarray(s).tobytes()).hexdigest(); p = f'{SHM.name}/s_{h}.npy'
    if not os.path.exists(p): np.save(p, s)
    return h, p
def get_G(s):
    h, p = sign_path(s)
    if _cur[0] == h: return _cur[1]
    _cur[0] = None; _cur[1] = None
    import gc; gc.collect()
    G = GG.Grader(p, CACHE, 16, False); _cur[0] = h; _cur[1] = G; return G
T1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); T2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); JW = BS.JW; HW = BS.HW
RNG = np.random.default_rng(20261202); CHK = np.sort(RNG.choice(D, 200000, replace=False))
def EL_direct(la, s, ii):
    """independent local energy on rows ii from the neighbour tables (exact_loc6.EL_direct arithmetic)."""
    t = np.concatenate([T1[ii], T2[ii]], 1); va = t >= 0; tt = np.where(va, t, 0)
    d0 = 27.0 - 0.5 * (va * JW[None, :]).sum(1); r = np.exp(la[tt] - la[ii][:, None]); sg = s[ii][:, None].astype(np.float64) * s[tt]
    return d0 + np.where(va, HW[None, :] * sg * r, 0.0).sum(1)

def step(G, la, s, check=False):
    """moments, exact 2x2 alpha, u, E_FN for guide s*exp(la) under grader G (sign s)."""
    lj = jnp.asarray(la); E, d = G.moments(lj); a = jnp.exp(lj - lj.max()); nj = G.n; Z = float((nj * a * a).sum()); b = a * d
    sig2 = float((nj * b * b).sum()) / Z; Hb = G.Hmag(b); mu3 = float((nj * b * (Hb - E * b)).sum()) / Z
    alpha = (mu3 - np.sqrt(mu3 ** 2 + 4 * sig2 ** 3)) / (2 * sig2 ** 2); dE_pred = (2 * alpha * sig2 + alpha ** 2 * mu3) / (1 + alpha ** 2 * sig2)
    bp = a + alpha * b; Ep = float((nj * bp * G.Hmag(bp)).sum() / (nj * bp * bp).sum())          # direct E of psi + alpha h (same sign gauge), tests sig2/mu3
    rec = dict(E_var=E, E_var_site=E / NS, alpha=alpha, sig2=sig2, mu3=mu3, dE_2x2_pred=dE_pred, dE_2x2_direct=Ep - E, sum_w_d=float((nj * a * a * d).sum()) / Z, E_var_after_step=Ep)
    assert abs(rec['dE_2x2_direct'] - dE_pred) < 1e-9 * max(1.0, abs(dE_pred)) + 1e-10, ('2x2 formula', dE_pred, rec['dE_2x2_direct'])
    if check:
        dn = np.asarray(d); EL = dn[CHK] + E; ref = EL_direct(la, s, CHK); rec['EL_vs_tables_maxabs'] = float(np.abs(EL - ref).max()); assert rec['EL_vs_tables_maxabs'] < 1e-8, rec['EL_vs_tables_maxabs']
    t = time.time(); r, _ = G.efn_vec(lj, None, 1e-6, 60); rec['E_FN'] = r['E']; rec['N'] = r['dE_site']; rec['E_FN_site'] = r['E'] / NS; rec['fn_iters'] = r['iters']; rec['fn_res'] = r['res']; rec['sec_fn'] = time.time() - t
    return rec, np.asarray(d)

def run_arm(name, key, s0, nround, flip=True, check_first=False, fixed_alpha=None, orient_agree=False, Eanc=None):
    la = LN[key]; w = W[key]; s = s0.copy(); rows = []; sprev = None
    for k in range(nround + 1):
        G = None; G = get_G(s); rec, d = step(G, la, s, check=(check_first and k == 0)); G = None
        al = rec['alpha'] if fixed_alpha is None else fixed_alpha; rec['alpha_used'] = al; Eu = rec['E_var'] if Eanc is None else Eanc; rec['E_used'] = Eu; rec['Lambda'] = Eu + 1 / abs(al); rec['Lambda_moving'] = rec['E_var'] + 1 / abs(rec['alpha']); u = 1 + al * (d + (rec['E_var'] - Eu)); neg = (u < 0) if flip else np.zeros(D, bool)
        so_ = orient(s) if orient_agree else s
        rec.update(arm=name, amp=key, k=k, flips_rows=int(neg.sum()), flips_row_share=float(neg.mean()), flips_born=float(w[neg].sum()), flips_if_applied_rows=int((u < 0).sum()), flips_if_applied_born=float(w[u < 0].sum()),
                   agree_psi0=agree(so_, SPSI, w), agree_SR1=agree(so_, SR1o, w), agree_prev=None if sprev is None else agree(s, sprev, w), agree_psi0_Bornpsi0=agree(so_, SPSI, w_psi),
                   u_min=float(u.min()), u_max=float(u.max()))
        rows.append(rec); log(f'{name} k={k}: N {rec["N"] * 1e6:.5f}e-6 E_var-E0 {(rec["E_var"] - E0) / NS * 1e6:.3f}e-6 alpha {rec["alpha"]:.6f} flips {rec["flips_rows"]} born {rec["flips_born"]:.3e} agree_psi0 {rec["agree_psi0"]:.6f}')
        sprev = s; s = (s * np.where(neg, -1, 1)).astype(s.dtype)
    return rows

# ------------------------------------------------------------------ anchored arms
def anchored_main():
    os.makedirs(OUT, exist_ok=True); r0, _ = step(get_G(SR1), chi, SR1); Es, als, Nref = r0['E_var'], r0['alpha'], r0['N']; Lstar = Es + 1 / abs(als)
    M = json.load(open('/scratch/a/A.Otaifi/j1j2_runs/consol_6x6/marshall_loop/table.json'))['arms']['A1']; N0 = M[0]['N']
    res = dict(E_star=Es, alpha_star=als, Lambda_star=Lstar, N_ref=Nref, N_round0_stored=N0, arms={}, M_stored=M)
    names = {'E': 'AE', 'EA': 'AA'}; kw = {'E': dict(Eanc=Es), 'EA': dict(Eanc=Es, fixed_alpha=als)}
    res['arms']['broken'] = run_arm('broken', 'A1', MARSH, NROUND, flip=False)
    for a in ANCHOR.split(','): res['arms'][names[a]] = run_arm(names[a], 'A1', MARSH, NROUND, flip=True, **kw[a])
    bad = []; Nb = [q['N'] for q in res['arms']['broken']]
    if (max(Nb) - min(Nb)) / Nb[0] > 1e-9: bad.append('broken map not flat')
    for k_, v in res['arms'].items():
        if k_ != 'broken' and abs(v[0]['N'] / N0 - 1) > 1e-8: bad.append(k_ + ' round 0 differs from the Marshall N')
        if len(v) != NROUND + 1: bad.append(k_ + ' rounds missing')
    L = ['# Anchored threshold, exact 6x6, A1 = |chi| from Marshall (marshall_loop6.py --anchor)', '',
         f'E* = E_var[S_R1|chi|] = {Es:.9f} (total), alpha* = {als:.6f}, Lambda* = E* + 1/|alpha*| = {Lstar:.6f}; N_ref = E_FN[S_R1|chi|] = {Nref * 1e6:.5f}e-6. N in 1e-6/site above E0; w = 1 - agree(sgn psi0) (A^2-weighted); shrink = (N_(k-1)-N_ref)/(N_k-N_ref).', '']
    rows_ = dict(M=M, **{k_: v for k_, v in res['arms'].items() if k_ != 'broken'})
    for k_, v in rows_.items():
        L += [f'## arm {k_}' + (' (stored, not rerun)' if k_ == 'M' else ''), '', '| k | N (1e-6) | w | flipped rows | flipped Born | Lambda_k | Lambda_k - Lambda* | N-N_ref (1e-6) | shrink |', '|---|---|---|---|---|---|---|---|---|']
        for i, q in enumerate(v):
            lam = q.get('Lambda', q['E_var'] + 1 / abs(q['alpha'])); gp = (v[i - 1]['N'] - Nref) / (q['N'] - Nref) if i else None
            q['w_wrong'] = 1 - q['agree_psi0']; q['Lambda_k'] = lam; q['Lambda_minus_star'] = lam - Lstar; q['shrink'] = gp
            L.append(f'| {i} | {q["N"] * 1e6:.5f} | {q["w_wrong"]:.6f} | {q["flips_rows"]} | {q["flips_born"]:.3e} | {lam:.5f} | {lam - Lstar:+.5f} | {(q["N"] - Nref) * 1e6:.5f} | ' + ('-' if gp is None else f'{gp:.3f}') + ' |')
        L.append('')
    L += ['broken (no flip) N (1e-6): ' + ', '.join(f'{x * 1e6:.5f}' for x in Nb), '']
    res['gate'] = dict(problems=bad, passed=not bad); json.dump(res, open(f'{OUT}/table.json', 'w'), indent=1, default=float); open(f'{OUT}/table.md', 'w').write('\n'.join(L) + '\n')
    print(('VERDICT_MLOOP GATE FAIL ' + '; '.join(bad)) if bad else 'VERDICT_MLOOP GATE PASS: anchored arms, broken flat, round 0 = Marshall N')
    SHM.cleanup(); sys.stdout.flush(); os._exit(1 if bad else 0)
if ANCHOR != 'none': anchored_main()
# ------------------------------------------------------------------ main
os.makedirs(OUT, exist_ok=True); res = dict(units='N = (E - E0)/36 per site above E0 (E0/36 = %.12f); E_var likewise; the md table prints 1e-6' % E0S, E0=E0, E0_site=E0S, alphas_note='alpha_k = exact 2x2 minimiser of psi_k', arms={}, refs={}, control={})
kn = json.load(open(f'{KF}/grades/ctrl_P0.json')); kn_a = json.load(open(f'{KF}/alpha/grades/ctrl_a.json')); kn_b = json.load(open(f'{KF}/alpha/grades/ctrl_b_m1.json'))
# 1. control: A1 from S_R1 (known values), rounds 0..2
ctrl = run_arm('ctrl_SR1_A1', 'A1', SR1, 2, check_first=True, orient_agree=True); res['control']['rows'] = ctrl
res['control']['round0_bare_N'] = ctrl[0]['N']; res['control']['known_bare_N'] = kn['N_alpha0']; res['control']['rel'] = abs(ctrl[0]['N'] / kn['N_alpha0'] - 1)
res['control']['alpha0'] = ctrl[0]['alpha']; res['control']['ASTAR'] = EB.ASTAR; res['control']['alpha0_minus_ASTAR'] = ctrl[0]['alpha'] - EB.ASTAR
dS = np.load('/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/c6_eb/d.npy'); _G = get_G(SR1); _, dm = _G.moments(jnp.asarray(chi)); _G = None; res['control']['d_vs_c6_eb_maxabs'] = float(np.abs(np.asarray(dm) - dS).max())
# stored 'a' (S_R1, chi + ln|u1|) and 'b' (S_R1 sgn(u1), chi + ln|u1|) bare values, u1 = 1 + ASTAR d
u1 = 1 + EB.ASTAR * np.asarray(dm); la_u = chi + np.log(np.maximum(np.abs(u1), np.exp(-60.0))); LN['A1u'] = la_u; W['A1u'] = born(la_u)
ra, _ = step(get_G(SR1), la_u, SR1); sb = (SR1 * np.where(u1 < 0, -1, 1)).astype(SR1dt); rb, _ = step(get_G(sb), la_u, sb)
res['control']['a_bare'] = ra['N']; res['control']['a_known'] = kn_a['N_alpha0']; res['control']['a_rel'] = abs(ra['N'] / kn_a['N_alpha0'] - 1)
res['control']['b_bare'] = rb['N']; res['control']['b_known'] = kn_b['N_alpha0']; res['control']['b_rel'] = abs(rb['N'] / kn_b['N_alpha0'] - 1); res['control']['b_flips_rows'] = int((u1 < 0).sum())
log(f'control: round0 bare {ctrl[0]["N"]:.12e} vs {kn["N_alpha0"]:.12e} rel {res["control"]["rel"]:.2e}; a {ra["N"]:.10e} rel {res["control"]["a_rel"]:.2e}; b {rb["N"]:.10e} rel {res["control"]["b_rel"]:.2e}; alpha0 {ctrl[0]["alpha"]:.6f} vs ASTAR {EB.ASTAR}')
# 2. reference levels: E_FN[sgn(psi0) A], E_FN[S_R1 A]
for key in ('A1', 'A2'):
    r1, _ = step(get_G(SR1), LN[key], SR1); r2, _ = step(get_G(SPSI), LN[key], SPSI, check=(key == 'A2'))
    res['refs'][key] = dict(E_FN_SR1=r1['N'], E_FN_sgnpsi0=r2['N'], E_var_SR1=r1['E_var'], E_var_sgnpsi0=r2['E_var'], alpha_SR1=r1['alpha'], alpha_sgnpsi0=r2['alpha'], agree_SR1_psi0_w=agree(SR1o, SPSI, W[key]), SR1_orientation_flipped=bool(not np.array_equal(SR1o, SR1)))
    log(f'refs {key}: E_FN[S_R1 A] {r1["N"] * 1e6:.5f}e-6, E_FN[sgn psi0 A] {r2["N"] * 1e6:.3e}e-6 (E_var-E0 {(r2["E_var"] - E0) / NS:.3e})')
# 3. arms from Marshall: broken first (G of Marshall stays loaded), then the real maps
for key in ('A1', 'A2'):
    res['arms'][key + '_broken'] = run_arm(key + '_broken', key, MARSH, NROUND, flip=False)
S_ALL = {}
for key in ('A1', 'A2'):
    rows = run_arm(key, key, MARSH, NROUND, flip=True); res['arms'][key] = rows
for key in ('A1', 'A2'):      # extra: same loop with alpha fixed at eb_tables.ASTAR (the grader's FN-optimal alpha of S_R1 chi) instead of the exact 2x2 alpha
    res['arms'][key + '_astar'] = run_arm(key + '_astar', key, MARSH, NROUND, flip=True, fixed_alpha=EB.ASTAR)
# 4. gate
bad = []; g = dict(control_round0_rel=res['control']['rel'], control_a_rel=res['control']['a_rel'], control_b_rel=res['control']['b_rel'], alpha0_minus_ASTAR=res['control']['alpha0_minus_ASTAR'])  # informational: ASTAR is the grader's FN-optimal alpha, not the 2x2 variational one
if g['control_round0_rel'] > 1e-9: bad.append('control round-0 bare differs from the stored value')
if g['control_a_rel'] > 1e-9 or g['control_b_rel'] > 1e-9: bad.append('control a/b differ from stored')
for key in ('A1', 'A2'):
    Nb = [r['N'] for r in res['arms'][key + '_broken']]; g[key + '_broken_flat_rel'] = (max(Nb) - min(Nb)) / Nb[0]
    if g[key + '_broken_flat_rel'] > 1e-9: bad.append(key + ' broken map not flat')
    if len(res['arms'][key]) != NROUND + 1 or len(res['arms'][key + '_broken']) != NROUND + 1: bad.append(key + ' rounds missing')
g['A2_sgnpsi0_N'] = res['refs']['A2']['E_FN_sgnpsi0']
if abs(g['A2_sgnpsi0_N']) > 1e-9: bad.append('E_FN[sgn(psi0)|psi0|] != E0')
res['gate'] = dict(g, problems=bad, passed=not bad)
# ---------------------------------------------------------------- tables
json.dump(res, open(f'{OUT}/table.json', 'w'), indent=1, default=float)
L = ['# Marshall loop, exact 6x6 (marshall_loop6.py)', '', f'E0/site = {E0S:.10f}; N = (E - E0)/36 in 1e-6 per site; rel = N/|E0/site|. psi_k = s_k A, A fixed, s_{{k+1}} = s_k sgn(u), u = 1 + alpha_k (E_L - E), alpha_k = exact 2x2 step of psi_k.', '']
for key in ('A1', 'A2'):
    r = res['refs'][key]; L += [f'## Arm {key}: A = |{"chi" if key == "A1" else "psi0"}|', '', f'reference levels (1e-6/site): E_FN[S_R1 A] = {r["E_FN_SR1"] * 1e6:.5f}, E_FN[sgn(psi0) A] = {r["E_FN_sgnpsi0"] * 1e6:.3e}', '',
                                '| k | E_FN N (1e-6) | E_FN/site | E_FN rel E0 (1e-6) | E_var-E0 (1e-6/site) | alpha_k | flipped rows | flipped Born (A^2) | agree sgn(psi0) | agree S_R1 | agree s_(k-1) |', '|' + '---|' * 11]
    for q in res['arms'][key]:
        L.append(f'| {q["k"]} | {q["N"] * 1e6:.5f} | {q["E_FN_site"]:.9f} | {q["N"] / abs(E0S) * 1e6:.5f} | {(q["E_var"] - E0) / NS * 1e6:.3f} | {q["alpha"]:.6f} | {q["flips_rows"]} | {q["flips_born"]:.3e} | {q["agree_psi0"]:.6f} | {q["agree_SR1"]:.6f} | ' + ('-' if q['agree_prev'] is None else f'{q["agree_prev"]:.6f}') + ' |')
    L += ['', f'alpha fixed at ASTAR (extra arm) E_FN N (1e-6): ' + ', '.join(f'{q["N"] * 1e6:.5f}' for q in res['arms'][key + '_astar']) + '; flips rows ' + ', '.join(str(q['flips_rows']) for q in res['arms'][key + '_astar']), '', f'broken map (sgn(u) := +1) E_FN N (1e-6): ' + ', '.join(f'{q["N"] * 1e6:.5f}' for q in res['arms'][key + '_broken']) + f'  (flat to {g[key + "_broken_flat_rel"]:.1e} rel)', '']
L += ['## Control (A1 from S_R1)', '', f'round-0 bare N = {res["control"]["round0_bare_N"]:.12e}, stored (c6_kinkflip ctrl_P0 N_alpha0) {res["control"]["known_bare_N"]:.12e}, rel {res["control"]["rel"]:.2e}',
      f'(a) S_R1 chi|u1| bare {res["control"]["a_bare"]:.10e} vs stored {res["control"]["a_known"]:.10e} rel {res["control"]["a_rel"]:.2e}; (b) S_R1 sgn(u1) chi|u1| bare {res["control"]["b_bare"]:.10e} vs stored {res["control"]["b_known"]:.10e} rel {res["control"]["b_rel"]:.2e}',
      f'alpha_0 (exact 2x2) = {res["control"]["alpha0"]:.6f}, eb_tables.ASTAR = {EB.ASTAR}', '', f'control rounds (N 1e-6): ' + ', '.join(f'{q["N"] * 1e6:.5f}' for q in ctrl)]
open(f'{OUT}/table.md', 'w').write('\n'.join(L) + '\n')
print(('VERDICT_MLOOP GATE FAIL ' + '; '.join(bad)) if bad else 'VERDICT_MLOOP GATE PASS: control round 0 and (a), (b) reproduce the stored 6x6 values to 1e-9, broken map flat, rounds 0-6 for both arms')
SHM.cleanup(); sys.stdout.flush(); os._exit(1 if bad else 0)
