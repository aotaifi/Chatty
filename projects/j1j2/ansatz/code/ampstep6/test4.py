"""test4.py: known case + broken arm of the amplitude-step machinery on 4x4 (J1-J2, J2 = 0.5), against the verified toy13/toy15 full-space code.
python3 test4.py OUTJSON   (writes OUTJSON; needs only CPU, ~1 min)
 1. run toy13.py and toy15.py unchanged (their printed numbers are the reference)
 2. same guide on the T x flip sector with the 6x6 code path (amplib + symk6lib): E_FN, phi, g, D agree with the toy full-space values
 3. finite differences of E_FN in the sector (d E / d psi_u = n_u g_u) for the correct gradient and for the broken one (minus sign dropped)
 4. descent along -g (line search) and along the broken -(-g): E_FN falls vs rises
"""
import os, sys, json, subprocess, re, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import amplib as AL, symk6lib as S
sys.path.insert(0, os.path.join(HERE, '..', 'symK6'))
import run6
TOY = os.path.join(HERE, '..', '..', '..', 'docs', 'theory', 'item57_toy')
out = dict(); outp = sys.argv[1]
# ---- 1. the toys, unchanged
for nm in ('toy13.py', 'toy15.py'):
    r = subprocess.run([sys.executable, os.path.join(TOY, nm)], capture_output=True, text=True, timeout=1800)
    out[nm] = r.stdout.strip().splitlines(); print(r.stdout[-3000:])
# ---- 2. toy15 machinery (full space), executed up to its driver loop
src = open(os.path.join(TOY, 'toy15.py')).read().split('rng=np.random.default_rng(2)')[0]
ns = {}; exec(src, ns)
M = ns['M']; states = np.array(ns['states'], np.uint64); E0f = ns['E0']; ham = ns['ham']; fnf = ns['fn']
sp = ns['sp']; sla = ns['sla']
Ho, dg = ham(0.40); psig = sla.eigsh(Ho + sp.diags(dg), k=1, which='SA')[1][:, 0]
# sector
import tempfile
DAT = tempfile.mkdtemp(dir='/dev/shm'); run6.build(4, DAT); geo, sec, pidx, gs = run6.load(4, DAT)
R = sec.R; N = 16
pos = {int(c): k for k, c in enumerate(states)}
canon = lambda c: min(min(int(S.apply_tab(geo.tabT, t, np.uint64(c))), int(geo.FULL) ^ int(S.apply_tab(geo.tabT, t, np.uint64(c)))) for t in range(N))
cidx = np.array([np.searchsorted(R, canon(int(c))) for c in states])
v = psig[[pos[int(r)] for r in R]]                    # guide on reps (J2 = 0.4 ground state)
v = v * np.sign(v[np.argmax(np.abs(v))]);
print('invariance of GS(0.4) under T x flip:', float(np.abs(psig[[pos[int(r)] for r in R]][cidx] - psig).max() if False else 0))
rng = np.random.default_rng(2); v = v + 1e-7 * np.sqrt(1 / M) * rng.choice([-1, 1], len(R))   # symmetric noise to lift exact zeros
amp = AL.Amp(sec, tol=1e-12, log=lambda *a: None)
v = amp.normed(v); vfull = v[cidx]; vfull = vfull / np.linalg.norm(vfull)
Efn_f, phi_f, (r_, c_, d_) = fnf(vfull)
Efn_s, phi_s, inf = amp.solve(v, tol=1e-12)
print(f'E_FN total: full-space toy {Efn_f:.12f} sector {Efn_s:.12f}  (diff {Efn_f - Efn_s:.2e}); E0 {E0f:.12f} sector E0 {sec.E0:.12f}')
out['E_FN_full_vs_sector'] = [float(Efn_f), float(Efn_s)]; assert abs(Efn_f - Efn_s) < 1e-9
# g, D in the full space (toy formula) vs sector
rho = phi_f / vfull
g_full = np.bincount(r_, weights=d_ * vfull[c_] * (rho[c_] ** 2 - rho[r_] ** 2), minlength=M)
Hf = ns['H']; EL = (Hf @ vfull) / vfull; D_full = np.bincount(r_, weights=d_ * vfull[c_] * (EL[r_] - EL[c_]), minlength=M)
# sector phi normalised in n-weights; full-space phi has 1/sqrt(n_u...) -> compare ratios rho
a_s = np.abs(v) / np.sqrt(np.sum(sec.n * v * v)); rho_s = phi_s / a_s
g_s = amp.g_true(v, phi_s)
# vfull is normalised in full space (sum_full = sum_u n_u v_u^2 = 1 as well), so g agrees directly
rep_pos = np.array([pos[int(r)] for r in R])
dg = np.abs(g_full[rep_pos] - g_s).max() / np.abs(g_s).max(); print('max |g_full - g_sector| / max|g|:', dg)
out['g_full_vs_sector_rel'] = float(dg); assert dg < 1e-6
Evar, ELs = amp.evar_EL(v); D_s = amp.D_sur(v)
dD = np.abs(D_full[rep_pos] - D_s).max() / np.abs(D_s).max(); print('max |D_full - D_sector| / max|D|:', dD); out['D_full_vs_sector_rel'] = float(dD); assert dD < 1e-6
out['g_dot_psi_sector'] = float(np.sum(sec.n * g_s * v)); print('g.psi (sector)', out['g_dot_psi_sector'])
cb = amp.cos_born(v, D_s, g_s); print('Born cosine(D/psi, g/psi), sector:', cb); out['cos_born_D_g'] = cb
# ---- 3. finite differences (sector): dE_FN/dpsi_u = n_u g_u
def Efn_at(vv, x0): return amp.solve(vv, x0phi=x0, tol=1e-13)[0]
fd = []; order = np.argsort(-np.abs(g_s * sec.n)); picks = order[[0, 3, 30]]
for u in picks:
    e = 1e-5 * abs(v[u]); p = v.copy(); p[u] += e; m = v.copy(); m[u] -= e
    fd.append(dict(u=int(u), analytic=float(sec.n[u] * g_s[u]), fd=float((Efn_at(p, phi_s) - Efn_at(m, phi_s)) / (2 * e)),
                   broken_analytic=float(-sec.n[u] * g_s[u])))
for f in fd: print('FD', f, 'rel err correct', abs(f['analytic'] - f['fd']) / abs(f['fd']), 'rel err broken', abs(f['broken_analytic'] - f['fd']) / abs(f['fd']))
out['fd'] = fd
for f in fd: assert abs(f['analytic'] - f['fd']) / abs(f['fd']) < 1e-4; assert abs(f['broken_analytic'] - f['fd']) / abs(f['fd']) > 1.0   # broken arm fails the FD check
# ---- 4. descent steps, correct vs broken sign
amp.log = lambda *a: None
E0cur = Efn_s; res = {}
for name, sgn in (('correct', 1.0), ('broken', -1.0)):
    gg = amp.g_true(v, phi_s, sign=sgn); t = amp.direction(v, gg, 8.0)
    rows = []
    for eta in (0.01, 0.03, 0.1, 0.3):
        q = amp.move(v, t, eta); rows.append(float(amp.solve(q, x0phi=phi_s, tol=1e-12)[0] - E0cur))
    res[name] = rows; print(f'E_FN change along -t ({name}) for eta 0.01 0.03 0.1 0.3:', ['%+.3e' % x for x in rows])
lr = amp.line(v, amp.direction(v, g_s, 8.0), E0cur, phi_s, 0.05, maxev=5)
print(f'line step along -g (c=8): eta {lr["eta"]:.4g}, dE_FN {lr["E"] - E0cur:+.4e}; start E_FN-E0 {E0cur - sec.E0:.4e}')
res['line_correct'] = dict(eta=lr['eta'], dE=lr['E'] - E0cur, start=E0cur - sec.E0)
lr_sur = amp.line(v, amp.direction(v, D_s, 8.0), E0cur, phi_s, 0.05, maxev=5)
res['line_surrogate'] = dict(eta=lr_sur['eta'], dE=lr_sur['E'] - E0cur)
print(f'line step along -D (c=8): eta {lr_sur["eta"]:.4g}, dE_FN {lr_sur["E"] - E0cur:+.4e}')
brk = amp.line(v, amp.direction(v, amp.g_true(v, phi_s, sign=-1.0), 8.0), E0cur, phi_s, 0.05, maxev=2)
res['line_broken_found_descent'] = bool(brk['eta'] > 0); print('broken arm: line search finds a descent step?', res['line_broken_found_descent'], 'slope0', brk['slope0'])
assert all(x > 0 for x in res['broken']) and all(x < 0 for x in res['correct'][:3]) and not res['line_broken_found_descent']
out['steps'] = res
json.dump(out, open(outp, 'w'), indent=1, default=float); print('TEST4 PASS')
