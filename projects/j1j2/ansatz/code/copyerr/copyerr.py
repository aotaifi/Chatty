"""copyerr.py: energy content of the ERROR of stored copies on exact 6x6 vectors (FN-lead item 46h, 12-09).
usage: python3 copyerr.py OUT.json [name ...]   (no names = all)
State = sign * exp(la) per orbit representative (sector k=0 A1 flip-even), norm with orbit multiplicities nrb.
H = pp6lib.TableH (numba), same formula as arch_sym6/sym6lib.TableH.
delta = c - <psi*|c> psi*  (c = normalised copy, phase fixed so overlap > 0), eps = <delta|delta>,
m_k = <delta|(H-E)^k|delta>/eps, k=1..3, via w = (H-E) delta:  m1 = <d|w>, m2 = <w|w>, m3 = <w|(H-E)|w> (all /eps).
Round-state moments: mu2, mu3 of psi*; alpha = -(s-a)/mu2, a = mu3/(2 mu2), s = sqrt(a^2+mu2) (46e; = minimiser of E(psi+alpha(H-E)psi));
Delta* = 1/|alpha| + mu3/mu2.  Known cases first (i, ii, iii)."""
import os, sys, json, time
os.environ.setdefault('NUMBA_NUM_THREADS', '8')
import numpy as np
sys.path.insert(0, '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/pp6_exact')
import pp6lib as PL
T0 = time.time()
def log(m): print(f'[{time.time()-T0:7.0f}s] {m}', flush=True)
R = '/scratch/a/A.Otaifi/ansatz_runs'
S1 = f'{R}/pfaffian_z/s1.npy'; SG = f'{R}/pfaffian_lswo2/s_G.npy'
S2 = '/project/theorie/a/A.Otaifi/Chatty/runs/compress6/runs/refresh_17409419/s2.npy'
COPIES = {
 'R1b_PP_s1': dict(copy=f'{R}/pfaffian_r1/run_b/round_1/la_table.npy', target=f'{R}/pfaffian_r1/target_la_s1.npy', sign=S1, cls='complex PP, RBM inactive (P12 R1b, exact labels phi\'\')'),
 'LSWO_PP_s1': dict(copy=f'{R}/pfaffian_lswo/run/round_1/la_table.npy', target=f'{R}/pfaffian_lswo/target_la_T.npy', sign=S1, cls='complex PP, RBM inactive (P12 L-SWO, Jacobi target T)'),
 'twoPP_r5_s1': dict(copy=f'{R}/pfaffian_r5/pp2_s1/tab/tab_t5/round_1/la_table.npy', target=f'{R}/pfaffian_r5/target_T5_sG.npy', sign=SG, cls='two-PP |P1+lam P2|, round 5, r 0.493'),
 'ratnet_lin_s1': dict(copy=f'{R}/consol_6x6/ratnet/lin_s1/la_table.npy', target=f'{R}/rangelimit_6x6/rounds23/lA_1.npy', sign=S2, cls='exp(net) ratnet lse_lin, round 1 (S48)'),
 'ratnet_loop_r2_s1': dict(copy=f'{R}/consol_6x6/loop/r2_s1/la_table.npy', target=f'{R}/consol_6x6/round2/teacher/lA_next.npy', sign=S2, cls='exp(net) ratnet loop round 2 (S55)'),
}
reps, amp0, nrb = PL.load_sector(); D = len(nrb)
log(f'sector D={D}'); H = PL.TableH(log); t1, t2 = H.t1, H.t2
ip = lambda a, b: float(np.dot(nrb * a, b))
def load(la_path, sign_path):
    la = np.load(la_path).astype(np.float64); s = np.load(sign_path).astype(np.float64); assert la.shape == (D,) and s.shape == (D,) and np.isfinite(la).all()
    assert set(np.unique(s)) <= {-1.0, 1.0}
    u = s * np.exp(la - la.max()); return u / np.sqrt(ip(u, u))
def Hmu(u, E): return H.apply(u) - E * u
def state_moments(psi):
    Hp = H.apply(psi); E = ip(psi, Hp); w = Hp - E * psi; mu2 = ip(w, w); Hw = H.apply(w) - E * w; mu3 = ip(w, Hw)
    a = mu3 / (2 * mu2); s = np.sqrt(a * a + mu2); alpha = -(s - a) / mu2
    return dict(E=E, mu2=mu2, mu3=mu3, alpha=alpha, Delta_star=1 / abs(alpha) + mu3 / mu2, gain_one_step=(2*alpha*mu2+alpha**2*mu3)/(1+alpha**2*mu2)), w
def delta_moments(psi, E, wpsi, c, project=True):
    ov = ip(psi, c)
    if ov < 0: c = -c; ov = -ov
    d = c - ov * psi if project else c.copy()
    eps = ip(d, d); Hd = H.apply(d); w = Hd - E * d
    m1 = ip(d, w); m2 = ip(w, w); m3 = ip(w, H.apply(w) - E * w)
    return dict(overlap=ov, eps=eps, m1=m1 / eps, m2=m2 / eps, m3=m3 / eps, coherent_2ov_wpsi_d=2 * ov * ip(wpsi, d), cross_check_Ec_minus_E=(ip(c, H.apply(c)) - E) if True else None,
                pred_Ec_minus_E=m1 + 2 * ov * ip(wpsi, d) if project else None), d
out = {}; OUT = sys.argv[1]; names = sys.argv[2:]
def dump(): json.dump(out, open(OUT, 'w'), indent=1, default=float)
# ---------------- known cases on the exact ground state
psi0 = amp0 / np.sqrt(ip(amp0, amp0)); st0, w0 = state_moments(psi0); out['gs'] = st0; log(f'GS: E {st0["E"]:.9f} (ED -18.137147540) mu2 {st0["mu2"]:.2e}')
E0 = st0['E']; dg = ip(psi0, H.D0 * psi0); out['gs_diag_over_E'] = dg / E0; log(f'<H_diag>/E = {dg/E0:.6f} (1/3 for a singlet)')
def known_i(psi, E, wpsi, tag, ns=12, mean=0.0):
    ms = []
    for sd in range(ns):
        rng = np.random.default_rng(1000 + sd); xi = mean + rng.standard_normal(D); c = xi * psi
        r, _ = delta_moments(psi, E, wpsi, c / np.sqrt(ip(c, c)), project=(mean == 0.0)); ms.append(r['m1'] if mean == 0 else (ip(c/np.sqrt(ip(c,c)), Hmu(c/np.sqrt(ip(c,c)), E))))
    ms = np.array(ms); res = dict(m1_mean=ms.mean(), m1_sem=ms.std(ddof=1) / np.sqrt(ns), pred=2 / 3 * abs(E), ns=ns, mean_xi=mean); out[tag] = res
    log(f'{tag}: {res}'); dump()
known_i(psi0, E0, w0, 'known_i_GS')
known_i(psi0, E0, w0, 'known_iii_broken_xi_mean1_noproject', mean=1.0)     # includes the psi component: must NOT give 2/3|E|
# (ii) class-averaged single-bond exchange of the GS (J1 and J2 bond classes, symmetrised so it stays in the sector)
def exch(psi, t):
    out_ = np.empty(D)
    for i0 in range(0, D, 1 << 20):
        i1 = min(D, i0 + (1 << 20)); tt = np.asarray(t[i0:i1]); v = tt >= 0
        out_[i0:i1] = np.where(v, psi[np.where(v, tt, 0)], psi[i0:i1, None]).mean(1)
    return out_
for nm, t in (('J1', t1), ('J2', t2)):
    pb = exch(psi0, t); pb /= np.sqrt(ip(pb, pb)); r, _ = delta_moments(psi0, E0, w0, pb); out[f'known_ii_{nm}'] = r; log(f'known_ii_{nm}: eps {r["eps"]:.4f} m1 {r["m1"]:.4f} m2 {r["m2"]:.3f} m3 {r["m3"]:.3f}'); dump()
# ---------------- the copies
for name, c in COPIES.items():
    if names and name not in names: continue
    try:
        psi = load(c['target'], c['sign']); cp = load(c['copy'], c['sign'])
    except Exception as e:
        out[name] = dict(unavailable=repr(e)); log(f'{name}: UNAVAILABLE {e!r}'); dump(); continue
    st, wpsi = state_moments(psi); r, d = delta_moments(psi, st['E'], wpsi, cp)
    rb, _ = delta_moments(psi, st['E'], wpsi, cp, project=False)     # (iii) broken: copy itself, psi component NOT removed
    ratio = r['m1'] / st['Delta_star']
    out[name] = dict(cls=c['cls'], files=c, state=st, copy=r, broken_noproject=dict(eps=rb['eps'], m1=rb['m1'], m2=rb['m2'], m3=rb['m3']), m1_over_Delta_star=ratio,
                     E_site_over_E0_target=(st['E'] - E0) / 36, E_site_over_E0_copy=(st['E'] + r['cross_check_Ec_minus_E'] - E0) / 36)
    log(f'{name}: eps {r["eps"]:.4e} m1 {r["m1"]:.3f} m2 {r["m2"]:.3f} m3 {r["m3"]:.3f} | Delta* {st["Delta_star"]:.3f} alpha {st["alpha"]:.4f} mu2 {st["mu2"]:.4f} mu3 {st["mu3"]:.4f} | check dE {r["cross_check_Ec_minus_E"]:.4e} vs {r["pred_Ec_minus_E"]:.4e}'); dump()
out['done'] = True; dump(); log('DONE')
