#!/usr/bin/env python3
"""kf_tables.py: STORAGE_PROBLEM.md 'KINK vs FLIP, REGISTERED'. 6x6 chi_0 (eb_tables.CHI0), u = 1 + alpha*(E_L - E) at alpha* = -0.121589 (d.npy of c6_eb, from eb_tables.prep).
 table ln g = ln|chi_0| + ln max(|u|, delta) (delta = e^-60 floor for 'a'/'b' as eb_tables.lanc_l); sign s_old = S_R1, s_new = s_old*sgn(u) (sgn(0) = +1).
usage: kf_tables.py quant SCR | make SCR RUN | --gate RUN"""
import os, sys, json
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eb_tables as EB, bond_split as BS
DELTAS = [0.05, 0.1, 0.2, 0.5]; N_B, N_P0 = EB.N_C1BASE, EB.N_K0; EB_D = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/c6_eb/d.npy'
S6 = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/'
CAND = {'S_R1': EB.SR1, 's2': '/project/theorie/a/A.Otaifi/Chatty/runs/compress6/runs/refresh_17409419/s2.npy', 'S_avg2': S6 + 'cycle2_ssign/S_avg2.npy'}
for k_ in ('psi0', 'A_0', 'A_2', 'A_6', 'chi_6', 'h1'): CAND['T_s2_' + k_] = S6 + f'signdepth/T_s2_{k_}.npy'
TARGET = 6.6e-5      # 8x8 flip-set pool weight under sgn(M1)
def specs(ch):
    """(tag, sign family, delta): chosen sign ch (all), control S_R1 (a, b, c/d at 0.1, P0)."""
    L = [('P0', 'old', None), ('F', 'new', None), ('a', 'old', 0), ('b', 'new', 0)]
    for dl in DELTAS: L += [(f'c_{dl:g}', 'old', dl), (f'd_{dl:g}', 'new', dl)]
    L += [('c_1e-12', 'old', 1e-12), ('d_1e-12', 'new', 1e-12), ('broken_d_0.1_sold', 'old', 0.1)]
    L = [(t, f, d, ch) for t, f, d in L]
    if ch != 'S_R1': L += [('ctrl_' + t, f, d, 'S_R1') for t, f, d in [('P0', 'old', None), ('a', 'old', 0), ('b', 'new', 0), ('c_0.1', 'old', 0.1), ('d_0.1', 'new', 0.1)]]
    return L
def lnu(a, dl):
    return np.log(np.maximum(a, np.exp(-60.0) if dl == 0 else dl))
def select(SCR):
    import kf_weights as KW
    chi = np.load(EB.CHI0).astype(np.float64); n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); W = {}; os.makedirs(f'{SCR}/d', exist_ok=True)
    for k, p in CAND.items():
        r = KW.weights(p, chi, n); np.save(f'{SCR}/d/{k}.npy', r.pop('E_L') - r['E']); aa = np.abs(r.pop('u')); o = np.argsort(aa); cw = np.cumsum((n * np.exp(2 * (chi - chi.max())))[o]); cw /= cw[-1]; r['absu_q_nchi2'] = [float(aa[o][np.searchsorted(cw, q)]) for q in (.01, .1, .25, .5, .75, .9, .99)]; r['tag'] = k; W[k] = r; print(json.dumps(r), flush=True)
    ch = min(W, key=lambda k: abs(np.log(W[k]['w_u'] / TARGET)) if W[k]['w_u'] > 0 else 1e9); json.dump(dict(target=TARGET, chosen=ch, weights=W), open(f'{SCR}/weights.json', 'w'), indent=1); print('CHOSEN', ch)
def make(SCR, RUN):
    W = json.load(open(f'{SCR}/weights.json')); ch = W['chosen']; chi = np.load(EB.CHI0).astype(np.float64); os.makedirs(f'{SCR}/tabs', exist_ok=True); os.makedirs(f'{RUN}/grades', exist_ok=True); man = []; cache = {}
    for tag, fam, dl, sg in specs(ch):
        if sg not in cache:
            so = np.load(CAND[sg]); u = 1 + EB.ASTAR * np.load(f'{SCR}/d/{sg}.npy'); sn = (so * np.where(u < 0, -1, 1)).astype(so.dtype); np.save(f'{SCR}/s_new_{sg}.npy', sn); cache[sg] = (np.abs(u), CAND[sg], f'{SCR}/s_new_{sg}.npy')
        a, sold, snew = cache[sg]; T = chi if dl is None else chi + lnu(a, dl); assert np.isfinite(T).all(); p = f'{SCR}/tabs/{tag}.npy'; np.save(p, T)
        m = dict(tag=tag, out=f'{RUN}/grades/{tag}.json', table=p, mode='faithful', sign=sold if fam == 'old' else snew)
        if tag in ('P0', 'ctrl_P0') : m['known'] = dict(N=N_P0, rel=1e-8) if tag == 'ctrl_P0' or ch == 'S_R1' else None
        if tag == 'ctrl_a' or (tag == 'a' and ch == 'S_R1'): m['known'] = dict(N=N_B, rel=1e-8)
        if m.get('known') is None: m.pop('known', None)
        man.append(m)
    json.dump(man, open(f'{RUN}/manifest.json', 'w'), indent=1); print('chosen', ch, len(man), 'tables')
def gate(RUN, SCR='/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/c6_kinkflip'):
    W = json.load(open(f'{SCR}/weights.json')); ch = W['chosen']; R = {}; bad = []
    for tag, _, _, _ in specs(ch):
        p = f'{RUN}/grades/{tag}.json'
        if not os.path.exists(p): bad.append('missing ' + tag); continue
        r = json.load(open(p))
        if r.get('status') != 'DONE': bad.append(f'{tag} status {r.get("status")}'); continue
        R[tag] = r
        if not r['known_case'].get('passed'): bad.append('grader guard failed ' + tag)
        if r.get('known_pass') is False: bad.append(f'known case failed {tag} rel {r["known_rel"]:.2e}')
    if bad: print('VERDICT_KF GATE FAIL ' + '; '.join(bad)); sys.exit(1)
    N = {k: v['N'] for k, v in R.items()}; kc = {}; ka = 'ctrl_a' if 'ctrl_a' in N else 'a'; kp = 'ctrl_P0' if 'ctrl_P0' in N else 'P0'
    kc['a_S_R1_vs_0.7356828'] = abs(N[ka] / N_B - 1); kc['P0_S_R1_vs_0.9455100'] = abs(N[kp] / N_P0 - 1)
    kc['d1e-12_vs_b'] = abs(N['d_1e-12'] / N['b'] - 1); kc['c1e-12_vs_a'] = abs(N['c_1e-12'] / N['a'] - 1)
    kc['broken_vs_c0.1'] = abs(N['broken_d_0.1_sold'] / N['c_0.1'] - 1); kc['d0.1_vs_broken'] = abs(N['d_0.1'] / N['broken_d_0.1_sold'] - 1)
    ok = kc['a_S_R1_vs_0.7356828'] <= 1e-8 and kc['P0_S_R1_vs_0.9455100'] <= 1e-8 and kc['d1e-12_vs_b'] <= 1e-6 and kc['c1e-12_vs_a'] <= 1e-6 and kc['broken_vs_c0.1'] <= 1e-9 and kc['d0.1_vs_broken'] > 1e-6
    out = dict(chosen=ch, weights=W['weights'], N=N, alpha_grade={k: v['alpha'] for k, v in R.items()}, N_alpha0={k: v['N_alpha0'] for k, v in R.items()}, known=kc, ok=ok, units='dE_FN per site; N = grader best alpha (faithful)')
    D = {}
    for dl in DELTAS: D[dl] = dict(b_a=N['b'] - N['a'], d_c=N[f'd_{dl:g}'] - N[f'c_{dl:g}'], c_a=N[f'c_{dl:g}'] - N['a']); D[dl]['share'] = D[dl]['d_c'] / D[dl]['b_a']
    out['diff'] = {str(k): v for k, v in D.items()}; json.dump(out, open(f'{RUN}/result.json', 'w'), indent=1)
    print('chosen sign', ch, '; weights w_u (n a^2|u|) / w_born / rows:', {k: (v['w_u'], v['w_born'], v['share_rows']) for k, v in W['weights'].items()})
    for k, v in N.items(): print(f'{k:20s} {v * 1e6:.5f} (alpha {R[k]["alpha"]:+.4f}) bare {R[k]["N_alpha0"] * 1e6:.5f}')
    print('known', kc)
    for dl, v in D.items(): print(f'delta {dl}: (b)-(a) {v["b_a"] * 1e6:+.5f} (d)-(c) {v["d_c"] * 1e6:+.5f} (c)-(a) {v["c_a"] * 1e6:+.5f} share {v["share"]:.3f}')
    print('VERDICT_KF GATE PASS: a(S_R1) = 0.7356828 and P0(S_R1) = 0.9455100 (1e-8), delta 1e-12 = a/b, broken = c exactly and d differs, guard passed' if ok else 'VERDICT_KF GATE FAIL known cases ' + str(kc)); sys.exit(0 if ok else 1)
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'quant': quant(a[1])
    elif a[0] == 'select': select(a[1])
    elif a[0] == 'make': make(a[1], a[2])
    elif a[0] == '--gate': gate(a[1])
