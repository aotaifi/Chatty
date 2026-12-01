#!/usr/bin/env python3
"""kf_alpha.py: STORAGE_PROBLEM.md 'ALPHA OF THE SIGNED STEP, REGISTERED' rung 2, after kf_tables.py (job 18377156): same chi_0, same sign candidates, u = 1 + m*ASTAR*(E_L - E) recomputed per m in MS.
 guides (a) s_old|chi||u|, (b) s_new|chi||u|, (c) s_old|chi|max(|u|,0.1), (d) s_new|chi|max(|u|,0.1) for the sign chosen by kf_tables.select (SCR/weights.json); control S_R1 (a),(b); broken = (d) at 2 alpha* under s_old (must equal (c) exactly).
usage: kf_alpha.py make SCR RUN | --gate RUN SCR RUN1"""
import os, sys, json
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eb_tables as EB, bond_split as BS, kf_tables as KF
MS = [1.0, 1.5, 2.0, 3.0]; DL = 0.1
def specs(ch):
    L = [(f'{g}_m{m:g}', g, m, ch) for m in MS for g in ('a', 'b', 'c', 'd')] + [('broken_d_m2_sold', 'broken', 2.0, ch)]
    if ch != 'S_R1': L += [(f'ctrl_{g}_m{m:g}', g, m, 'S_R1') for m in MS for g in ('a', 'b')]
    return L
def flipw(SCR, sg, m):
    chi = np.load(EB.CHI0).astype(np.float64); n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); u = 1 + m * EB.ASTAR * np.load(f'{SCR}/d/{sg}.npy'); neg = u < 0; w = n * np.exp(2 * (chi - chi.max()))
    return dict(m=m, sg=sg, share_rows=float(neg.mean()), w_born=float(w[neg].sum() / w.sum()), w_u=float((w * np.abs(u))[neg].sum() / (w * np.abs(u)).sum()), n_neg=int(neg.sum()))
def make(SCR, RUN):
    ch = json.load(open(f'{SCR}/weights.json'))['chosen']; chi = np.load(EB.CHI0).astype(np.float64); T = f'{SCR}/alpha_tabs'; os.makedirs(T, exist_ok=True); os.makedirs(f'{RUN}/grades', exist_ok=True)
    r1 = json.load(open(f'{RUN}/../result.json'))['N']; man = []; FW = []; sc = {}
    for sg in {x[3] for x in specs(ch)}:
        for m in MS: FW.append(flipw(SCR, sg, m))
    json.dump(FW, open(f'{RUN}/flipweights.json', 'w'), indent=1)
    for tag, g, m, sg in specs(ch):
        so = np.load(KF.CAND[sg]); u = 1 + m * EB.ASTAR * np.load(f'{SCR}/d/{sg}.npy'); sn_p = f'{SCR}/alpha_tabs/s_new_{sg}_m{m:g}.npy'
        if not os.path.exists(sn_p): np.save(sn_p, (so * np.where(u < 0, -1, 1)).astype(so.dtype))
        dl = 0 if g in ('a', 'b') else DL; T_ = chi + KF.lnu(np.abs(u), dl); p = f'{T}/{tag}.npy'; np.save(p, T_)
        sign = sn_p if g in ('b', 'd') else KF.CAND[sg]
        e = dict(tag=tag, out=f'{RUN}/grades/{tag}.json', table=p, mode='faithful', sign=sign)
        k1 = ({'a': 'a', 'b': 'b', 'c': 'c_0.1', 'd': 'd_0.1'}.get(g) if sg == ch else 'ctrl_' + g)
        if m == 1.0 and k1 and k1 in r1: e['known'] = dict(N=r1[k1], rel=1e-9)
        man.append(e)
    json.dump(man, open(f'{RUN}/manifest.json', 'w'), indent=1); print('chosen', ch, len(man), 'tables')
def gate(RUN, SCR, RUN1):
    ch = json.load(open(f'{SCR}/weights.json'))['chosen']; R = {}; bad = []
    for tag, g, m, sg in specs(ch):
        p = f'{RUN}/grades/{tag}.json'
        if not os.path.exists(p): bad.append('missing ' + tag); continue
        r = json.load(open(p))
        if r.get('status') != 'DONE': bad.append(f'{tag} status {r.get("status")}'); continue
        R[tag] = r
        if not r['known_case'].get('passed'): bad.append('grader guard failed ' + tag)
        if r.get('known_pass') is False: bad.append(f'known case failed {tag} rel {r["known_rel"]:.2e}')
    if bad: print('VERDICT_KFA GATE FAIL ' + '; '.join(bad)); sys.exit(1)
    N = {k: v['N'] for k, v in R.items()}; kc = dict(broken_vs_c_m2=abs(N['broken_d_m2_sold'] / N['c_m2'] - 1), d_vs_broken_m2=abs(N['d_m2'] / N['broken_d_m2_sold'] - 1))
    r1 = json.load(open(f'{RUN1}/result.json'))['N']; kc['m1_vs_job1'] = max(abs(N['a_m1'] / r1['a'] - 1), abs(N['b_m1'] / r1['b'] - 1), abs(N['c_m1'] / r1['c_0.1'] - 1), abs(N['d_m1'] / r1['d_0.1'] - 1))
    ok = kc['broken_vs_c_m2'] == 0 and kc['d_vs_broken_m2'] > 1e-6 and kc['m1_vs_job1'] <= 1e-9
    FW = json.load(open(f'{RUN}/flipweights.json')); fam = [g for g in ('a', 'b', 'c', 'd')]; mins = {}
    for g in fam:
        v = {m: N[f'{g}_m{m:g}'] for m in MS}; mb = min(v, key=v.get); mins[g] = dict(m_min=mb, N_min=v[mb], edge=mb in (MS[0], MS[-1]))
    if ch != 'S_R1':
        for g in ('a', 'b'):
            v = {m: N[f'ctrl_{g}_m{m:g}'] for m in MS}; mb = min(v, key=v.get); mins['ctrl_' + g] = dict(m_min=mb, N_min=v[mb], edge=mb in (MS[0], MS[-1]))
    json.dump(dict(chosen=ch, N=N, alpha_grade={k: v['alpha'] for k, v in R.items()}, known=kc, ok=ok, mins=mins, flipweights=FW), open(f'{RUN}/result.json', 'w'), indent=1)
    print('chosen', ch, '; N (1e-6/site) per m:'); 
    for tag in N: print(f'  {tag:22s} {N[tag] * 1e6:.5f}')
    print('mins', mins); print('flip weights', [(f['sg'], f['m'], f['w_u'], f['w_born'], f['share_rows']) for f in FW]); print('known', kc)
    print('VERDICT_KFA GATE PASS: 1.0 alpha* = job 18377156 (1e-9), broken = c exactly and d differs, guard passed' if ok else 'VERDICT_KFA GATE FAIL ' + str(kc)); sys.exit(0 if ok else 1)
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'make': make(a[1], a[2])
    elif a[0] == '--gate': gate(a[1], a[2], a[3])
