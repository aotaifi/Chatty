#!/usr/bin/env python3
"""kf_alpha.py: STORAGE_PROBLEM.md 'ALPHA OF THE SIGNED STEP, REGISTERED' rung 2, after kf_tables.py (job 18377156). Spec FN-lead 2026-12-02 (+ amp lead: delta 0.3).
 u_m = 1 + m*ASTAR*(E_L - E), E_L under the OLD sign; s_new(m) = s_old*sgn(u_m); u_1 is the filled amplitude of every guide.
 (a) s_old|chi||u_1|; (b) s_new(m)|chi||u_m| m in BM; (c) s_old|chi|max(|u_1|,dl) dl in DLS (m=1); (d) s_new(m)|chi|max(|u_1|,dl) m in DM, dl in DLS: sign at m, amplitude ALWAYS the m=1 one.
 Same for the control S_R1 (prefix ctrl_) when the chosen sign is not S_R1. broken = (d) at m=2, dl=0.1 graded under s_old (amplitude max(|u_1|,0.1)) must equal (c, dl 0.1) exactly and differ from the real (d) m=2.
 flip weights (n chi^2|u_m|, n chi^2, row share on u_m<0) for m in FM per sign -> flipweights.json.
usage: kf_alpha.py make SCR RUN | --gate RUN SCR RUN1 | --selftest"""
import os, sys, json
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eb_tables as EB, bond_split as BS, kf_tables as KF
BM = [1.0, 1.25, 1.5]; DM = [1.0, 1.5, 2.0]; DLS = [0.1, 0.3]; FM = [1.0, 1.25, 1.5, 2.0]; DK = 0.1   # DK: the delta job 18377156 also graded (known case, broken)
def build(chi, dE, so, g, m, dl, astar):
    """table and sign array of guide g in (a, b, c, d, broken); pure numpy, no project files."""
    um = 1 + m * astar * dE; u1 = 1 + astar * dE; snew = (so * np.where(um < 0, -1, 1)).astype(so.dtype)
    if g == 'a': return chi + KF.lnu(np.abs(u1), 0), so
    if g == 'b': return chi + KF.lnu(np.abs(um), 0), snew
    if g in ('c', 'broken'): return chi + KF.lnu(np.abs(u1), dl), so
    if g == 'd': return chi + KF.lnu(np.abs(u1), dl), snew
    raise ValueError(g)
def specs(ch):
    """(tag, guide, m, delta, sign candidate, job-1 key or None)."""
    L = []
    for sg in [ch] + ([] if ch == 'S_R1' else ['S_R1']):
        P = '' if sg == ch else 'ctrl_'
        L.append((P + 'a', 'a', 1.0, 0, sg, P + 'a'))
        L += [(f'{P}b_m{m:g}', 'b', m, 0, sg, P + 'b' if m == 1.0 else None) for m in BM]
        L += [(f'{P}c_dl{dl:g}', 'c', 1.0, dl, sg, f'{P}c_0.1' if dl == DK else None) for dl in DLS]
        L += [(f'{P}d_m{m:g}_dl{dl:g}', 'd', m, dl, sg, f'{P}d_0.1' if (m == 1.0 and dl == DK) else None) for dl in DLS for m in DM]
    L.append((f'broken_d_m2_dl{DK:g}_sold', 'broken', 2.0, DK, ch, None))
    return L
def flipw(SCR, sg, m):
    chi = np.load(EB.CHI0).astype(np.float64); n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); u = 1 + m * EB.ASTAR * np.load(f'{SCR}/d/{sg}.npy'); neg = u < 0; w = n * np.exp(2 * (chi - chi.max()))
    return dict(m=m, sg=sg, share_rows=float(neg.mean()), w_born=float(w[neg].sum() / w.sum()), w_u=float((w * np.abs(u))[neg].sum() / (w * np.abs(u)).sum()), n_neg=int(neg.sum()))
def make(SCR, RUN):
    ch = json.load(open(f'{SCR}/weights.json'))['chosen']; chi = np.load(EB.CHI0).astype(np.float64); T = f'{SCR}/alpha_tabs'; os.makedirs(T, exist_ok=True); os.makedirs(f'{RUN}/grades', exist_ok=True)
    r1 = json.load(open(f'{RUN}/../result.json'))['N']; man = []; FW = []; first = {}
    for sg in [ch] + ([] if ch == 'S_R1' else ['S_R1']):
        for m in FM: FW.append(flipw(SCR, sg, m))
    json.dump(FW, open(f'{RUN}/flipweights.json', 'w'), indent=1)
    for tag, g, m, dl, sg, k1 in specs(ch):
        so = np.load(KF.CAND[sg]); dE = np.load(f'{SCR}/d/{sg}.npy'); T_, sgn = build(chi, dE, so, g, m, dl, EB.ASTAR); p = f'{T}/{tag}.npy'; np.save(p, T_)
        if g == 'd':   # the amplitude of (d) must not move with m
            if (sg, dl) in first: assert np.array_equal(first[(sg, dl)], T_), 'd amplitude changed with m ' + tag
            first[(sg, dl)] = T_
        if g in ('b', 'd'):
            sp = f'{T}/s_new_{sg}_m{m:g}.npy'
            if not os.path.exists(sp): np.save(sp, sgn)
            sign = sp
        else: sign = KF.CAND[sg]
        e = dict(tag=tag, out=f'{RUN}/grades/{tag}.json', table=p, mode='faithful', sign=sign)
        if k1 and k1 in r1: e['known'] = dict(N=r1[k1], rel=1e-9)
        man.append(e)
    json.dump(man, open(f'{RUN}/manifest.json', 'w'), indent=1); print('chosen', ch, len(man), 'tables')
def gate(RUN, SCR, RUN1):
    ch = json.load(open(f'{SCR}/weights.json'))['chosen']; R = {}; bad = []; S = specs(ch)
    for tag, g, m, dl, sg, k1 in S:
        p = f'{RUN}/grades/{tag}.json'
        if not os.path.exists(p): bad.append('missing ' + tag); continue
        r = json.load(open(p))
        if r.get('status') != 'DONE': bad.append(f'{tag} status {r.get("status")}'); continue
        R[tag] = r
        if not r['known_case'].get('passed'): bad.append('grader guard failed ' + tag)
        if r.get('known_pass') is False: bad.append(f'known case failed {tag} rel {r["known_rel"]:.2e}')
    if bad: print('VERDICT_KFA GATE FAIL ' + '; '.join(bad)); sys.exit(1)
    N = {k: v['N'] for k, v in R.items()}; r1 = json.load(open(f'{RUN1}/result.json'))['N']
    kc = dict(broken_vs_c=abs(N[f'broken_d_m2_dl{DK:g}_sold'] / N[f'c_dl{DK:g}'] - 1), d_vs_broken_m2=abs(N[f'd_m2_dl{DK:g}'] / N[f'broken_d_m2_dl{DK:g}_sold'] - 1))
    kc['m1_vs_job1'] = max(abs(N[t] / r1[k] - 1) for t, g, m, dl, sg, k in S if k and m == 1.0 and k in r1)
    kc['n_job1_keys'] = sum(1 for t, g, m, dl, sg, k in S if k and m == 1.0 and k in r1)
    ok = kc['broken_vs_c'] <= 1e-9 and kc['d_vs_broken_m2'] > 1e-6 and kc['m1_vs_job1'] <= 1e-9 and kc['n_job1_keys'] >= 4
    FW = json.load(open(f'{RUN}/flipweights.json')); mins = {}
    for sg in [ch] + ([] if ch == 'S_R1' else ['S_R1']):
        P = '' if sg == ch else 'ctrl_'; Nb1 = N[f'{P}b_m1']
        def mn(fam, ms, key):
            v = {m: N[key(m)] for m in ms}; mb = min(v, key=v.get)
            return dict(m_min=mb, N_min=v[mb], rel_to_b_m1=v[mb] / Nb1, edge=mb in (ms[0], ms[-1]), per_m={str(m): x for m, x in v.items()}, per_m_rel_b_m1={str(m): x / Nb1 for m, x in v.items()})
        mins[P + 'b'] = mn('b', BM, lambda m: f'{P}b_m{m:g}'); mins[P + 'b']['N_b_m1_residual'] = Nb1
        for dl in DLS: mins[f'{P}d_dl{dl:g}'] = mn('d', DM, lambda m, dl=dl: f'{P}d_m{m:g}_dl{dl:g}')
    json.dump(dict(chosen=ch, N=N, alpha_grade={k: v['alpha'] for k, v in R.items()}, known=kc, ok=ok, mins=mins, flipweights=FW), open(f'{RUN}/result.json', 'w'), indent=1)
    print('chosen', ch, '; N (1e-6/site):')
    for tag in N: print(f'  {tag:26s} {N[tag] * 1e6:.5f}')
    for k, v in mins.items(): print('min', k, {x: v[x] for x in v if not x.startswith('per_m')})
    print('flip weights (sg, m, w_u, w_born, share_rows)', [(f['sg'], f['m'], f['w_u'], f['w_born'], f['share_rows']) for f in FW]); print('known', kc)
    print('VERDICT_KFA GATE PASS: m=1 = job 18377156 (1e-9), broken = c exactly and d differs, guard passed' if ok else 'VERDICT_KFA GATE FAIL ' + str(kc)); sys.exit(0 if ok else 1)
def selftest():
    rng = np.random.default_rng(1); n = 4000; chi = rng.normal(size=n); dE = rng.normal(scale=3, size=n); so = rng.choice([-1.0, 1.0], n).astype(np.float32); A = -0.121589
    # old d_0.1 construction (job 18377156 / pre-change kf_alpha at m=1)
    u = 1 + A * dE; old_sn = (so * np.where(u < 0, -1, 1)).astype(so.dtype); old_T = chi + KF.lnu(np.abs(u), 0.1)
    T1, s1 = build(chi, dE, so, 'd', 1.0, 0.1, A); assert np.array_equal(T1, old_T) and np.array_equal(s1, old_sn); print('d(m=1, dl=0.1) == old d_0.1 table and sign: OK')
    print('flip rows at m=1,1.5,2:', [int((1 + m * A * dE < 0).sum()) for m in (1, 1.5, 2)])
    for dl in DLS:
        Ts = {m: build(chi, dE, so, 'd', m, dl, A) for m in DM}
        assert all(np.array_equal(Ts[m][0], Ts[1.0][0]) for m in DM); assert not np.array_equal(Ts[1.5][1], Ts[1.0][1]) and not np.array_equal(Ts[2.0][1], Ts[1.5][1])
        print(f'd dl={dl}: amplitude identical for m in {DM}, sign differs between m: OK')
        for m in DM[1:]:   # the old code moved the amplitude with m: must differ from the new d
            um = 1 + m * A * dE; assert not np.array_equal(chi + KF.lnu(np.abs(um), dl), Ts[m][0])
    Tb, sb = build(chi, dE, so, 'broken', 2.0, DK, A); Tc, sc = build(chi, dE, so, 'c', 1.0, DK, A); Td, sd = build(chi, dE, so, 'd', 2.0, DK, A)
    assert np.array_equal(Tb, Tc) and np.array_equal(sb, sc) and np.array_equal(sb, so) and not np.array_equal(sd, sb) and np.array_equal(Td, Tc); print('broken (d m=2 under s_old) == c(0.1) table+sign exactly, real d(m=2) differs in sign: OK')
    Tb2, sb2 = build(chi, dE, so, 'b', 1.5, 0, A); assert np.array_equal(Tb2, chi + KF.lnu(np.abs(1 + 1.5 * A * dE), 0)); print('b amplitude moves with m: OK')
    print('tags chosen=s2:', [x[0] for x in specs('s2')]); print('SELFTEST PASS')
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'make': make(a[1], a[2])
    elif a[0] == '--gate': gate(a[1], a[2], a[3])
    elif a[0] == '--selftest': selftest()
