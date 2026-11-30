#!/usr/bin/env python3
"""eb_tables.py: STORAGE_PROBLEM.md 'BOTH FACTORS ON THE BASE AS THE GUIDE (Eb)', part (i), 6x6 c6 chain.
Guide table  ln g = ln chi_0 + s * ln|1 + alpha (E_L[chi_0] - E)| + c * f_J[chi_0],   chi_0 = ref2hop/NNx/x1/x1fit/tables/t_R.npy, sign S_R1.
 E, E_L : moments of chi_0 as round_map.moments (E = chi_0's own variational energy; d = E_L - E).  l = lanc(): log(max(|1+alpha d|, e^-60)), as round_map.
 f_J    : fJ_and_VsK of round_map.py / rangelimit_rounds.py copied verbatim, evaluated on lg = ln chi_0 ITSELF (round_map evaluates it on G = chi|1+alpha d|),
          with E' = EPRIME = E_at_alpha of round_map's 'start' search of chi_0 (known0/map/round_map.json, 'Eprime_used' = the absolute E of the FN solve at alpha_start).
 (b) of 11-18/19 = (alpha*, s = 0.94, c = 0.72): the l column scaled by 0.94 (ln|1+alpha d|^0.94), not a different alpha.
usage: eb_tables.py prep   SCR            d = E_L - E and f_J[chi_0] -> SCR/d.npy, SCR/fJ.npy (+ checks vs stored round_map outputs)   [GPU node]
       eb_tables.py make   SCR RUN I NB   tables of batch I of NB -> SCR/tabs/*.npy and RUN/manifest_I.json
       eb_tables.py --gate RUN SCR        collect RUN/grades/*.json -> RUN/result.json, check known cases (exit 1 on failure)"""
import os, sys, json, time, hashlib
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SR1 = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/cycle5_r1/S_R1.npy'; SR1_MD5 = 'ecb4b8b5c2f6f08a56ac0c602685387a'
AR = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
CHI0 = f'{AR}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'; CHI0_MD5 = '4db4075d9b02720ca464b4fc3628c15e'
LPART0 = f'{AR}/cycle6_store/map0/l_part.npy'; FJG0 = f'{AR}/cycle6_store/map0/fJG.npy'
KN0 = f'{AR}/c6_ex1/known0/map/round_map.json'
ASTAR = -0.121589                       # alpha_start of round_map on chi_0 (known0 task.json alpha_start); the l_part of c6_ex1 c1_base is built with it
EPRIME = -18.137113501710186            # round_map 'Eprime_used' on chi_0 (E of the FN solve at alpha_start)
N_C1BASE, N_K0 = 7.356828417570682e-07, 9.455100396454302e-07   # c6_ex1 c1_base N (grader alpha -0.069549), known0 N_start
ALPHAS = [0.0, ASTAR, 0.75 * ASTAR, 1.25 * ASTAR]; CS = [0.0, 0.5, 0.72, 1.0, 1.307, 1.6, 2.0]
def grid():
    L = [(a, 1.0, c) for a in ALPHAS for c in CS] + [(ASTAR, 0.94, 0.72)]
    # alpha = 0 is the unperturbed chi_0 + c f_J (s irrelevant)
    return [dict(alpha=round(a, 6), s=s, c=c, tag=f'a{a:+.6f}_s{s:g}_c{c:g}') for a, s, c in L]
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def log(m): print(f'[{time.strftime("%H:%M:%S")}] PROGRESS {m}', flush=True)

def fJ_and_VsK_factory():
    import bond_split as BS
    n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); s = np.load(SR1).astype(np.float64); D = len(n)
    t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); HW = BS.HW; JW = BS.JW; RS = 32768
    def fJ_and_VsK(lg, Ep):     # round_map.py body per chunk (verbatim arithmetic); chunks independent, run in 16 threads
        from concurrent.futures import ThreadPoolExecutor
        fj = np.empty(D); vk = np.empty(D)
        def chunk(i0):
            i1 = min(D, i0 + RS); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
            ss = s[i0:i1, None] * s[tt]; blk = va & (ss > 0); kpt = va & (ss < 0); Hxx = 27.0 - 0.5 * (va * JW[None, :]).sum(1)
            ratio = np.exp(np.clip(lg[tt] - lg[i0:i1, None], -700, 700)); VA = (blk * HW * ratio).sum(1); SK = (kpt * HW * ratio).sum(1)
            den = Hxx + VA - Ep; nb = int((den <= 0).sum() + (SK <= 0).sum())
            with np.errstate(divide='ignore', invalid='ignore'): fj[i0:i1] = np.log(SK) - np.log(den); vk[i0:i1] = VA / SK
            return nb
        with ThreadPoolExecutor(16) as ex: nbad = sum(ex.map(chunk, range(0, D, RS)))
        return fj, vk, nbad
    return fJ_and_VsK

def lanc_l(d, al): return np.log(np.maximum(np.abs(1.0 + al * d), np.exp(-60.0))) if al != 0 else np.zeros_like(d)

def prep(SCR):
    import grade_gpu as GG, jax.numpy as jnp
    os.makedirs(SCR, exist_ok=True); assert md5(SR1) == SR1_MD5 and md5(CHI0) == CHI0_MD5
    rj = json.load(open(KN0)); assert abs(rj['Eprime_used'] - EPRIME) < 1e-12 and rj['alpha_start'] == ASTAR
    chi = np.load(CHI0).astype(np.float64); G = GG.Grader(SR1); E, d = G.moments(jnp.asarray(chi)); d = np.asarray(d)
    log(f'E {E!r} (round_map start E_abs_moments {rj["start"]["E_abs_moments"]!r}) d range {d.min():.4g} {d.max():.4g}')
    assert abs(E / rj['start']['E_abs_moments'] - 1) < 1e-12, 'moments E differs from round_map record'
    np.save(f'{SCR}/d.npy', d); del G
    l = lanc_l(d, ASTAR); lp = np.load(LPART0); chk_l = float(np.abs(l - lp).max()); log(f'check l(alpha*) vs cycle6_store/map0/l_part.npy max|diff| {chk_l:.3e}')
    fJ = fJ_and_VsK_factory(); t = time.time()
    lG = chi + lp; fG, _, nb = fJ(lG, EPRIME); fref = np.load(FJG0); chk_fG = float(np.abs(fG - fref).max())
    log(f'check fJ_and_VsK on G = chi_0 + stored l_part vs map0/fJG.npy max|diff| {chk_fG:.3e} nbad {nb} ({time.time() - t:.0f}s)')
    f0, _, nb0 = fJ(chi, EPRIME); log(f'f_J[chi_0] range {f0.min():.4f} {f0.max():.4f} nbad {nb0} finite {bool(np.isfinite(f0).all())}'); assert np.isfinite(f0).all() and nb0 == 0
    np.save(f'{SCR}/fJ.npy', f0)
    json.dump(dict(E=E, Eprime=EPRIME, alpha_star=ASTAR, chk_l_maxdiff=chk_l, chk_fJG_maxdiff=chk_fG, fJ_chi0_range=[float(f0.min()), float(f0.max())], fJ_nbad=nb0, fJ_chi0_md5=md5(f'{SCR}/fJ.npy'), d_md5=md5(f'{SCR}/d.npy')), open(f'{SCR}/prep.json', 'w'), indent=1)
    assert chk_l < 1e-7 and chk_fG < 1e-9, 'building blocks do not reproduce the stored round_map outputs'
    log('PREP DONE')

def make(SCR, RUN, I, NB):
    chi = np.load(CHI0).astype(np.float64); d = np.load(f'{SCR}/d.npy'); fJ = np.load(f'{SCR}/fJ.npy'); os.makedirs(f'{SCR}/tabs', exist_ok=True); os.makedirs(f'{RUN}/grades', exist_ok=True)
    G = grid(); man = []
    for k, e in enumerate(G):
        if k % NB != I: continue
        p = f'{SCR}/tabs/{e["tag"]}.npy'; T = chi + e['s'] * lanc_l(d, e['alpha']) + e['c'] * fJ if e['alpha'] != 0 else chi + e['c'] * fJ
        assert np.isfinite(T).all(); np.save(p, T)
        m = dict(tag=e['tag'], out=f'{RUN}/grades/{e["tag"]}.json', table=p, mode='faithful')
        if e['c'] == 0 and e['alpha'] == 0: m['known'] = dict(N=N_K0, rel=1e-8)
        if e['c'] == 0 and e['alpha'] == round(ASTAR, 6) and e['s'] == 1.0: m['known'] = dict(N=N_C1BASE, alpha=-0.069549, rel=1e-8)
        man.append(m)
    json.dump(man, open(f'{RUN}/manifest_{I}.json', 'w'), indent=1); log(f'batch {I}: {len(man)} tables')

def gate(RUN, SCR):
    G = grid(); R = {}; bad = []
    for e in G:
        p = f'{RUN}/grades/{e["tag"]}.json'
        if not os.path.exists(p): bad.append('missing ' + e['tag']); continue
        r = json.load(open(p))
        if r.get('status') != 'DONE': bad.append(f'{e["tag"]} status {r.get("status")}'); continue
        R[e['tag']] = dict(e, N=r['N'], alpha_grade=r['alpha'], N_bare=r['N_alpha0'], known_rel=r.get('known_rel'), known_pass=r.get('known_pass'), guard=r['known_case'], md5_table=r['md5_parts'])
    for t, r in R.items():
        if r['known_pass'] is False: bad.append('known case failed ' + t)
        if not r['guard'].get('passed'): bad.append('grade_gpu guard failed ' + t)
    k0 = R.get(f'a+0.000000_s1_c0') or R.get('a+0_s1_c0') or next((r for r in R.values() if r['alpha'] == 0 and r['c'] == 0), None)
    k1 = next((r for r in R.values() if r['alpha'] == round(ASTAR, 6) and r['c'] == 0 and r['s'] == 1.0), None)
    out = dict(units='dE_FN per site above E0; N = grader best alpha (faithful), N_bare = grader alpha = 0 (bare FN of the guide table)', alpha_star=ASTAR, Eprime=EPRIME, rows=R, problems=bad)
    if k0 and k1:
        pool = [r for r in R.values() if not (r['c'] == 0)]; best = min(R.values(), key=lambda r: r['N']); c_best_a0 = min((r for r in R.values() if r['alpha'] == 0), key=lambda r: r['N'])
        out.update(N_best=best['N'], best=dict(alpha=best['alpha'], s=best['s'], c=best['c'], alpha_grade=best['alpha_grade']), N_alpha0_c_best=c_best_a0['N'], c_best_alpha0=c_best_a0['c'],
                   share=(N_C1BASE - best['N']) / (N_K0 - c_best_a0['N']), k0_rel=k0['known_rel'], k1_rel=k1['known_rel'],
                   rel_best_bare=dict(alpha=best['alpha'], c=best['c'], N_bare=best['N_bare']))
    json.dump(out, open(f'{RUN}/result.json', 'w'), indent=1, default=float)
    print('alpha      s    c     N_graded  (alpha_grade)   N_bare(alpha_grade=0)   [1e-6/site]')
    for r in R.values(): print(f'{r["alpha"]:+.6f} {r["s"]:g} {r["c"]:<5g} {r["N"] * 1e6:.5f} ({r["alpha_grade"]:+.4f})   {r["N_bare"] * 1e6:.5f}')
    if k0 and k1: print(f'known0 (alpha 0,c 0) N {k0["N"]:.10e} rel {k0["known_rel"]:.2e} ; known1 (alpha*,c 0) N {k1["N"]:.10e} rel {k1["known_rel"]:.2e}; N_best {out["N_best"] * 1e6:.5f} {out["best"]}; share {out["share"]:.4f}')
    print(('VERDICT_EB GATE FAIL ' + '; '.join(bad)) if (bad or not (k0 and k1)) else 'VERDICT_EB GATE PASS: both known cases within 1e-8 rel, all 29 tables graded, grade_gpu guard passed')
    sys.exit(1 if (bad or not (k0 and k1)) else 0)

# ---------------------------------------------------------------- ext: wider grid, Eb vs the FULL round at matched (alpha, c)   (lead 2026-11-30)
# Eb   : chi_0 + l(alpha) + c f_J[chi_0]          (f_J[chi_0] from prep, E' = EPRIME)
# full : G = chi_0 + l(alpha);  G + c f_J[G]       (round_map's form; E' = EPRIME for every alpha, the value round_map uses at alpha*; f_J[G] recomputed per alpha)
XA = [1.0, 1.25, 1.5, 1.75, 2.0]; XC = [1.307, 2.0, 2.5, 3.0, 4.0]
def grid_ext(): return [dict(fam=f, k=k, alpha=round(m * ASTAR, 6), m=m, c=c, tag=f'{f}_m{m:g}_c{c:g}') for f in ('E', 'F') for k, m in enumerate(XA) for c in XC]
def prep_ext(SCR):
    os.makedirs(f'{SCR}/ext', exist_ok=True); chi = np.load(CHI0).astype(np.float64); d = np.load(f'{SCR}/d.npy'); fJ = fJ_and_VsK_factory(); rec = {}
    for k, m in enumerate(XA):
        lG = chi + lanc_l(d, m * ASTAR); t = time.time(); fG, _, nb = fJ(lG, EPRIME); assert np.isfinite(fG).all() and nb == 0, (m, nb); np.save(f'{SCR}/ext/fJG_{k}.npy', fG)
        rec[str(m)] = dict(range=[float(fG.min()), float(fG.max())], nbad=nb)
        if m == 1.0:
            chk = float(np.abs(fG - np.load(FJG0)).max()); rec[str(m)]['chk_vs_map0_fJG'] = chk; log(f'f_J[G] at alpha*: max|diff| vs stored map0/fJG.npy {chk:.3e}'); assert chk < 1e-6
        log(f'm={m}: f_J[G] range {fG.min():.4f} {fG.max():.4f} ({time.time() - t:.0f}s)')
    json.dump(rec, open(f'{SCR}/ext/prep_ext.json', 'w'), indent=1); log('PREP_EXT DONE')
def make_ext(SCR, RUN, I, NB):
    chi = np.load(CHI0).astype(np.float64); d = np.load(f'{SCR}/d.npy'); fJ0 = np.load(f'{SCR}/fJ.npy'); os.makedirs(f'{SCR}/ext/tabs', exist_ok=True); os.makedirs(f'{RUN}/ext/grades', exist_ok=True)
    prev = json.load(open(f'{RUN}/result.json'))['rows']; man = []; cache = {}
    for j, e in enumerate(grid_ext()):
        if j % NB != I: continue
        l = lanc_l(d, e['alpha'])
        if e['fam'] == 'E': T = chi + l + e['c'] * fJ0
        else:
            if e['k'] not in cache: cache = {e['k']: np.load(f'{SCR}/ext/fJG_{e["k"]}.npy')}
            T = chi + l + e['c'] * cache[e['k']]
        assert np.isfinite(T).all(); p = f'{SCR}/ext/tabs/{e["tag"]}.npy'; np.save(p, T)
        m = dict(tag=e['tag'], out=f'{RUN}/ext/grades/{e["tag"]}.json', table=p, mode='faithful')
        if e['fam'] == 'F' and e['m'] == 1.0 and e['c'] == 1.307: m['known'] = dict(N=5.942835229354337e-07, alpha=-0.125334, rel=1e-8)
        if e['fam'] == 'E' and e['m'] == 1.0 and e['c'] == 1.307:
            pr = prev['a-0.121589_s1_c1.307']; m['known'] = dict(N=pr['N'], alpha=pr['alpha_grade'], rel=1e-8)    # repeat of the first batch (same table, same grader)
        man.append(m)
    json.dump(man, open(f'{RUN}/ext/manifest_{I}.json', 'w'), indent=1); log(f'ext batch {I}: {len(man)} tables')
def gate_ext(RUN, SCR):
    R = {}; bad = []
    for e in grid_ext():
        p = f'{RUN}/ext/grades/{e["tag"]}.json'
        if not os.path.exists(p): bad.append('missing ' + e['tag']); continue
        r = json.load(open(p))
        if r.get('status') != 'DONE': bad.append(f'{e["tag"]} status {r.get("status")}'); continue
        R[e['tag']] = dict(e, N=r['N'], alpha_grade=r['alpha'], N_bare=r['N_alpha0'], known_rel=r.get('known_rel'), known_pass=r.get('known_pass'), guard=r['known_case']['passed'])
        if r.get('known_pass') is False: bad.append('known case failed ' + e['tag'])
        if not r['known_case']['passed']: bad.append('guard failed ' + e['tag'])
    out = dict(rows=R, problems=bad, Eprime=EPRIME, alpha_star=ASTAR, note='N graded = grader best alpha; N_bare = grader alpha 0; share = (0.7357 - N_Eb)/(0.7357 - N_full) at matched (alpha, c)')
    if not bad:
        for f, nm in (('E', 'Eb'), ('F', 'full')):
            rows = [r for r in R.values() if r['fam'] == f]; b = min(rows, key=lambda r: r['N']); ib = XA.index(b['m']); ic = XC.index(b['c'])
            out['best_' + nm] = dict(N=b['N'], m=b['m'], alpha=b['alpha'], c=b['c'], alpha_grade=b['alpha_grade'], N_bare=b['N_bare'], edge_alpha=bool(ib in (0, len(XA) - 1)), edge_c=bool(ic in (0, len(XC) - 1)))
        out['share'] = {f'm{m:g}_c{c:g}': (N_C1BASE - R[f'E_m{m:g}_c{c:g}']['N']) / (N_C1BASE - R[f'F_m{m:g}_c{c:g}']['N']) for m in XA for c in XC}
    json.dump(out, open(f'{RUN}/ext/result.json', 'w'), indent=1, default=float)
    print('m(alpha) c | Eb graded (a_g) bare | full graded (a_g) bare | share')
    for m in XA:
        for c in XC:
            if bad: break
            a = R[f'E_m{m:g}_c{c:g}']; b = R[f'F_m{m:g}_c{c:g}']
            print(f'{m:g} ({a["alpha"]:+.4f}) {c:g} | {a["N"] * 1e6:.4f} ({a["alpha_grade"]:+.3f}) {a["N_bare"] * 1e6:.4f} | {b["N"] * 1e6:.4f} ({b["alpha_grade"]:+.3f}) {b["N_bare"] * 1e6:.4f} | {out["share"][f"m{m:g}_c{c:g}"]:.3f}')
    if not bad: print('best Eb', out['best_Eb']); print('best full', out['best_full'])
    k = R.get('F_m1_c1.307'); print('known full (alpha*, c 1.307):', None if not k else f'N {k["N"]:.10e} rel {k["known_rel"]:.2e}')
    ok = (not bad) and k is not None and k['known_pass']
    print('VERDICT_EB_EXT GATE PASS: full-round known case 0.5942835 within 1e-8, all 50 tables graded, guards passed' if ok else 'VERDICT_EB_EXT GATE FAIL ' + '; '.join(bad)); sys.exit(0 if ok else 1)

if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'prep': prep(a[1])
    elif a[0] == 'make': make(a[1], a[2], int(a[3]), int(a[4]))
    elif a[0] == '--gate': gate(a[1], a[2])
    elif a[0] == 'prep_ext': prep_ext(a[1])
    elif a[0] == 'make_ext': make_ext(a[1], a[2], int(a[3]), int(a[4]))
    elif a[0] == '--gate_ext': gate_ext(a[1], a[2])
    else: sys.exit('usage')
