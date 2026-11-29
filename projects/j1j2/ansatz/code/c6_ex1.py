#!/usr/bin/env python3
"""c6_ex1.py: dispatcher of STORAGE_PROBLEM.md 'ONE EXACT ROUND ON A STORED COPY, 6x6, REGISTERED'. No new grader: every N is produced by
the chains' own code, under S_R1 as the chains ran it (stage.py: BS.S2 = S_R1, then runpy):
  grade  = consol_grade.py (same moments / lanc / efn_vec / alpha grid + parabola search as round_map.py search(); N = lowest evaluated dE_FN/site)
  round  = round_map.py (WT worktree copy, sha256 pinned as in stage.py), N_out = its 'output' search = the chains' N_T_next.
usage: c6_ex1.py task RUN DAT TAG      one task (TAG in TASKS)
       c6_ex1.py --gate RUN DAT        collect every task json -> RUN/result.json, check known cases (exit 1 on failure)
Tables are written to DAT/<tag>/ for the grade and deleted afterwards (md5 kept); nothing is copied otherwise."""
import os, sys, json, hashlib, runpy, time
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'
RMAP = f'{WT}/round_map.py'; RMAP_SHA = '30edb2fcc1c1b29b3133ab0244cb48798e2dc52f99ca1639bca493ae8d649ef1'
GRADE = f'{HERE}/consol_grade.py'; GRADE_SHA = '777268a9e9068c75e26d03065b31a283a82cdc8bc7f3aefbc71b65f529f7b071'
SR1 = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/cycle5_r1/S_R1.npy'; SR1_MD5 = 'ecb4b8b5c2f6f08a56ac0c602685387a'
AR = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'; RR = '/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6'
CHI0 = f'{AR}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'; CHI0_MD5 = '4db4075d9b02720ca464b4fc3628c15e'
C10 = f'{AR}/cycle6_store/map0/l_part.npy'; C10_MD5 = 'ce35da4855b1604b70f8e3f3af382aea'
CHAINS = {'C': 'cycle6f_store', 'C2s0': 'cycle6c2_store', 'C2s1': 'cycle6c2s2_store'}
KNOWN0_REF, KNOWN1_REF = 5.942835229354337e-07, 5.456324103647603e-07
TASKS = ['known0', 'known1', 'broken'] + [f'full4_{c}' for c in CHAINS] + ['c1_base'] + [f'c1_{c}_{k}' for c in CHAINS for k in (1, 2, 3)]
def md5(p, mmap=False):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def log(m): print(f'[{time.strftime("%H:%M:%S")}] PROGRESS {m}', flush=True)
def fail(m): print(f'VERDICT_EX1 FAILED {m}', flush=True); os._exit(2)

def chain_chi(c, k):
    """chi_k path of chain c, cross-checked against the chain's own stage{k}.json and (k<3) result.json rounds[k]."""
    d = CHAINS[c]; st = json.load(open(f'{RR}/{d}/stage{k}.json')); p = f'{AR}/{d}/fit{k - 1}/fit/tables/t_R.npy'
    assert st['status'] == 'DONE' and st['chi'] == p, (c, k, st['chi'], p)
    r = json.load(open(f'{RR}/{d}/result.json'))
    if k < 3: assert r['rounds'][k]['chi_k'] == p and r['rounds'][k]['chi_k_md5'] == st['chi_md5'], (c, k)
    else: assert r['chi_3']['path'] == p and r['chi_3']['md5'] == st['chi_md5'], (c, k)
    assert md5(p) == st['chi_md5'], f'{p} md5 differs from stage json'
    lp = f'{AR}/{d}/map{k}/l_part.npy'; assert st['round']['c1'] == lp, (st['round']['c1'], lp)
    assert md5(lp) == st['round']['c1_md5'], f'{lp} md5 differs from stage json'
    return p, lp, st

def run_under_sr1(script, argv):
    sys.path.insert(0, WT); import bond_split as BS
    assert md5(SR1) == SR1_MD5; BS.S2 = SR1; sys.argv = [script] + argv
    g = runpy.run_path(script, run_name='__main__'); return g

def grade(table, od, tag):
    assert sha(GRADE) == GRADE_SHA; run_under_sr1(GRADE, [od, f'{tag}={table}'])
    return json.load(open(f'{od}/{tag}.json'))

def main(task, RUN, DAT):
    od = f'{DAT}/{task}'; os.makedirs(od, exist_ok=True); out = f'{od}/task.json'; rec = dict(task=task, job=os.environ.get('SLURM_JOB_ID'), array=os.environ.get('SLURM_ARRAY_TASK_ID'), host=os.uname().nodename, sr1_md5=SR1_MD5)
    tmp = None
    if task == 'known0':      # base -> round_map -> T_1, N_out
        assert md5(CHI0) == CHI0_MD5; assert sha(RMAP) == RMAP_SHA
        run_under_sr1(RMAP, [CHI0, f'{od}/map'])
        rj = json.load(open(f'{od}/map/round_map.json')); assert rj['status'] == 'DONE'
        ref = np.load(f'{AR}/cycle6_store/map0/lA_next.npy', mmap_mode='r'); mine = np.load(f'{od}/map/lA_next.npy', mmap_mode='r')
        rec.update(chi=CHI0, chi_md5=CHI0_MD5, N=rj['N_out'], alpha=rj['alpha_out'], N_start=rj['N_start'], alpha_start=rj['alpha_start'], ref=KNOWN0_REF,
                   rel=abs(rj['N_out'] / KNOWN0_REF - 1), T_maxabs_diff_vs_cycle6_store_map0=float(np.abs(mine - ref).max()), T_md5=md5(f'{od}/map/lA_next.npy'), ref_T_md5=md5(f'{AR}/cycle6_store/map0/lA_next.npy'))
        rec['passed'] = bool(rec['rel'] < 1e-6); os.remove(f'{od}/map/lA_next.npy'); [os.remove(f'{od}/map/{f}') for f in os.listdir(f'{od}/map') if f.endswith('.npy')]
    elif task == 'known1':    # regrade arm C map1/lA_next
        T = f'{AR}/cycle6f_store/map1/lA_next.npy'; st = json.load(open(f'{RR}/cycle6f_store/stage1.json')); assert md5(T) == st['round']['T_md5']
        g = grade(T, od, task); rec.update(table=T, table_md5=st['round']['T_md5'], N=g['N'], alpha=g['alpha'], ref=KNOWN1_REF, rel=abs(g['N'] / KNOWN1_REF - 1), passed=bool(abs(g['N'] / KNOWN1_REF - 1) < 1e-6))
    elif task == 'broken':    # chi_1 of arm C permuted over representatives (fixed rng), through the same round_map
        chi1, _, _ = chain_chi('C', 1); a = np.load(chi1); perm = np.random.default_rng(20261129).permutation(len(a)); tmp = f'{od}/chi1_perm.npy'
        np.save(tmp, a[perm]); assert sha(RMAP) == RMAP_SHA; run_under_sr1(RMAP, [tmp, f'{od}/map'])
        rj = json.load(open(f'{od}/map/round_map.json')); assert rj['status'] == 'DONE'
        rec.update(chi=chi1, chi_md5=md5(chi1), rng='numpy default_rng(20261129).permutation', N_start_perm_chi=rj['N_start'], N=rj['N_out'], alpha=rj['alpha_out'], alpha_start=rj['alpha_start'],
                   threshold=KNOWN0_REF, passed=bool(rj['N_out'] > 0.5943e-6))
        os.remove(tmp); [os.remove(f'{od}/map/{f}') for f in os.listdir(f'{od}/map') if f.endswith('.npy')]
    elif task.startswith('full4_'):  # T_4 = existing map3/lA_next of the chain, regraded
        c = task[6:]; d = CHAINS[c]; T = f'{AR}/{d}/map3/lA_next.npy'; st = json.load(open(f'{RR}/{d}/stage3.json')); chi3, _, _ = chain_chi(c, 3); assert md5(T) == st['round']['T_md5']
        g = grade(T, od, task); rec.update(chain=c, chi_3=chi3, table=T, table_md5=st['round']['T_md5'], N=g['N'], alpha=g['alpha'], N_stage3_round_map=st['round']['N_T'], alpha_stage3=st['round']['alpha_T'],
                                         rel_vs_stage3=abs(g['N'] / st['round']['N_T'] - 1), stage3_job=st['job'])
    elif task.startswith('c1_'):
        if task == 'c1_base': chi, lp, k, c = CHI0, C10, 0, 'base'; assert md5(chi) == CHI0_MD5 and md5(lp) == C10_MD5
        else: _, c, k = task.split('_'); k = int(k); chi, lp, _ = chain_chi(c, k)
        tmp = f'{od}/Tc1.npy'; a = np.load(chi); b = np.load(lp); assert a.shape == b.shape and a.dtype == b.dtype == np.float64; np.save(tmp, a + b); del a, b
        g = grade(tmp, od, task); rec.update(chain=c, k=k, chi=chi, l_part=lp, N=g['N'], alpha=g['alpha'], N_alpha0=g['E_FN_site'], form='chi_k + c1_k (c1 only)')
        os.remove(tmp)
    else: fail(f'unknown task {task}')
    json.dump(rec, open(out, 'w'), indent=1, default=float); log(f'{task} N {rec["N"]:.7e} alpha {rec["alpha"]} {"passed" if rec.get("passed", True) else "FAILED"}')
    if not rec.get('passed', True): fail(f'{task} known/broken check failed: {rec}')
    print(f'VERDICT_EX1 TASK_DONE {task}', flush=True); os._exit(0)

def gate(RUN, DAT):
    R = {}; bad = []
    for t in TASKS:
        p = f'{DAT}/{t}/task.json'
        if os.path.exists(p): R[t] = json.load(open(p))
        else: bad.append(f'missing {t}')
    for t in ('known0', 'known1', 'broken'):
        if t in R and not R[t]['passed']: bad.append(f'{t} failed')
    rr = {c: json.load(open(f'{RR}/{d}/result.json')) for c, d in CHAINS.items()}
    full = {}; c1 = {}
    for c in CHAINS:
        rows = [(rr[c]['N_T_chain'][k], rr[c]['rounds'][k]['alpha_T_next']) for k in range(3)]
        full[c] = rows + ([(R[f'full4_{c}']['N'], R[f'full4_{c}']['alpha'])] if f'full4_{c}' in R else [None])
        c1[c] = [(R['c1_base']['N'], R['c1_base']['alpha']) if 'c1_base' in R else None] + [(R[f'c1_{c}_{k}']['N'], R[f'c1_{c}_{k}']['alpha']) if f'c1_{c}_{k}' in R else None for k in (1, 2, 3)]
    json.dump(dict(units='per site above E0, 1e-6 = 1e-6/site', sign=SR1, sign_md5=SR1_MD5, full_T1_to_T4=full, c1_only_T1_to_T4=c1, tasks=R, problems=bad,
                   note='T_1..T_3 full: result.json N_T_chain / alpha_T_next of each chain (round_map output search); T_4 full: regrade of map3/lA_next (consol_grade, same search); c1-only: consol_grade; alpha = the search\'s best evaluated point for both forms'),
              open(f'{RUN}/result.json', 'w'), indent=1, default=float)
    f = lambda x: '   --   ' if x is None else f'{x[0] * 1e6:.4f}({x[1]:g})'
    print('N in 1e-6/site (alpha): chain | T_1..T_4 full | T^c1_1..T^c1_4')
    for c in CHAINS: print(f'{c:5s} | ' + ' '.join(f(x) for x in full[c]) + ' | ' + ' '.join(f(x) for x in c1[c]))
    if 'known0' in R: print(f'known0 base->T_1 {R["known0"]["N"] * 1e6:.7f} (ref {KNOWN0_REF * 1e6:.7f}) rel {R["known0"]["rel"]:.1e}')
    if 'known1' in R: print(f'known1 regrade arm C map1 {R["known1"]["N"] * 1e6:.7f} (ref {KNOWN1_REF * 1e6:.7f}) rel {R["known1"]["rel"]:.1e}')
    if 'broken' in R: print(f'broken permuted chi_1 -> N {R["broken"]["N"] * 1e6:.7f} (must exceed 0.5943)')
    print(('VERDICT_EX1 GATE FAIL ' + '; '.join(bad)) if bad else 'VERDICT_EX1 GATE PASS: known cases and broken as required, 16 tasks present')
    sys.exit(1 if bad else 0)

if __name__ == '__main__':
    if sys.argv[1] == '--gate': gate(sys.argv[2], sys.argv[3])
    else: main(sys.argv[1], sys.argv[2], sys.argv[3])
