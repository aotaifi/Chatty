"""Builds the usable-round list for the copy-loss-law audit from res.jsonl (Born-weighted holdout, copy_loss_law_records.py) and dn*.jsonl (D-norm, copy_loss_law_dnorm.py).
Prints the verdict lines (registered: PASS |q_pred-q|<=0.15 on >=3 of 4 rounds with q>0.3; KILL Spearman(q_pred,q)<0.5)."""
import json, sys, numpy as np
from scipy.stats import spearmanr
W = sys.argv[1]
res = {}
for l in open(f'{W}/res.jsonl'):
    j = json.loads(l); res[j['name']] = j
res['r0_shared'] = json.loads(open(f'{W}/r0.json').read())
dn = {}
for f in ('dn1.jsonl', 'dn2.jsonl'):
    try:
        for l in open(f'{W}/{f}'):
            j = json.loads(l); dn[j['name']] = j
    except FileNotFoundError: pass
N = lambda x: x * 1e6
# N(chi_k) 1e-6/site (round_map N_start / N_out on disk), q_k = (N_k - N_k+1)/(N_k - N_T)
q = lambda a, b, t: (a - b) / (a - t)
rows = []   # name, label, kind, q, eps2_primary
def add(name, label, kind, qv, eps2, note=''): rows.append(dict(name=name, label=label, kind=kind, q=qv, eps2=eps2, qpred=1 - eps2 if eps2 is not None else None, note=note))
H = lambda n: res[n]['hold']['eps2']
add('C2_r0', 'C2/c6k shared round 0', 'NN-Born', q(0.9455100, 0.6886197, 0.5942835), H('r0_shared'))
add('s2_r0', 'C2 seed2 round 0', 'NN-Born', q(0.9455100, 0.6951340, 0.5942835), H('s2_r0'))
add('s0_r1', 'C2 s1 round 1', 'NN-Born', q(0.6886197, 0.7324971, 0.5132481), H('s0_r1'))
add('s0_r2', 'C2 s1 round 2', 'NN-Born', q(0.7324971, 0.7697647, 0.5722290), H('s0_r2'))
add('s2_r1', 'C2 s2 round 1', 'NN-Born', q(0.6951340, 0.7447824, 0.5178303), H('s2_r1'))
add('s2_r2', 'C2 s2 round 2', 'NN-Born', q(0.7447824, 0.7641375, 0.5809259), H('s2_r2'))
add('all_s0_r1', 'c6k all s0 round 1', 'NN-Born', q(0.6886197, 0.5205830, 0.5132481), H('all_s0_r1'))
add('all_s0_r2', 'c6k all s0 round 2', 'NN-Born', q(0.5205830, 0.4478582, 0.4271326), H('all_s0_r2'))
add('all_s1_r1', 'c6k all s1 round 1', 'NN-Born', q(0.6886197, 0.5300052, 0.5132481), H('all_s1_r1'))
add('all_s1_r2', 'c6k all s1 round 2', 'NN-Born', q(0.5300052, 0.4590573, 0.4336856), H('all_s1_r2'))
add('m1_s0_r2', 'c6k m=1 s0 round 2', 'NN-Born', q(0.5205830, 0.5930759, 0.4271326), H('m1_s0_r2'))
add('m1_s1_r2', 'c6k m=1 s1 round 2', 'NN-Born', q(0.5300052, 0.5996340, 0.4336856), H('m1_s1_r2'))
# cubic D-norm: eps_step^2 = eps2_cv * D_UU / D_s
def cub(name, label, qv, e2cv, duu, dsname):
    if dsname in dn: add(name, label, 'cubic-Dnorm', qv, e2cv * duu / dn[dsname]['D_s'])
Ds2 = 'B_r2'
cub('S51_L1', 'S51 round 2 cubic L1', q(4.444332, 3.843116, 2.566723), 0.2726420387686339, 0.0027844712248186448, Ds2)
cub('S51_L2', 'S51 round 2 cubic L2', q(4.444332, 3.334007, 2.566723), 0.1806022394672828, 0.0027844712248186448, Ds2)
cub('S51_L2p', 'S51 round 2 cubic L2+', q(4.444332, 3.042053, 2.566723), 0.12664913913097203, 0.0027844712248186448, Ds2)
cub('B_r2', 'S58 arm B round 2', q(4.444332, 2.775981, 2.566723), 0.0036477914105763494, 0.0027844712248186448, 'B_r2')
cub('B_r3', 'S58 arm B round 3', q(2.775981, 2.432225, 2.039381), 0.03866159695152877, 0.003379077568900857, 'B_r3')
cub('R_r3', 'S58 arm R round 3', q(2.775981, 2.209011, 2.039381), 0.015303236828647189, 0.003379077568900857, 'B_r3')
cub('B_r4', 'S58 arm B round 4', q(2.432225, 2.237874, 1.811067), 0.03825631131104068, 0.003595773494385843, 'B_r4')
# ratnet round 1 (loss ratio on file; step-0 net output = 0 by ratnet_lib.py:15)
add('S58_r1', 'S58 ratnet lin_s1 round 1', 'ratnet-ratio', 0.8956, 1.884849826592709e-4 / 1.1427920841747973e-2, 'L_ho(55000)/L_ho(0)')
print(json.dumps(rows, indent=0))
def summarize(sub, tag):
    qs = np.array([r['q'] for r in sub]); qp = np.array([r['qpred'] for r in sub])
    rho = spearmanr(qp, qs)[0] if len(sub) > 2 else float('nan')
    big = [r for r in sub if r['q'] > 0.3]; ok = [r for r in big if abs(r['qpred'] - r['q']) <= 0.15]
    print(f'{tag}: n={len(sub)} spearman={rho:.3f} | q>0.3: {len(big)} rounds, within 0.15: {len(ok)} ({[r["name"] for r in ok]})')
summarize(rows, 'ALL usable')
for k in ('NN-Born', 'cubic-Dnorm'): summarize([r for r in rows if r['kind'] == k], k)
summarize([r for r in rows if r['kind'] != 'ratnet-ratio'], 'ALL minus ratnet')
