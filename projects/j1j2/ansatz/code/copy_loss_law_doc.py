"""Writes the audit markdown. Usage: copy_loss_law_doc.py <scratch dir with res.jsonl r0.json dn1.jsonl dn2.jsonl> <out.md>"""
import json, sys, numpy as np
from scipy.stats import spearmanr
W, OUT = sys.argv[1:3]
res = {json.loads(l)['name']: json.loads(l) for l in open(f'{W}/res.jsonl')}; res['r0_shared'] = json.loads(open(f'{W}/r0.json').read())
dn = {}
for f in ('dn1.jsonl', 'dn2.jsonl'):
    try: dn.update({json.loads(l)['name']: json.loads(l) for l in open(f'{W}/{f}')})
    except FileNotFoundError: pass
q = lambda a, b, t: (a - b) / (a - t)
# NN rows: name, label, chain, round, (Nk, Nk1, NT), nn.json source dir, on-file val, eps2_direct, D_UU_fit, step-key for D(s)
M = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
NN = [
 ('r0_shared', 'C2 fit (shared by c6k all/m1 s0,s1 and C2 s1)', 0, (0.9455100, 0.6886197, 0.5942835), 'c6_c2/C2/fit/nn.json', 1.2825289646604625e-06, 0.030920001579831036, 0.005131167780270783, 'r0_s2sign'),
 ('s2_r0', 'C2 seed 2 (cycle6c2s2_store)', 0, (0.9455100, 0.6951340, 0.5942835), 'cycle6c2s2_store/fit0/fit/nn.json', 1.3788344562674624e-06, 0.03162661055326211, 0.005131167780270783, 'r0_s2sign'),
 ('s0_r1', 'C2 seed 1 (cycle6c2_store)', 1, (0.6886197, 0.7324971, 0.5132481), 'cycle6c2_store/fit1/fit/nn.json', 2.5886554830036557e-06, 0.03547455861696081, 0.004888957837836194, 's0_r1'),
 ('s0_r2', 'C2 seed 1', 2, (0.7324971, 0.7697647, 0.5722290), 'cycle6c2_store/fit2/fit/nn.json', 2.588115046642695e-06, 0.021953024593230886, 0.004916997297415847, 's0_r2'),
 ('s2_r1', 'C2 seed 2', 1, (0.6951340, 0.7447824, 0.5178303), 'cycle6c2s2_store/fit1/fit/nn.json', 2.7084169070577835e-06, 0.0362645603261464, 0.004870391291111194, 's2_r1'),
 ('s2_r2', 'C2 seed 2', 2, (0.7447824, 0.7641375, 0.5809259), 'cycle6c2s2_store/fit2/fit/nn.json', 2.5309324874824047e-06, 0.019456986756990778, 0.0048988509284589865, 's2_r2'),
 ('all_s0_r1', 'c6k all s0 (= m=1 s0 round 1)', 1, (0.6886197, 0.5205830, 0.5132481), 'c6_carry/CARRY/fit/nn.json', 2.936220059385193e-07, 0.012304259073983241, 0.004888957837836194, 's0_r1'),
 ('all_s0_r2', 'c6k all s0', 2, (0.5205830, 0.4478582, 0.4271326), 'c6k_all_s0/fit2/fit/nn.json', 2.0309285974465562e-07, 0.006923602019588346, 0.005101897260596705, 'all_s0_r2'),
 ('all_s1_r1', 'c6k all s1 (= m=1 s1 round 1)', 1, (0.6886197, 0.5300052, 0.5132481), 'c6k_all_s1/fit1/fit/nn.json', 3.596704200920538e-07, 0.012842977456233156, 0.004888957837836194, 's0_r1'),
 ('all_s1_r2', 'c6k all s1', 2, (0.5300052, 0.4590573, 0.4336856), 'c6k_all_s1/fit2/fit/nn.json', 2.068623704962314e-07, 0.007547124261039559, 0.005076997339097201, 'all_s1_r2'),
 ('m1_s0_r2', 'c6k m=1 s0', 2, (0.5205830, 0.5930759, 0.4271326), 'c6k_m1_s0/fit2/fit/nn.json', 2.04003841711306e-06, 0.028323766894042143, 0.005101897260596705, 'all_s0_r2'),
 ('m1_s1_r2', 'c6k m=1 s1', 2, (0.5300052, 0.5996340, 0.4336856), 'c6k_m1_s1/fit2/fit/nn.json', 2.1359254256673353e-06, 0.029754960391144378, 0.005076997339097201, 'all_s1_r2'),
]
rows = []
for nm, lab, k, (a, b, t), src, val, e2d, duu, dk in NN:
    h = res[nm]['hold']; qq = q(a, b, t)
    r = dict(name=nm, kind='NN', lab=lab, k=k, q=qq, errrms=h['Ve'] ** .5, steprms=h['Vs'] ** .5, eps2=h['eps2'], val=val, src=src, Ve=h['Ve'])
    r['qpred'] = 1 - r['eps2']
    if dk in dn:
        r['eps2D'] = e2d * duu / dn[dk]['D_s']; r['qpredD'] = 1 - r['eps2D']; r['DUcheck'] = (dn[dk]['D_U'], duu)
    rows.append(r)
CUB = [  # name, label, round, q args, eps2_cv, D_UU, D(s) key, src
 ('S51_L1', 'S51 cubic L1 (round 2, chi_1 = ratnet lin_s1)', 2, (4.444332, 3.843116, 2.566723), 0.2726420387686339, 0.0027844712248186448, 'B_r2'),
 ('S51_L2', 'S51 cubic L2', 2, (4.444332, 3.334007, 2.566723), 0.1806022394672828, 0.0027844712248186448, 'B_r2'),
 ('S51_L2p', 'S51 cubic L2+ (exact r_1*)', 2, (4.444332, 3.042053, 2.566723), 0.12664913913097203, 0.0027844712248186448, 'B_r2'),
 ('B_r2', 'S58 arm B, round 2 (ref2hop/B/r2fit)', 2, (4.444332, 2.775981, 2.566723), 0.0036477914105763494, 0.0027844712248186448, 'B_r2'),
 ('B_r3', 'S58 arm B, round 3 (B/r3fit)', 3, (2.775981, 2.432225, 2.039381), 0.03866159695152877, 0.003379077568900857, 'B_r3'),
 ('R_r3', 'S58 arm R, round 3 (R/r3fit)', 3, (2.775981, 2.209011, 2.039381), 0.015303236828647189, 0.003379077568900857, 'B_r3'),
 ('B_r4', 'S58 arm B, round 4 (B4/r4fit)', 4, (2.432225, 2.237874, 1.811067), 0.03825631131104068, 0.003595773494385843, 'B_r4'),
]
for nm, lab, k, qa, e2, duu, dk in CUB:
    if dk not in dn: continue
    d = dn[dk]; r = dict(name=nm, kind='cubic', lab=lab, k=k, q=q(*qa), eps2cv=e2, DUU=duu, Ds=d['D_s'], DUcheck=(d['D_U'], duu)); r['eps2'] = e2 * duu / d['D_s']; r['qpred'] = 1 - r['eps2']; rows.append(r)
rows.append(dict(name='S58_r1', kind='ratnet', lab='S58 ratnet lin_s1, round 1', k=1, q=0.8956, eps2=1.884849826592709e-4 / 1.1427920841747973e-2, qpred=1 - 1.884849826592709e-4 / 1.1427920841747973e-2))
def summ(sub):
    qs = np.array([r['q'] for r in sub]); qp = np.array([r['qpred'] for r in sub]); rho = spearmanr(qp, qs)[0]
    big = [r for r in sub if r['q'] > 0.3]; ok = [r for r in big if abs(r['qpred'] - r['q']) <= 0.15]
    return len(sub), rho, len(big), len(ok), [r['name'] for r in big if r not in ok]
out = []
P = out.append
n, rho, nb, nok, bad = summ(rows)
P(f'ALL_USABLE n={n} spearman={rho:.3f} q>0.3 rounds={nb} within0.15={nok} misses={bad}')
for kind in ('NN', 'cubic'):
    s = summ([r for r in rows if r['kind'] == kind]); P(f'{kind}: n={s[0]} spearman={s[1]:.3f} q>0.3={s[2]} within={s[3]} misses={s[4]}')
nd = [r for r in rows if 'qpredD' in r]
if nd:
    qs = [r['q'] for r in nd]; qp = [r['qpredD'] for r in nd]; P(f'NN rounds with D-norm sensitivity (eps2_direct all rows x D_UU/D(s)): n={len(nd)} spearman={spearmanr(qp, qs)[0]:.3f}')
for r in rows:
    P(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k not in ('src',)}))
open(OUT, 'w').write('\n'.join(out))
print('\n'.join(out))

# ---------------------------------------------------------------- markdown
SP = 'projects/j1j2/STORAGE_PROBLEM.md'
SRC = {
 'r0_shared': 'cycle6f_store/map0 (T_1, p_out), c6_c2/C2/fit/{nn.json,tables/t_R.npy}; SP l.2394 (C2 RESULT), l.2415; S114 q_0 in SP l.2736',
 's2_r0': 'cycle6c2s2_store/fit0/fit/nn.json; SP l.2503 (seed 2)',
 's0_r1': 'cycle6c2_store/{fit1/fit/nn.json,map1}; SP l.2415 (ARM C2, RESULT); RE l.311',
 's0_r2': 'cycle6c2_store/{fit2/fit/nn.json,map2}; SP l.2415',
 's2_r1': 'cycle6c2s2_store/{fit1/fit/nn.json,map1}; SP l.2503',
 's2_r2': 'cycle6c2s2_store/{fit2/fit/nn.json,map2}; SP l.2503',
 'all_s0_r1': 'c6_carry/CARRY/fit/nn.json (= c6k_all_s0/fit1, c6k_m1_s0/fit1), cycle6c2_store/map1; SP l.2736; RE l.472',
 'all_s0_r2': 'c6k_all_s0/{fit2/fit/nn.json,map2}; SP l.2736',
 'all_s1_r1': 'c6k_all_s1/fit1/fit/nn.json (= c6k_m1_s1/fit1), cycle6c2_store/map1; SP l.2736',
 'all_s1_r2': 'c6k_all_s1/{fit2/fit/nn.json,map2}; SP l.2736',
 'm1_s0_r2': 'c6k_m1_s0/fit2/fit/nn.json, c6k_all_s0/map2; SP l.2736',
 'm1_s1_r2': 'c6k_m1_s1/fit2/fit/nn.json, c6k_all_s1/map2; SP l.2736',
}
L = []; A = L.append
A('# Copy loss law q_pred = 1 - eps^2 against the stored 6x6 rounds (existing data only, 2026-12-07)\n')
A('Step: FN-lead brief 2026-12-07, existing files only (no jobs, no training). Nothing committed. Code (read-only, in git tree, uncommitted): ansatz/code/copy_loss_law_{records,dnorm,doc}.py. ' 
  'SP = STORAGE_PROBLEM.md, RE = docs/theory/2026-11-26_resting_energy.md. All run paths are under /scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ unless stated.\n')
A('## Verdict (registered lines applied literally)\n')
n, rho, nb, nok, bad = summ(rows)
sN = summ([r for r in rows if r['kind'] == 'NN']); sC = summ([r for r in rows if r['kind'] == 'cubic'])
A(f'- Usable rounds: {n} (12 amplitude-network rounds with Born-weighted held-out loss, 7 cubic-fit rounds with D-norm cross-validated error, 1 ratnet round). Not usable: C9 (5 rounds), S58 arm R rounds 4 and 5 (reasons in the section below).')
A(f'- KILL line (Spearman rank correlation of q_pred vs q_k < 0.5): rank correlation {rho:.3f} on all {n} usable rounds, so KILL does NOT fire. Sub-sets: amplitude networks {sN[1]:.3f} (n={sN[0]}), cubic fits {sC[1]:.3f} (n={sC[0]}).')
A(f'- PASS line (|q_pred - q_k| <= 0.15 on at least 3 of 4 rounds with q_k > 0.3): {nb} usable rounds have q_k > 0.3 (the line names 4); {nok} of {nb} are within 0.15 ({100*nok/nb:.0f}%, above the 75% that 3 of 4 means). Misses: {", ".join(bad)}. Read as a count (>= 3) it is trivially met; read as a fraction (>= 75%) it is met. VERDICT: PASS on the fraction reading and on the count reading, KILL not fired.')
A('- Not independent: the three S51 learners and arm B round 2 are four fits of one round (same step); arm B and arm R round 3 share one step; c6k round 0 and round-1 fits are shared by the m=1 arms. The 20 rows come from 11 distinct (start, target) steps.')
ndb = [r for r in nd if r['q'] > 0.3]; ndok = [r for r in ndb if abs(r['qpredD'] - r['q']) <= 0.15]
A(f"- Weights matter for the absolute line, not for the ranking (sensitivity, same data): for the {len(nd)} amplitude-network rounds, q_pred from the D-norm ratio (on-file eps2_direct, all rows not held out, times D_UU/D(s), D(s) formed by me) has Spearman {spearmanr([r['qpredD'] for r in nd],[r['q'] for r in nd])[0]:.3f} with q_k, but only {len(ndok)} of {len(ndb)} rounds with q_k > 0.3 within 0.15 (c6k 'all' rounds: q_pred 0.40-0.53 against 0.74-0.96, an underestimate of 0.2-0.5). So the PASS line holds under the Born-weighted held-out error and fails under the D-norm all-rows error for the same networks; the KILL line is not fired under either. The verdict above uses each round's own held-out quantity with its own weights, as briefed.")
A('')
A('## What each quantity is\n')
A('- q_k: kept share of the exact round\'s gain, q_k = (N(chi_k) - N(chi_{k+1})) / (N(chi_k) - N(T_{k+1})), N = FN grade (sign S_R1 for the c6 chains, s2 for S51/S58), chi_{k+1} the copy, T_{k+1} the exact round from chi_k. Same in every chain here. N values from round_map.json (N_start of the next map = N(copy), N_out = N(T)) and from the records; the records print q_k for S114 (0.731/0.958/0.778 ...), S51 (0.320/0.591/0.747), S58 (0.77/0.51/0.04), C9 (c = loss ratio, not q); the other q_k are derived by me from the stored N values with this formula and marked.')
A('- Amplitude-network rounds (C2/c6k): on file is `final_val_loss` in nn.json and the fit.log line "FINAL weighted loss ... val": mean squared error of ln|chi_{k+1}| - ln|T_{k+1}| over a random 10% holdout of the representatives (rng 2), weights w = n * p_out^2 (n orbit size, p_out the Born amplitude of the exact round T_{k+1}, sum w = 1). It is a squared log-amplitude error, not an rms. I recomputed it from the stored tables and it reproduces the file to 1e-15 relative for all 12 fits (known case). The step on file: none (nn.json holds only D_UU, the D-norm of U = ln T - ln B for the base B, which is not the step after round 0). Step rms formed by me from the stored tables: s = ln T_{k+1} - ln chi_k, same holdout, same weights, uncentred (centred gives the same to 3 digits). eps_k^2 = V_err / V_step.')
A('- Cubic fits (S51, S58): on file is eps2_cv in fit.json, the cross-validated D-norm error of the fit, eps2_cv = D(f - U)/D(U) with D(v) = sum over blocked bonds w (v_x - v_y)^2, w = n 0.5 HW p_x p_y (dnorm_lib.py), U = ln T - ln B the cumulative target from the base B (A_0), NOT the step. Step D-norm formed by me from the stored tables with dnorm_lib\'s own bond set: D(s), s = ln T - ln chi_k; check: my D(U) reproduces the fit\'s D_UU on file to 1e-15 for every row. eps_k^2 = eps2_cv * D_UU / D(s).')
A('- ratnet round 1: on file is the held-out loss L_ho of lin_s1 (cx_t1s.json fit.curve): 1.1428e-2 at step 0, 1.885e-4 at step 55000 (a sampled bond-ratio loss on a 4096-row held-out batch; same weights both times). ratnet_lib.py:15 initialises the output layer to 0 (r = 0 at step 0), so L_ho(0) is the loss of the unfitted copy = the step in that loss; eps^2 = L_ho(55000)/L_ho(0) (one held-out evaluation; the last three evaluations 1.97e-4, 2.12e-4, 1.88e-4 scatter by 5%). Assumes the loss is quadratic in the error (not checked).')
A('')
A('## Table 1: amplitude-network rounds (weights: n p_out^2, held-out 10%; err rms = sqrt(val loss on file))\n')
A('| chain | round | q_k | held-out err rms (on file: val loss) | step rms (formed from tables) | eps^2 | q_pred | abs diff | D-norm sensitivity: eps^2 / q_pred (eps2_direct, all rows) | source |')
A('|---|---|---|---|---|---|---|---|---|---|')
for r in rows:
    if r['kind'] != 'NN': continue
    ds = f"{r['eps2D']:.3f} / {r['qpredD']:.3f}" if 'eps2D' in r else 'D(s) not run'
    A(f"| {r['lab']} | {r['k']} | {r['q']:.3f} | {r['errrms']:.3e} ({r['val']:.4e}) | {r['steprms']:.3e} | {r['eps2']:.4f} | {r['qpred']:.3f} | {abs(r['qpred']-r['q']):.3f} | {ds} | {SRC[r['name']]} |")
A('')
A('## Table 2: cubic-fit and ratnet rounds (weights: D-norm bond weights / the learner\'s own loss)\n')
A('| round | q_k | held-out error on file | step norm (formed) | eps^2 | q_pred | abs diff | source |')
A('|---|---|---|---|---|---|---|---|')
srcc = {'S51_L1': 'SP l.1039; round2/moments/{fit,grade}.json; chi_1 ratnet/lin_s1/la_table.npy, T_2 round2/teacher/lA_next.npy, p rangelimit_6x6/rounds23/p_2.npy',
        'S51_L2': 'same', 'S51_L2p': 'same', 'B_r2': 'SP l.1173; ref2hop/B/r2fit/{fit,grade}.json; grade log q2 = 0.8886',
        'B_r3': 'SP l.1173; ref2hop/B/r3fit, B/map3', 'R_r3': 'SP l.1173/1179; ref2hop/R/r3fit/{fit,grade}.json (step from B/map3, B/r2fit)', 'B_r4': 'SP l.1173; ref2hop/B4/r4fit, B4/map4'}
for r in rows:
    if r['kind'] == 'cubic':
        A(f"| {r['lab']} | {r['q']:.3f} | eps2_cv {r['eps2cv']:.4f} (D-norm, cross-validated, vs cumulative U; D_UU {r['DUU']:.4e}) | D(s) {r['Ds']:.4e} | {r['eps2']:.4f} | {r['qpred']:.3f} | {abs(r['qpred']-r['q']):.3f} | {srcc[r['name']]} |")
    if r['kind'] == 'ratnet':
        A(f"| {r['lab']} | {r['q']:.3f} (retention_N, grade.log) | L_ho 1.885e-4 (bond-ratio loss, held-out batch) | L_ho(0) 1.1428e-2 | {r['eps2']:.4f} | {r['qpred']:.3f} | {abs(r['qpred']-r['q']):.3f} | ratnet/lin_s1/cx_t1s.json fit.curve; SP l.1039 context (lin_s1 0.894/0.8956) |")
A('')
A('Controls (broken versions, left out of the correlation): S51 shuffled L2+ eps2_cv 1.0010, q_2 -4.01 (grade.json); S51 shuffled L1 eps2_cv 1.0005 (no grade); S58 Rs round 3 (l\' shuffled) eps2_cv 0.0386, N 2.4318e-6 = arm B, q = 0.467 (same step as arm B round 3, so eps^2 0.4609, q_pred 0.539).')
A('')
A('## Rounds with an exact grade where eps_k^2 cannot be formed, and why (not filled in)\n')
A('- S58 arm R round 4 (q 0.51) and round 5 (q 0.04): eps2_cv is on file (0.014610 and 0.024309, D_UU 0.003611 and 0.003940, ref2hop/R/r4fit/fit.json, R5/r5fit/fit.json) but both are relative to the cumulative U, and the step needs chi_3^R, chi_4^R and T_4^R, T_5^R: R/r3fit/tables, R/r4fit/tables, R/map4/lA_next.npy, R5/map5/lA_next.npy were deleted on 2026-12-01 (README_DELETED_20261201b.txt in each). These are the two rounds where the law is most at risk (q falls to 0.04); the SP record itself (l.1183 DIAGNOSIS) says the D-norm residual stayed 4.7e-5/4.9e-5/8.7e-5 while the grade collapsed.')
A('- C9 (O2b, compress6, 5 rounds, q_k = 1 - tax/gain from cx_o2b.json: 0.614, 0.353, 0.222, 0.0025, 0.123; E_FN 2.369e-5 -> 1.412e-5 -> 1.088e-5 -> 9.262e-6 -> 9.247e-6 -> 8.423e-6; runs/compress6/runs/o2b_17431886/cx_o2b.json, progress.txt, delta_today.md l.46-48). On file per round: rms_heldout by probability decade of the error ln a_copy - ln phi* (count-weighted within each decade, e.g. -11: 0.0486, 0.0545, 0.0533, 0.0587, 0.0548) and bond_error_total (0.0522, 0.0560, 0.0549, 0.0600, 0.0566; Born-like bond weights, all rows, not held out). No step rms is on file, and the step tables (round_k/target_la.npy, la_table.npy) are deleted (README_DELETED_20261201b.txt). The nearest thing, rms_T0, is the error again with |phi*|^2 weights, not the step. eps_k^2 not formed.')
A('- S109 and S114 rounds 3 (chi_3 -> chi_4): not run (no fit exists; map3 only).')
A('')
A('## Reading, with what it does and does not show\n')
neg = [r for r in rows if r['q'] < 0]; over = [r for r in rows if r['qpred'] > r['q']]
A(f"- Rounds with q_k < 0 (the copy makes the chain worse): {len(neg)} rounds, eps^2 from {min(r['eps2'] for r in neg):.2f} to {max(r['eps2'] for r in neg):.2f}, q_pred < 0 in {sum(r['qpred']<0 for r in neg)} of them, q_pred - q_k from {min(r['qpred']-r['q'] for r in neg):+.2f} to {max(r['qpred']-r['q'] for r in neg):+.2f}. The rank correlation is partly carried by this two-cluster structure (eps^2 ~ 1-2 against eps^2 ~ 0.2-0.5). Within the q_k > 0.3 rounds alone it is shown next.")
pos = [r for r in rows if r['q'] > 0.3]
STEP = {'r0_shared':'a','s2_r0':'a','s0_r1':'b','all_s0_r1':'b','all_s1_r1':'b','s0_r2':'c','s2_r1':'d','s2_r2':'e','all_s0_r2':'f','m1_s0_r2':'f','all_s1_r2':'g','m1_s1_r2':'g','S51_L1':'h','S51_L2':'h','S51_L2p':'h','B_r2':'h','B_r3':'i','R_r3':'i','B_r4':'j','S58_r1':'k'}
seen = set(); one = []
for r in rows:
    if STEP[r['name']] not in seen: seen.add(STEP[r['name']]); one.append(r)
A(f'- One fit per distinct step (first listed, n={len(one)}): Spearman {spearmanr([r["qpred"] for r in one],[r["q"] for r in one])[0]:.3f}.')
A(f'- Spearman within q_k > 0.3 only (n={len(pos)}): {spearmanr([r["qpred"] for r in pos],[r["q"] for r in pos])[0]:.3f}.')
A('- Systematic misses: round 0 of the C2 fit (q_0 0.731, 0.713; eps^2 0.0055, 0.0059, q_pred 0.995): the step there is the whole first round from the base (step rms 1.5e-2 against 1.0e-3 to 1.5e-3 for every later round), dominated by a smooth part the net copies well while the FN loss is not; and S58 arm B round 4 (q 0.313, q_pred 0.047). q_pred exceeds q_k in ' + f'{len(over)} of {len(rows)}' + ' rounds, as the RE l.890 bound says it may (it is an upper bound only for errors no rougher than the step).')
A('- Weights: the NN rounds were fitted and held out under n p_out^2, so that is the matched pair (Table 1, left); the D-norm column uses on-file all-row D-norm errors and is a sensitivity only. I did not choose between them after seeing the result; the verdict uses the briefed rule (held-out, same weights) and says what the other weighting does.')
open(OUT.replace('.txt', '') + '.md', 'w').write('\n'.join(L)) if False else None
open('/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/docs/audits/2026-12-07_copy_loss_law_6x6_records.md', 'w').write('\n'.join(L) + '\n')
