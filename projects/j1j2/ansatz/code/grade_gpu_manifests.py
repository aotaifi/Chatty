#!/usr/bin/env python3
"""grade_gpu_manifests.py RUNDIR : writes the manifests of the grade_gpu validation/timing job (known cases a-c) into RUNDIR/manifests. Paths only; nothing is computed."""
import os, sys, json
RUN = sys.argv[1]; os.makedirs(f'{RUN}/manifests', exist_ok=True); os.makedirs(f'{RUN}/results', exist_ok=True)
SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'; R = '/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6'; CHI0 = f'{SC}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'
T = f'{RUN}/tables'; SHUF = f'{RUN}/tables/S_R1_shuffled_seed1.npy'
def ent(tag, parts, N, alpha, mode, sign=None, rel=1e-8, out=None):
    e = dict(tag=f'{tag}_{mode}', out=f'{RUN}/results/{tag}_{mode}.json', parts=parts, mode=mode, known=dict(N=N, alpha=alpha, rel=rel))
    if sign: e['sign'] = sign
    return e
CASES = [   # tag, parts, recorded N, recorded alpha, source
    ('a_s0_c12', [CHI0, f'{SC}/c6_tol/s0/cols/c1_si.npy', f'{SC}/c6_tol/s0/cols/c2_si.npy'], 5.942835229354337e-07, -0.125334),      # cpu/result_prof_s0_c12.json
    ('b1_sh_c12', [CHI0, f'{R}/c6_ceff/data/ssh/cols/c1_si.npy', f'{R}/c6_ceff/data/ssh/cols/c2_si.npy'], 7.990231625972418e-07, -0.065612),
    ('b2_tol2_s0.03_seed2', [f'{T}/tol2_s0.03_seed2.npy'], 2.224598406404728e-05, -0.075585),
    ('b3_chi0', [CHI0], 9.455100396454302e-07, -0.121589),
    ('b4_chi3', [f'{SC}/cycle6_store/fit2/fit/tables/t_R.npy'], 7.745172644470067e-07, -0.049988),
    ('b5_ceff_real', [CHI0, f'{R}/c6_ceff/data/sreal/cols/c1_si.npy', f'{R}/c6_ceff/data/sreal/cols/c2_si.npy'], 0.0005878180690421786, -0.089374),
    ('b6_ceff_shuf', [CHI0, f'{R}/c6_ceff/data/sshuf/cols/c1_si.npy', f'{R}/c6_ceff/data/sshuf/cols/c2_si.npy'], 0.0004714044548904302, -0.1)]
def write(name, ents): json.dump(ents, open(f'{RUN}/manifests/{name}.json', 'w'), indent=1)
write('single_a', [ent('a_s0_c12', CASES[0][1], CASES[0][2], CASES[0][3], 'faithful')])
write('single_a_warm', [ent('a_s0_c12', CASES[0][1], CASES[0][2], CASES[0][3], 'warm')])
write('batch_faithful', [ent(t, p, N, a, 'faithful') for t, p, N, a in CASES])
write('batch_warm', [ent(t, p, N, a, 'warm') for t, p, N, a in CASES])
write('broken_sign', [dict(tag='c_shuffled_sign', out=f'{RUN}/results/c_shuffled_sign.json', parts=CASES[0][1], mode='warm', sign=SHUF, known=dict(N=CASES[0][2], alpha=CASES[0][3], rel=1e-8))])
