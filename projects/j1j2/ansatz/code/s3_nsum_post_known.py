#!/usr/bin/env python3
"""s3_nsum_post_known.py RUNDIR: known case of s3_nsum_post.py on the 8x8 1024-row case of s3_nsum_known8.py (RUNDIR = /project/theorie/a/A.Otaifi/runs/j1j2/r8x8_nsum_known, job 18516818).
True: s3_nsum_post on out/c_new_lanczos (s3_targets --sign lanczos) writes diag, sgn_psi, s_flip, target_{lanczos,nsum_on,nsum_off} byte-identical to out/c_new_nsum (s3_targets --sign nsum,
same rows, same code commit) and the same summary.json 'nsum' block (except sec_post) and consts_k keys.  BROKEN: consts_k alpha x 1.01 must change the three targets (s_flip unchanged).
Last line 'S3_NSUM_POST_KNOWN PASS' or '... FAIL'."""
import os, sys, json, subprocess, hashlib, time
import numpy as np
RUN = os.path.abspath(sys.argv[1]); CODE = os.path.dirname(os.path.abspath(__file__)); OUT = f'{RUN}/out_post'; os.makedirs(OUT, exist_ok=True)
POOL = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_s3_known4/mirror/stage1/targets'; WTS = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_s3_known4/mirror/stage1/fit_lin_s1/weights.npz'
PAR = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_s3_known4/mirror/inputs/params_00100.npz'; CON = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/inputs/consts.json'
LAN = f'{RUN}/out/c_new_lanczos'; NS = f'{RUN}/out/c_new_nsum'
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); T0 = time.time()
ck = json.load(open(CON)); ckb = dict(ck); ckb['alpha'] = ck['alpha'] * 1.01; json.dump(ckb, open(f'{OUT}/consts_k_alpha_x1.01.json', 'w'))
def post(name, ckp):
    od = f'{OUT}/{name}'; cmd = [sys.executable, f'{CODE}/s3_nsum_post.py', LAN, '--out', od, '--params', PAR, '--consts', CON, '--consts_k', ckp, '--weights', WTS, '--pool', POOL, '--limit', '1024']
    p = subprocess.run(cmd, capture_output=True, text=True); open(f'{od}.log', 'w').write(p.stdout + '\n---stderr---\n' + p.stderr)
    print(f'{name}: rc {p.returncode} ' + ' | '.join(l for l in p.stdout.splitlines() if 'DONE' in l or 'COST' in l or 'FAIL' in l), flush=True); assert p.returncode == 0, name; return od
FILES = ('diag.npy', 'sgn_psi.npy', 's_flip.npy', 'target_lanczos.npy', 'target_nsum_on.npy', 'target_nsum_off.npy')
t = post('true', CON); b = post('broken_alpha_x1.01', f'{OUT}/consts_k_alpha_x1.01.json')
eq = {f: md5(f'{t}/{f}') == md5(f'{NS}/{f}') for f in FILES}; eqb = {f: md5(f'{b}/{f}') == md5(f'{NS}/{f}') for f in FILES}
sp, sn = json.load(open(f'{t}/summary.json')), json.load(open(f'{NS}/summary.json'))
strip = lambda d: {k: v for k, v in d.items() if k != 'sec_post'}
nsum_eq = strip(sp['nsum']) == strip(sn['nsum']); ck_eq = all(sp[k] == sn[k] for k in ('alpha_k', 'E_k', 'born_w_u_neg', 'step_share_u_neg', 'n_rows_u_neg'))
res = dict(files_equal=eq, nsum_block_equal=nsum_eq, consts_k_keys_equal=ck_eq, broken_files_equal=eqb, n_flip=sn['nsum']['n_flip'], post=sp['nsum_post'], wall_s=time.time() - T0)
ok_t = all(eq.values()) and nsum_eq and ck_eq
ok_b = (not eqb['target_lanczos.npy']) and (not eqb['target_nsum_on.npy']) and (not eqb['target_nsum_off.npy']) and eqb['s_flip.npy']
res['pass'] = bool(ok_t); res['broken_fails'] = bool(ok_b); json.dump(res, open(f'{OUT}/known_post.json', 'w'), indent=1, default=float)
print(f'KNOWN_POST true files equal {eq} nsum block equal {nsum_eq} consts_k keys equal {ck_eq}; broken alpha x1.01 files equal {eqb}; n_flip on these rows {res["n_flip"]}; '
      f'max|ReLnB-lnBre| {sp["nsum_post"]["max_abs_ReLnB_minus_lnBre"]:.2e}', flush=True)
print(f'S3_NSUM_POST_KNOWN {"PASS" if ok_t and ok_b else "FAIL"} wall_s {time.time() - T0:.0f}', flush=True)
