#!/usr/bin/env python3
"""s3_nsum_known8.py RUNDIR: 8x8 known cases of s3_targets --sign nsum (STORAGE 'POOR-START STORED LOOP' AMENDMENT 6).  Needs RUNDIR/code_old (s3_lib.py, s3_targets.py at the commit
before the nsum option, rest identical), RUNDIR/code (new), and the env of the s3 launchers.  Driver only: every number comes from s3_targets runs as production calls it.
(c) 1024 pool rows (M1 stage-1 pool words, B_0 = rb8_prod params_00100 + r8x8_poor consts), d = 0 (zero-output theta through the net): the new code with --sign lanczos (default)
    writes every .npy bit-for-bit as the old code (bytes compared) and the same summary.json apart from the timing fields.  BROKEN: d = 1e-3 (const theta) must differ in EL.npy.
    Also --sign nsum on the same rows: common columns identical, target_lanczos == step_k(EL) bitwise, target_nsum_on = s_flip|u|-1, s_flip = -1 iff EL > diag, the NSUM line printed;
    COST lines of old / lanczos / nsum give s per 1000 rows.
(d) closure of the 8x8 neighbour lookup: pool = 4 centre rows + all their one-swap neighbours; for the centre rows sum_b HW_b psi(y_b)/psi(x) from the pool's own values (pair_terms_words)
    must equal E_L - H_xx; BROKEN: ln|psi| without the ln|B_0| column (lnpsi_rel only) must fail.
Last line 'S3_NSUM_KNOWN8 PASS' or 'S3_NSUM_KNOWN8 FAIL ...'."""
import os, sys, json, subprocess, hashlib, time
import numpy as np
RUN = os.path.abspath(sys.argv[1]); NEW = f'{RUN}/code'; OLD = f'{RUN}/code_old'; OUT = f'{RUN}/out'; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, NEW); import s3_lib as L
POOL = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_s3_known4/mirror/stage1/targets'; WTS = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_s3_known4/mirror/stage1/fit_lin_s1/weights.npz'
PAR = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_s3_known4/mirror/inputs/params_00100.npz'; CON = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/inputs/consts.json'
PY = sys.executable; T0 = time.time(); res = dict(run=RUN, host=os.uname().nodename, job=os.environ.get('SLURM_JOB_ID'))
def log(m): print(f'[{time.time() - T0:6.0f}s] {m}', flush=True)
def dump(): json.dump(res, open(f'{OUT}/known8.json', 'w'), indent=1, default=float)
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
th0 = f'{OUT}/theta_zero.npy'; th1 = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_s3_known4/out5/theta_teacher.npy'   # broken: a non-constant d (s3_known teacher; a constant d cancels in E_L)
if not os.path.exists(th0): np.save(th0, L.zero_theta(8000))
def targets(code, name, theta, extra=(), pool=POOL, limit=1024, weights=WTS):
    od = f'{OUT}/{name}'; cmd = [PY, f'{code}/s3_targets.py', od, '--params', PAR, '--consts', CON, '--thetas', theta, '--pool', pool, '--consts_k', CON, '--save_inputs'] + \
        (['--limit', str(limit)] if limit else []) + (['--weights', weights] if weights else []) + list(extra) + os.environ.get('S3K8_EXTRA', '').split()   # e.g. '--chunk 32' on a 4 GB card (same for old and new)
    if os.path.exists(f'{od}/summary.json') and os.path.exists(f'{od}.log'):   # finished earlier in this run dir: reuse (rerun after a driver fix)
        out = open(f'{od}.log').read().split('\n---stderr---\n')[0]; log(f'{name}: reused finished output'); return od, out
    t = time.time(); p = subprocess.run(cmd, capture_output=True, text=True); open(f'{od}.log', 'w').write(p.stdout + '\n---stderr---\n' + p.stderr)
    cost = [l for l in p.stdout.splitlines() if 'COST stage targets' in l]; log(f'{name}: rc {p.returncode} wall {time.time() - t:.0f}s {cost[-1] if cost else "no COST line"}')
    assert p.returncode == 0, f'{name} failed, see {od}.log'; return od, p.stdout
def npys(d): return sorted(f for f in os.listdir(d) if f.endswith('.npy'))
def s1000(out): l = [x for x in out.splitlines() if 'COST stage targets' in x][-1].split(); return float(l[l.index('s_per_1000_rows') + 1])
ok = True
# ---------------- (c)
o_old, so = targets(OLD, 'c_old', th0); o_new, sn = targets(NEW, 'c_new_lanczos', th0); o_brk, sb = targets(NEW, 'c_broken_teacher_d', th1); o_ns, sns = targets(NEW, 'c_new_nsum', th0, ['--sign', 'nsum'])
fo, fn = npys(o_old), npys(o_new); same = {f: md5(f'{o_old}/{f}') == md5(f'{o_new}/{f}') for f in fo}
TIMING = ('sec_d', 'sec', 'sec_lem', 'sec_rows', 'sec_amp', 'wall', 'secs')
def strip(d):
    if isinstance(d, dict): return {k: strip(v) for k, v in d.items() if not any(t in k for t in TIMING)}
    return d
js_old, js_new = strip(json.load(open(f'{o_old}/summary.json'))), strip(json.load(open(f'{o_new}/summary.json')))
c = dict(files_old=fo, files_new=fn, md5_equal=same, all_equal=bool(fo == fn and all(same.values())), summary_equal_wo_timing=js_old == js_new,
         broken_EL_differs=md5(f'{o_old}/EL.npy') != md5(f'{o_brk}/EL.npy'), broken_max_abs_dEL=float(np.max(np.abs(np.load(f'{o_old}/EL.npy') - np.load(f'{o_brk}/EL.npy')))))
if not c['summary_equal_wo_timing']: c['summary_diff_keys'] = sorted(k for k in set(js_old) | set(js_new) if js_old.get(k) != js_new.get(k))
# nsum run: common columns, target relations
common = {f: md5(f'{o_new}/{f}') == md5(f'{o_ns}/{f}') for f in fn}
EL = np.load(f'{o_ns}/EL.npy'); dg = np.load(f'{o_ns}/diag.npy'); ck = json.load(open(CON)); aa, u = L.step_k(EL, ck['alpha'], ck['E']); sf = np.load(f'{o_ns}/s_flip.npy')
tl, ton, tof = (np.load(f'{o_ns}/target_{x}.npy') for x in ('lanczos', 'nsum_on', 'nsum_off'))
import s1_8x8_lib as S1L
wd = np.load(f'{POOL}/words.npy', mmap_mode='r')[:1024]; _X = S1L.unpack_words(np.asarray(wd)).astype(np.int8)
ns = json.load(open(f'{o_ns}/summary.json'))['nsum']
c['nsum'] = dict(common_cols_equal=bool(all(common.values())), target_lanczos_bitwise=bool(np.array_equal(tl, aa)), sflip_rule=bool(np.array_equal(sf < 0, EL > dg)),
                 nsum_on_rel=bool(np.array_equal(ton, sf * np.abs(u) - 1.0)), nsum_off_rel=bool(np.array_equal(tof, np.abs(u) - 1.0)),
                 NSUM_line=[l for l in sns.splitlines() if ' NSUM ' in l or 'NSUM_DE' in l], summary_nsum=ns)
c['s_per_1000_rows'] = dict(old=s1000(so), new_lanczos=s1000(sn), new_nsum=s1000(sns), nsum_post_sec=ns.get('sec_post'))
c['pass'] = bool(c['all_equal'] and c['summary_equal_wo_timing'] and all(v for k, v in c['nsum'].items() if isinstance(v, bool)))
c['broken_fails'] = bool(c['broken_EL_differs']); res['c'] = c; dump(); ok &= c['pass'] and c['broken_fails']
log(f"KNOWN8 c: all npy bit-equal {c['all_equal']} ({len(fo)} files) summary equal w/o timing {c['summary_equal_wo_timing']}; broken teacher d EL differs {c['broken_EL_differs']} (max |dEL| {c['broken_max_abs_dEL']:.3e}); "
    f"nsum checks { {k: v for k, v in c['nsum'].items() if isinstance(v, bool)} }; s/1000 rows {c['s_per_1000_rows']} -> {'PASS' if c['pass'] and c['broken_fails'] else 'FAIL'}")
log('KNOWN8 c nsum lines: ' + ' | '.join(c['nsum']['NSUM_line']))
# ---------------- (d) closure
import pp2_lemma as PL
p = PL.PP2.from_rbmpp_npz(PAR); BI = np.asarray(p.lat.BI); BJ = np.asarray(p.lat.BJ); HW = np.asarray(p.lat.JB, np.float64) / 2.0
cen = np.asarray(wd[[0, 1, 2, 3]], np.uint64); one = np.uint64(1); allw = [cen]
for w in cen:
    xb = (w >> BI.astype(np.uint64)) & one; yb = (w >> BJ.astype(np.uint64)) & one; an = xb != yb
    allw.append(w ^ ((one << BI[an].astype(np.uint64)) | (one << BJ[an].astype(np.uint64))))
allw = np.unique(np.concatenate(allw)); pd = f'{OUT}/d_pool'; os.makedirs(pd, exist_ok=True); np.save(f'{pd}/words.npy', allw.astype(np.uint64))
o_d, sd = targets(NEW, 'd_closure', th0, ['--sign', 'nsum'], pool=pd, limit=0, weights='')
ELd = np.load(f'{o_d}/EL.npy'); dgd = np.load(f'{o_d}/diag.npy'); lnp = np.load(f'{o_d}/lnBre.npy') + np.load(f'{o_d}/lnpsi_rel.npy'); sgd = np.load(f'{o_d}/sgn_psi.npy').astype(np.float64)
cm = np.isin(allw, cen); Bd = ELd - dgd
def clos(lnpsi):
    PT = L.pair_terms_words(allw, lnpsi, sgd, cm, np.zeros(len(allw), bool), BI, BJ, HW)
    full = bool(np.all(PT['n_held'][cm] == PT['n_bond'][cm])); return full, float(np.max(np.abs(PT['C_held'][cm] - Bd[cm]) / np.maximum(1.0, np.abs(Bd[cm])))), PT
full, rel_t, PT = clos(lnp); _, rel_b, _ = clos(np.load(f'{o_d}/lnpsi_rel.npy'))
d = dict(n_pool=len(allw), n_centre=int(cm.sum()), all_nbrs_held=full, n_bond_centre=PT['n_bond'][cm].tolist(), B_centre=Bd[cm].tolist(), closure_max_rel=rel_t, broken_no_lnB_rel=rel_b,
         note='E_L from the two-swap targets path (guard audit tol 1e-5 as production); the pool values psi(y) are the same path at y')
d['pass'] = bool(full and rel_t <= 1e-5)   # two-swap guard tolerance 1e-5 (production setting)
d['broken_fails'] = bool(rel_b > 1e-3); res['d'] = d; dump(); ok &= d['pass'] and d['broken_fails']
log(f"KNOWN8 d: pool {len(allw)} rows, centre all nbrs held {full}, closure max rel {rel_t:.2e}; broken (no ln|B_0|) {rel_b:.2e} -> {'PASS' if d['pass'] and d['broken_fails'] else 'FAIL'}")
res['status'] = 'PASS' if ok else 'FAIL'; dump(); print(f'S3_NSUM_KNOWN8 {res["status"]} wall_s {time.time() - T0:.0f}', flush=True)
