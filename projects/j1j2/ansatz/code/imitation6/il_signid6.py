"""il_signid6.py DAT BASE_OUT OUT RUN: 6x6 sign identity of the S6 pilot states from the evaluated tables: V start (f_base), V end (OUT/six_f_v<k>.npy, highest k), G round 1 end (OUT/six_f_g1_<it>.npy, highest it, if present).
Same statistics as il_signid.py (zeros |psi| < 1e-12 max|psi| excluded; weights n psi_start^2; Marshall sign on the reps up to a global sign).  psi from ctx.psi_raw (production table code)."""
import os, sys, json, glob, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fs_lib as F, symk6lib as S
DAT, BOUT, OUT, RUN = sys.argv[1:5]
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5); N = geo.N
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); pidx = np.load(f'{DAT}/pidx.npy')
b0 = json.load(open('/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnslope_pp/base.json')); f0 = np.load(f'{BOUT}/f_base.npy')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), np.load(f'{DAT}/idx.npy', mmap_mode='r'), np.load(f'{DAT}/d0.npy'), meta['E0']); n = sec.n
ctx = F.Ctx(geo, sec, pidx, tol=1e-7, log=lambda *a: None, scale=b0['scale'])
def last(pat):
    fs = glob.glob(f'{OUT}/six_f_{pat}.npy'); key = lambda p: int(re.findall(r'(\d+)\.npy$', p)[0]); return max(fs, key=key) if fs else None
fv = last('v[0-9]*'); fg = last('g1_[0-9]*'); files = dict(a=None, b=fv, c=fg); P = {'a': ctx.psi_raw(f0)}
for k in ('b', 'c'):
    if files[k]: P[k] = ctx.psi_raw(np.load(files[k]))
out = dict(files={k: (v or 'absent') for k, v in files.items()}, n_reps=int(len(n)))
w = n * P['a'] ** 2; w = w / w.sum(); zero = lambda p: np.abs(p) < 1e-12 * np.abs(p).max(); pa = np.abs(P['a']); amax = pa.max()
def cmp(x, y):
    ok = ~(zero(P[x]) | zero(P[y])); diff = ok & (np.sign(P[x]) != np.sign(P[y])); r = dict(n_compared=int(ok.sum()), n_zero_excluded=int((~ok).sum()), n_diff=int(diff.sum()), frac_diff=float(diff.sum() / ok.sum()), weighted_diff=float(w[diff].sum()))
    if diff.any(): r.update(diff_abs_psi_a_max_over_max=float(pa[diff].max() / amax), diff_abs_psi_a_median_over_max=float(np.median(pa[diff]) / amax), all_median_over_max=float(np.median(pa[ok]) / amax), diff_frac_below_1em3_max=float((pa[diff] < 1e-3 * amax).mean()))
    return r
for x, y in (('a', 'b'), ('a', 'c'), ('b', 'c')):
    if x in P and y in P: out[f'{x}_vs_{y}'] = cmp(x, y)
Rc = np.asarray(R); maskA = sum(1 << i for i in range(N) if ((i % geo.L) + (i // geo.L)) % 2 == 0); mk = np.asarray(Rc & np.uint64(maskA)); pc = np.zeros(len(mk), np.int64)
for _ in range(N): pc += (mk & np.uint64(1)).astype(np.int64); mk = mk >> np.uint64(1)
marsh = np.where(pc % 2 == 0, 1.0, -1.0)
for k in P:
    ok = ~zero(P[k]); ag = float((np.sign(P[k][ok]) == marsh[ok]).mean()); wk = n * P[k] ** 2; wk = wk / wk.sum(); agw = float(wk[ok & (np.sign(P[k]) == marsh)].sum() / wk[ok].sum()); out['marshall_' + k] = dict(agree_up_to_global=max(ag, 1 - ag), weighted_agree_up_to_global=max(agw, 1 - agw))
json.dump(out, open(f'{RUN}/signid6.json', 'w'), indent=1, default=float); print(json.dumps(out, default=float)[:3000]); print('SIGNID6 DONE')
