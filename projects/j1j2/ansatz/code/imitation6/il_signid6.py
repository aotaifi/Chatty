"""il_signid6.py DAT BASE_OUT OUT RUN: 6x6 sign identity of the S6 pilot states from the evaluated tables: V start (f_base), V end (OUT/six_f_v<k>.npy, highest k), G round 1 end (OUT/six_f_g1_<it>.npy, highest it, if present).
Same statistics as il_signid.py (zeros |psi| < 1e-12 max|psi| excluded; weights n psi_start^2; Marshall sign on the reps up to a global sign).  psi from ctx.psi_raw (production table code)."""
import os, sys, json, glob, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ilib as I, fs_lib as F, symk6lib as S
DAT, BOUT, OUT, RUN = sys.argv[1:5]
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5); N = geo.N
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); pidx = np.load(f'{DAT}/pidx.npy')
b0 = json.load(open('/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnslope_pp/base.json')); f0 = np.load(f'{BOUT}/f_base.npy')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), np.load(f'{DAT}/idx.npy', mmap_mode='r'), np.load(f'{DAT}/d0.npy'), meta['E0']); n = sec.n
ctx = F.Ctx(geo, sec, pidx, tol=1e-7, log=lambda *a: None, scale=b0['scale'])
def last(pat):
    fs = glob.glob(f'{OUT}/six_f_{pat}.npy'); key = lambda p: int(re.findall(r'(\d+)\.npy$', p)[0]); return max(fs, key=key) if fs else None
fv = last('v[0-9]*'); fg = last('g1_[0-9]*'); files = dict(a=None, b=fv, c=fg); SG = {}; ZR = {}; AB = {}
def keep(k, raw):
    SG[k] = np.where(raw >= 0, 1, -1).astype(np.int8); ZR[k] = np.abs(raw) < 1e-12 * np.abs(raw).max()
    if k == 'a': AB[k] = np.abs(raw).astype(np.float32); AB['w'] = (n * raw * raw); AB['w'] /= AB['w'].sum()
    else: AB['w_' + k] = (n * raw * raw); AB['w_' + k] /= AB['w_' + k].sum()
keep('a', ctx.psi_raw(f0)); 
for k in ('b', 'c'):
    if files[k]: keep(k, ctx.psi_raw(np.load(files[k])))
out = dict(files={k: (v or 'start (f_base)') for k, v in files.items()}, n_reps=int(len(n)), n_sum=float(n.sum()))
w = AB['w']; amax = float(AB['a'].max())
def cmp(x, y):
    ok = ~(ZR[x] | ZR[y]); diff = ok & (SG[x] != SG[y]); r = dict(n_compared=int(ok.sum()), n_zero_excluded=int((~ok).sum()), n_diff=int(diff.sum()), frac_diff=float(diff.sum() / ok.sum()), weighted_diff=float(w[diff].sum()), nweighted_count_diff=float(n[diff].sum() / n[ok].sum()))
    if diff.any(): pa = AB['a'][diff]; r.update(diff_abs_psi_a_max_over_max=float(pa.max() / amax), diff_abs_psi_a_median_over_max=float(np.median(pa) / amax), all_median_over_max=float(np.median(AB['a'][ok]) / amax), diff_frac_below_1em3_max=float((pa < 1e-3 * amax).mean()))
    return r
for x, y in (('a', 'b'), ('a', 'c'), ('b', 'c')):
    if x in SG and y in SG: out[f'{x}_vs_{y}'] = cmp(x, y)
maskA = sum(1 << i for i in range(N) if ((i % geo.L) + (i // geo.L)) % 2 == 0); mk = np.asarray(R).astype(np.uint64) & np.uint64(maskA); pc = np.zeros(len(mk), np.int8)
for _ in range(N): pc += (mk & np.uint64(1)).astype(np.int8); mk = mk >> np.uint64(1)
marsh = np.where(pc % 2 == 0, 1, -1).astype(np.int8)
for k in SG:
    ok = ~ZR[k]; m_ = ok & (SG[k] == marsh); ag = float(m_.sum() / ok.sum()); wk = AB['w'] if k == 'a' else AB['w_' + k]; agw = float(wk[m_].sum() / wk[ok].sum()); agn = float(n[m_].sum() / n[ok].sum())
    out['marshall_' + k] = dict(agree_up_to_global=max(ag, 1 - ag), nweighted_count_agree_up_to_global=max(agn, 1 - agn), weighted_agree_up_to_global=max(agw, 1 - agw))
json.dump(out, open(f'{RUN}/signid6.json', 'w'), indent=1, default=float); print(json.dumps(out, default=float)[:4000]); print('SIGNID6 DONE')
