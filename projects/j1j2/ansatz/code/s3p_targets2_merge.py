#!/usr/bin/env python3
"""s3p_targets2_merge.py PARTSDIR OUTDIR --subsample sub.npz --weights rows.npz [--nparts 8] [--n_expected N]
Merge of the row-split round-2 target pass (s3_targets.py --row_start/--row_end, one output dir PARTSDIR/part_<i> per part; launcher s3p_targets2_a40.sbatch) into the files the unsplit job
writes: OUTDIR/{EL,lnpsi_rel,sgn_rel,f1,T,lnBre,nanti}.npy, chunk_audit.npy, progress.json, meta.json, summary.json (weights diagnostics recomputed on the merged rows with the same expressions as
s3_targets.py; guard counts aggregated), targets.log (part logs + merged 'S3_TARGETS DONE' + 'COST' line), recheck.json + recheck_rows.npz (the per-part rechecks pooled: n summed, max_rel = max),
targets2_done.txt and run_metadata.txt (parts copied with headers).  No JAX needed.
Checks (exit 2 on any failure, nothing merged): every part dir present, its meta.json row_start/row_end/n_total consistent, parts sorted by row_start are contiguous from 0 to n_total (no gap, no overlap = no row missing
or duplicated), n_total == len(subsample idx) (or --n_expected), progress.json done == part length, S3_TARGETS DONE in the part log, column lengths = part length; after the merge: total rows = n_total, all columns finite.
Last line: S3P_TARGETS2_MERGE OK <n> rows <k> parts."""
import os, sys, json, glob, argparse, re
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('parts'); ap.add_argument('out'); ap.add_argument('--subsample', required=True); ap.add_argument('--weights', required=True)
ap.add_argument('--nparts', type=int, default=0); ap.add_argument('--n_expected', type=int, default=0)
a = ap.parse_args(); COLS = ('EL', 'lnpsi_rel', 'sgn_rel', 'f1', 'T', 'lnBre', 'nanti')
def die(m): print('S3P_TARGETS2_MERGE FAIL ' + m); sys.exit(2)
dirs = sorted(glob.glob(f'{a.parts}/part_*'), key=lambda d: int(d.rsplit('_', 1)[1]))
if not dirs: die(f'no part_* in {a.parts}')
if a.nparts and len(dirs) != a.nparts: die(f'{len(dirs)} part dirs, expected {a.nparts}')
P = []
for d in dirs:
    try: m = json.load(open(f'{d}/meta.json')); pg = json.load(open(f'{d}/progress.json')); sm = json.load(open(f'{d}/summary.json')); lg = open(f'{d}/targets.log').read()
    except Exception as e: die(f'{d}: {type(e).__name__} {e}')
    if 'row_start' not in m: die(f'{d}: meta.json has no row_start (not a split run)')
    n = m['row_end'] - m['row_start']
    if m['n'] != n or pg['done'] != n: die(f'{d}: meta n {m["n"]}, range {n}, progress done {pg["done"]}')
    if 'S3_TARGETS DONE' not in lg: die(f'{d}: no S3_TARGETS DONE in targets.log')
    for c in COLS:
        L = np.load(f'{d}/{c}.npy', mmap_mode='r')
        if len(L) != n: die(f'{d}: {c}.npy has {len(L)} rows, part has {n}')
    P.append(dict(d=d, m=m, n=n, sm=sm, lg=lg, a=m['row_start'], b=m['row_end']))
P.sort(key=lambda p: p['a']); nt = P[0]['m']['n_total']; pos = 0
for p in P:
    if p['m']['n_total'] != nt: die(f'{p["d"]}: n_total {p["m"]["n_total"]} != {nt}')
    if p['a'] != pos: die(f'{p["d"]}: starts at {p["a"]}, expected {pos} ({"gap: rows missing" if p["a"] > pos else "overlap: rows duplicated"})')
    pos = p['b']
if pos != nt: die(f'parts end at {pos}, n_total {nt}: rows missing')
SUB = np.load(a.subsample); nsub = len(SUB['idx'])
if nt != nsub and not a.n_expected: die(f'n_total {nt} != subsample rows {nsub} (use --n_expected for a --limit test)')
if a.n_expected and nt != a.n_expected: die(f'n_total {nt} != --n_expected {a.n_expected}')
os.makedirs(a.out, exist_ok=True); n = nt
cols = {}
for c in COLS:
    parts = [np.load(f'{p["d"]}/{c}.npy') for p in P]; v = np.concatenate(parts); assert len(v) == n; np.save(f'{a.out}/{c}.npy', v); cols[c] = v
EL = cols['EL']
bad = [c for c in ('EL', 'lnpsi_rel', 'lnBre', 'f1', 'T') if not np.isfinite(cols[c]).all()]
if bad: die(f'non-finite values in merged {bad}')
np.save(f'{a.out}/chunk_audit.npy', np.concatenate([np.load(f'{p["d"]}/chunk_audit.npy').reshape(-1, 3) for p in P]))
rows_new = sum(p['sm']['rows_since_resume'] for p in P); nbad = sum(p['sm']['repaired_share'] * p['sm']['rows_since_resume'] for p in P)
summ = dict(n=n, rows_since_resume=rows_new, repaired_share=nbad / max(1, rows_new), worst_post=max(p['sm']['worst_post'] for p in P), worst_raw=max(p['sm']['worst_raw'] for p in P),
            recheck_rows=sum(p['sm']['recheck_rows'] for p in P), recheck_max_rel=max(p['sm']['recheck_max_rel'] for p in P), nonfinite_EL=0, n_parts=len(P), parts=[dict(d=os.path.basename(p['d']), a=p['a'], b=p['b'], repaired_share=p['sm']['repaired_share']) for p in P])
Z = np.load(a.weights); W = Z['W'] if 'W' in Z.files else (Z['Wtr'] + Z['Who']); W = np.asarray(W, np.float64)
if len(W) != n: W = W[SUB['idx']] / SUB['p']
W = W[:n]; W = W / W.sum(); lr_ = 2.0 * cols['lnpsi_rel']; Wk = W * np.exp(lr_ - lr_[W > 0].max()); Wk /= Wk.sum()
ess = lambda q: float(1.0 / np.sum(q ** 2)); sgn = cols['sgn_rel']; Tx = cols['T']
summ.update(kish_ess_W=ess(W), kish_ess_Wk=ess(Wk), ess_share=ess(Wk) / ess(W), E_var_site=float(np.sum(Wk * EL) / 64), born_w_psi_flipped_vs_B0=float(Wk[sgn < 0].sum()), born_w_T_neg=float(Wk[Tx < 0].sum()),
            weights_note='merged from row-split parts: W = Born weights of B_0 on the rows, W_k = W |psi/B_0|^2 renormalised over ALL rows (as the unsplit job)')
json.dump(summ, open(f'{a.out}/summary.json', 'w'), indent=1, default=float)
m0 = dict(P[0]['m']); m0.update(n=n, row_start=0, row_end=n, merged_from=[os.path.basename(p['d']) for p in P]); json.dump(m0, open(f'{a.out}/meta.json', 'w'), indent=1, default=float)
json.dump(dict(done=n, sec=max(p['sm'].get('sec', 0) for p in P) if False else 0.0, merged_parts=len(P)), open(f'{a.out}/progress.json', 'w'))
# recheck: pool the per-part rechecks (each draws n rows uniformly from its own range, same seed, plain one-swap path)
rcs = []
for p in P:
    f = f'{p["d"]}/recheck.json'
    if not os.path.exists(f): die(f'{p["d"]}: no recheck.json')
    rcs.append(json.load(open(f)))
rz = [np.load(f'{p["d"]}/recheck_rows.npz') for p in P]
np.savez(f'{a.out}/recheck_rows.npz', rows=np.concatenate([z['rows'] for z in rz]), EL_stored=np.concatenate([z['EL_stored'] for z in rz]), EL_oneswap=np.concatenate([z['EL_oneswap'] for z in rz]))
rc = dict(n=sum(r['n'] for r in rcs), max_rel=max(r['max_rel'] for r in rcs), n_over_1e9=sum(r['n_over_1e9'] for r in rcs), finite=all(r['finite'] for r in rcs), sec=sum(r['sec'] for r in rcs),
          path=rcs[0]['path'], params_sha256=rcs[0]['params_sha256'], consts_sha256=rcs[0]['consts_sha256'], per_part=[dict(a=r['row_start'], b=r['row_end'], n=r['n'], max_rel=r['max_rel']) for r in rcs], device=rcs[0]['device'])
json.dump(rc, open(f'{a.out}/recheck.json', 'w'), indent=1)
# merged log, done and metadata files
cost = [re.search(r'COST stage targets wall_s (\d+) loop_s (\d+)', p['lg']) for p in P]
wall = max(int(c.group(1)) for c in cost if c) if all(cost) else -1; loop = sum(int(c.group(2)) for c in cost if c) if all(cost) else -1
with open(f'{a.out}/targets.log', 'w') as f:
    for p in P: f.write(f'===== {os.path.basename(p["d"])} rows {p["a"]}:{p["b"]} =====\n{p["lg"]}')
    f.write('S3_TARGETS DONE ' + ' '.join(f'{k}={v:.6g}' if isinstance(v, float) else f'{k}={v}' for k, v in summ.items() if k not in ('parts', 'weights_note')) + ' (merged parts)\n')
    f.write(f'COST stage targets (merged {len(P)} parts) wall_s_max {wall} loop_s_sum {loop} rows {n}\n')
for nm in ('targets2_done.txt', 'run_metadata.txt'):
    with open(f'{a.out}/{nm}', 'w') as f:
        for p in P:
            fn = f'{p["d"]}/{nm}' if os.path.exists(f'{p["d"]}/{nm}') else f'{os.path.dirname(p["d"])}/{nm}'
            if os.path.exists(fn) and not (nm == 'targets2_done.txt' and p is not P[0]): f.write(f'===== {os.path.basename(p["d"])} =====\n' + open(fn).read())
print(f'S3P_TARGETS2_MERGE OK {n} rows {len(P)} parts max_rel_recheck {rc["max_rel"]:.3e} repaired_share {summ["repaired_share"]:.3e}')
