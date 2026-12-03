"""s2_targets.py OUTDIR [--theta1 PATH] [--probe N] [--chunk 256]: ROUND-2 pool targets, E_L[psi_1] on every stage-1 pool row (s2_lib.Builder8: grader's own psi_1, two-swap f64, guard audit 2 / 1e-11).
Rows = the stage-1 S1 pool rows (r8x8_stage1/S1/targets: words, ho, chain, src, lnB, lr, sg; the fit's inputs are those, unchanged).
Output (OUTDIR, np memmaps, resumable via progress.json): EL1.npy (n,) f64 = E_L[psi_1](x); r1x.npy (n,) f64 = r_1(x) from the builder; lnBre.npy (n,) f64; nanti.npy (n,) int16; meta.json.
The step u_2 = 1 + alpha_2 (E_L - E_2), c_2 = r_1 + ln|u_2| is applied later (s2_fit.py / s2_analyze_fit.py) from the constants job, so this job does not wait for it.
--probe N: N random rows (seed 5) instead of all, written to OUTDIR/probe_*.npy and a timing line 'S2_TARGETS_PROBE rows_per_s ...'; cross-checks the builder's lnB and r_x against stage 1's stored lBre.npy and r_all.npy (fit_lin_s1).
Last line of a full run: 'S2_TARGETS DONE n=... sec=... rows_per_s=...'."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
S1 = os.environ.get('S2_STAGE1', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1')
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--theta1', default=f'{S1}/fit_lin_s1/theta_last.npy'); ap.add_argument('--targets', default=f'{S1}/targets')
ap.add_argument('--probe', type=int, default=0); ap.add_argument('--seed', type=int, default=5); ap.add_argument('--chunk', type=int, default=256); ap.add_argument('--audit_tol', type=float, default=1e-11, help='two-swap guard: 1e-11 = the grader\'s; the production targets/consts use 1e-5 (E_L error ~1e-6 relative is far below the fit target noise)'); ap.add_argument('--log_every', type=int, default=20); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--subsample', default=''); ap.add_argument('--audit_fail', type=float, default=2e-5); ap.add_argument('--share_chunk', type=float, default=0.01); ap.add_argument('--share_total', type=float, default=0.002); ap.add_argument('--recheck', type=int, default=200)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); log = lambda m: print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {m}', flush=True)
import jax
if 'cuda' not in str(jax.devices()[0]).lower() and not os.environ.get('G8_ALLOW_CPU'): sys.exit('no CUDA device; set G8_ALLOW_CPU=1 for a CPU test')
import s1_8x8_lib as S1L, s2_lib as L
T = a.targets; words = np.load(f'{T}/words.npy', mmap_mode='r'); n_all = len(words)
SUB = np.load(a.subsample) if a.subsample else None
rows = np.sort(np.random.default_rng(a.seed).choice(n_all, a.probe, replace=False)) if a.probe else (SUB['idx'][:a.limit or None] if SUB is not None else np.arange(n_all if not a.limit else a.limit))
n = len(rows); th_sha = S1L.sha256(a.theta1); log(f'[s2_targets] start host {os.uname().nodename} {jax.devices()} rows {n} of {n_all} theta1 {th_sha[:12]}')
B8 = L.Builder8(a.theta1, wchunk=256, tswc=32, audit=2, audit_tol=a.audit_tol)
pref = 'probe_' if a.probe else ''
mm = lambda name, dt: np.lib.format.open_memmap(f'{a.out}/{pref}{name}.npy', mode=('r+' if os.path.exists(f'{a.out}/{pref}{name}.npy') else 'w+'), dtype=dt, shape=(n,))
EL, RX, LB, NA = mm('EL1', np.float64), mm('r1x', np.float64), mm('lnBre', np.float64), mm('nanti', np.int16)
pr = f'{a.out}/{pref}progress.json'; done = json.load(open(pr))['done'] if os.path.exists(pr) and not a.probe else 0
if done == 0: json.dump(dict(theta1=a.theta1, theta1_sha256=th_sha, rows=rows[:3].tolist() if a.probe else 'all', n=n, targets=T, code_sha256=S1L.sha256(L.__file__)), open(f'{a.out}/{pref}meta.json', 'w'), indent=1)
else: log(f'resume from {done}')
t0 = time.time(); tl = t0; k = 0; d0 = done; t_first = time.time(); n_first = 0; chunk_err = []; rows_new = 0; bad_new = 0; recheck_rel = []; B1 = None
for i in range(done, n, a.chunk):
    j = min(n, i + a.chunk); X = S1L.unpack_words(np.asarray(words[rows[i:j]])).astype(np.int8)
    if j - i < a.chunk and n > a.chunk: X = np.concatenate([X, np.repeat(X[:1], a.chunk - (j - i), 0)])     # fixed shapes (few compiles)
    B8.g.max_audit_err = 0.0; B8.g._mon = None; o = B8.eval_rows(X, keep=bool(a.recheck)); m = j - i; mon = B8.g._mon or dict(raw=0.0, n_bad=0, post=0.0, bad_idx=np.zeros(0, int), B=len(X)); chunk_err.append((mon['raw'], mon['n_bad'], mon['post']))
    rows_new += m; bad_new += mon['n_bad']; share_c = mon['n_bad'] / len(X)
    def abort(msg): log('AUDIT_FAIL ' + msg + '; stopping (exit 7)'); np.save(f'{a.out}/{pref}chunk_audit.npy', np.asarray(chunk_err)); sys.exit(7)
    if mon['post'] > a.audit_fail: abort(f'chunk rows {i}:{j} POST-repair audit max {mon["post"]:.2e} > {a.audit_fail:.0e} (raw pre-repair {mon["raw"]:.2e}, {mon["n_bad"]} walkers redone)')
    if share_c > a.share_chunk: abort(f'chunk rows {i}:{j} repaired share {share_c:.4f} > {a.share_chunk} ({mon["n_bad"]} of {len(X)} walkers redone on the one-swap path; raw max {mon["raw"]:.2e})')
    if rows_new >= 5120 and bad_new / rows_new > a.share_total: abort(f'overall repaired share {bad_new / rows_new:.5f} > {a.share_total} ({bad_new} of {rows_new} rows since resume)')
    if a.recheck and mon['n_bad'] and len(recheck_rel) < a.recheck:                        # independent pass: the repaired rows' E_L fully on the one-swap path, compared with the targets' values
        if B1 is None: B1 = L.Builder8(a.theta1, wchunk=256, tswc=32, audit=0, audit_tol=1e-11, ratios='oneswap')
        bi_ = mon['bad_idx'][:a.recheck - len(recheck_rel)]; Xr = X[bi_]; pad = (-len(Xr)) % 8
        if pad: Xr = np.concatenate([Xr, np.repeat(Xr[:1], pad, 0)])
        ref = B1.eval_rows(Xr)['EL'][:len(bi_)]; rel = np.abs(o['EL'][bi_] - ref) / np.maximum(1.0, np.abs(ref)); recheck_rel += rel.tolist()
        if rel.max() > 1e-9: abort(f'one-swap recheck of repaired rows: max relative E_L difference {rel.max():.2e} > 1e-9 (rows {i}:{j})')
    EL[i:j] = o['EL'][:m]; RX[i:j] = o['r_x'][:m]; LB[i:j] = o['lnB_x'][:m]; NA[i:j] = o['n_anti'][:m]; k += 1
    if k % a.log_every == 0 or j == n:
        for v in (EL, RX, LB, NA): v.flush()
        if not a.probe: json.dump(dict(done=j, sec=time.time() - t0), open(pr, 'w'))
        st = B8.stats(); log(f'[s2_targets] PROGRESS {j}/{n} rows elapsed {time.time() - t0:.0f}s rows_per_s {(j - d0) / (time.time() - t0):.2f} fallback {st["n_fallback_walkers"]}/{st["n_guarded"]} max_audit_err {st["max_audit_err"]:.1e}')
for v in (EL, RX, LB, NA): v.flush()
sec = time.time() - t0; st = B8.stats(); rps = (n - d0) / sec; rps_ss = float('nan')   # steady-state rate no longer tracked (job 4592975 lost its audit summary to a NameError here: n_first undefined)
bad = int((~np.isfinite(EL[:])).sum())
if a.probe:
    cr = np.load(f'{S1}/fit_lin_s1/r_all.npy', mmap_mode='r')[rows].astype(np.float64); cl = np.load(f'{T}/lBre.npy', mmap_mode='r')[rows]
    c1 = np.load(f'{T}/c1.npy', mmap_mode='r')[rows]; ELb = np.load(f'{T}/EL.npy', mmap_mode='r')[rows]
    log(f'S2_TARGETS_PROBE rows={n} sec={sec:.1f} rows_per_s={rps:.2f} rows_per_s_steady_state(after first chunk, compile excluded)={rps_ss:.2f} audit_tol={a.audit_tol} nonfinite={bad} max|lnB-stored|={np.max(np.abs(LB[:] - cl)):.2e} max|r_x-r_all(stage1 f32)|={np.max(np.abs(RX[:] - cr)):.2e} mean_nanti={NA[:].mean():.1f} '
        f'EL1-EL0 rms={np.sqrt(np.mean((EL[:] - ELb) ** 2)):.3e} max={np.max(np.abs(EL[:] - ELb)):.3e} stats={json.dumps(st)}')
else:
    ce = np.asarray(chunk_err); np.save(f'{a.out}/{pref}chunk_audit.npy', ce); json.dump(dict(rows_since_resume=rows_new, repaired_since_resume=bad_new, repaired_share=bad_new / max(1, rows_new), worst_post_repair=float(ce[:, 2].max()), worst_raw=float(ce[:, 0].max()), recheck_rows=len(recheck_rel), recheck_max_rel=float(max(recheck_rel)) if recheck_rel else 0.0, resumed_from=d0), open(f'{a.out}/{pref}audit_summary.json', 'w'), indent=1)
    log(f'S2_TARGETS DONE repaired_share={bad_new / max(1, rows_new):.5f} worst_post_repair={ce[:, 2].max():.2e} worst_raw={ce[:, 0].max():.2e} recheck_rows={len(recheck_rel)} recheck_max_rel={max(recheck_rel) if recheck_rel else 0:.2e} n={n} sec={sec:.0f} rows_per_s={rps:.2f} nonfinite_EL={bad} fallback={st["n_fallback_walkers"]}/{st["n_guarded"]} max_audit_err={st["max_audit_err"]:.1e}')
