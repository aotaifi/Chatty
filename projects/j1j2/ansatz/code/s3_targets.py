"""s3_targets.py OUTDIR --consts B0_CONSTS [--params B0_NPZ] [--thetas t2.npy,t3.npy,...] [--abs_last] --pool POOLDIR [--subsample sub.npz] [--weights W.npz] [--consts_k CK.json] [--save_inputs]
Round-k pool targets of the poor-start stored loop (s3_lib; STORAGE 'POOR-START STORED LOOP' AMENDMENT 5): E_L[psi_{k-1}] on pool rows, psi_{k-1} = X1 (no --thetas) or X1 prod_j (1 + d_j).
Same guards as s2_targets.py: two-swap f64 pass with guard audit (2 endpoints/walker, tol --audit_tol), abort (exit 7) on a post-repair audit error > --audit_fail, a repaired share > --share_chunk in a chunk
or > --share_total overall; repaired rows recomputed on the one-swap path (up to --recheck rows) must agree to 1e-9 relative.
Rows: POOLDIR/words.npy (uint64, B_0 pool), optionally the subsample idx (sub.npz 'idx', 'p').
Writes (np memmaps, resumable via progress.json): EL.npy (E_L[psi](x)), lnpsi_rel.npy (ln|psi/B_0|), sgn_rel.npy (int8 sgn(psi) sgn(B_0)), f1.npy (Re u_1), T.npy (prod t_j at x), lnBre.npy, nanti.npy;
  --save_inputs: lr.npy (float32 (n, 256)), sg.npy (int8 (n, 256)), words.npy: the d-net inputs at x of B_0 (the fit reads them).
Diagnostics at the end (needs --weights: npz with W = Born weights of B_0 on these rows, or Wtr/Who per split; Born of B_0 = |B_0|^2 sampling, self-normalised):
  W_k = W |psi/B_0|^2 (renormalised) = Born weight of psi; Kish ESS share ESS(W_k)/ESS(W); pool variational energy E_var = sum W_k E_L / sum W_k (per site);
  Born weight (W_k) of rows with sgn_rel < 0 (psi flipped relative to B_0) and with T < 0 (stored flips of the d_j);
  with --consts_k (alpha_k, E_k): u_k = 1 + alpha_k (E_L - E_k): Born weight (W_k) of u_k < 0 and the step-weight share sum_{u<0} W_k u_k^2 / sum W_k u_k^2.
--sign lanczos (default): the files above, unchanged (the fit builds t = u_k - 1 from EL.npy and consts_k).
--sign nsum (rounds k >= 2, STORAGE AMENDMENT 6; needs --consts_k): also diag.npy (H_xx), sgn_psi.npy (int8 sgn psi_{k-1}), and after the pass, from the same E_L (no extra amplitude call):
  s_flip.npy (int8: -1 iff E_L[psi_{k-1}] > H_xx, the absolute neighbour-sum sign S_k = sgn(-sum_{y!=x} H_xy psi_{k-1}(y)) relative to psi_{k-1}; exact ties -> +1, logged),
  target_nsum_on.npy (s_flip |u_k| - 1), target_nsum_off.npy (|u_k| - 1), target_lanczos.npy (u_k - 1); s3_fit spec key 'target' picks one.
  With --weights: pool estimate of the energy change of flipping the whole flip set of psi_{k-1} (s3_lib.flipset_dE: single-flip sum dE_1 + in-set bond term over the
  neighbour pairs both held by the evaluated rows, Born weight W_k, jackknife over --dE_blocks blocks), Born weight of the set, share of flipped rows with a flipped held
  neighbour, bond coverage, and the closure check on rows whose neighbours are all held; in summary.json 'nsum'. Line 'NSUM ...'; if dE > 2 sigma (and > 0): 'NSUM_DE_POSITIVE ...'.
--guide M0 (bad-sign start, docs/designs/2026-12-08_bad_sign_start_8x8.md step 1): psi = M0 = m |B_0|, m = Marshall sign (gfmc_b2.P1Guide mode MK at alpha = 0, two-swap path, same guard
  and recheck as above; --consts gives only w for sgn(B_0), --thetas/--weights/--consts_k/--sign nsum/--save_inputs not allowed).  Writes EL.npy (E_L[M0](x), real), nbEL.npy (sum_b HW_b q_b E_L[M0](y_b),
  q_b = m(x) m(y_b) |B_0(y_b)/B_0(x)|: the neighbour term of (H^2 M0)(x)/M0(x)), diag.npy (H_xx), sgn_psi.npy (int8 m(x)), sgn_rel.npy (int8 m(x) sgn(B_0)(x)), lnBre.npy, nanti.npy, elchk.npy
  (|walker E_L - stashed E_L[M0](x)|, must be ~1e-12).  Moments of M0 on Born rows (vt = m, |M0| = |B_0|):  h1/m = E_L - E_ref,  h2/m = (H_xx - E_ref)(E_L - E_ref) + nbEL - E_ref (E_L - H_xx).
Last line: 'S3_TARGETS DONE ...'; then 'COST stage targets wall_s ... rows ... s_per_1000_rows ... <device line>'."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--params', default='/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz'); ap.add_argument('--consts', required=True)
ap.add_argument('--thetas', default=''); ap.add_argument('--abs_last', action='store_true'); ap.add_argument('--pool', required=True); ap.add_argument('--subsample', default=''); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--row_start', type=int, default=0); ap.add_argument('--row_end', type=int, default=0, help='row range [row_start, row_end) of the (--limit-ed) rows, 0 = to the end; default = all rows. Split run: one OUT dir per part, boundaries multiples of --chunk give bitwise the unsplit chunks; summary diagnostics of a part are part-local (s3p_targets2_merge.py recomputes them)')
ap.add_argument('--weights', default=''); ap.add_argument('--consts_k', default=''); ap.add_argument('--save_inputs', action='store_true')
ap.add_argument('--chunk', type=int, default=256); ap.add_argument('--audit_tol', type=float, default=1e-5, help='two-swap guard tolerance; 1e-5 = the s2 production targets (1e-11 repaired 35%% of pool walkers in known case c)'); ap.add_argument('--audit_fail', type=float, default=2e-5); ap.add_argument('--share_chunk', type=float, default=0.01)
ap.add_argument('--sign', choices=('lanczos', 'nsum'), default='lanczos'); ap.add_argument('--dE_blocks', type=int, default=50)
ap.add_argument('--guide', choices=('T', 'M0'), default='T'); ap.add_argument('--msign', choices=('marshall', 'B'), default='marshall', help="--guide M0 sign: 'B' = KNOWN CASE m -> sgn Re[w B_0] (psi = P0's state; its moments reproduce B_0's consts)"); ap.add_argument('--share_total', type=float, default=0.002); ap.add_argument('--recheck', type=int, default=200); ap.add_argument('--log_every', type=int, default=20)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); log = lambda m: print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {m}', flush=True)
if a.guide == 'M0' and (a.thetas or a.weights or a.consts_k or a.sign != 'lanczos' or a.save_inputs or a.abs_last): sys.exit('--guide M0 takes no --thetas/--weights/--consts_k/--sign nsum/--save_inputs/--abs_last')
if a.sign == 'nsum' and not a.consts_k: sys.exit('--sign nsum needs --consts_k (alpha_k, E_k of the round)')
import jax
if 'cuda' not in str(jax.devices()[0]).lower() and not os.environ.get('G8_ALLOW_CPU'): sys.exit('no CUDA device; set G8_ALLOW_CPU=1 for a CPU test')
import s3_lib as L, s1_8x8_lib as S1L
T_WALL = time.time(); base = L.Base(a.params, a.consts); th = [t for t in a.thetas.split(',') if t]
if a.guide == 'M0':
    g, inf = L.make_guide('MK', base, mk_alpha=0.0, ratios='twoswap', audit=2, audit_tol=a.audit_tol, rec=False, msign=a.msign); L.install_monitor(g)
    twin, _ = L.make_guide('MK', base, mk_alpha=0.0, ratios='oneswap', rec=False, msign=a.msign) if a.recheck else (None, None)
else:
    g, inf = L.make_guide('T', base, thetas=th, abs_last=a.abs_last, need_inputs=a.save_inputs, ratios='twoswap', audit=2, audit_tol=a.audit_tol, rec=False); L.install_monitor(g)
    twin, _ = L.make_guide('T', base, thetas=th, abs_last=a.abs_last, ratios='oneswap', rec=False) if a.recheck else (None, None)
words = np.load(f'{a.pool}/words.npy', mmap_mode='r'); SUB = np.load(a.subsample) if a.subsample else None
rows = SUB['idx'] if SUB is not None else np.arange(len(words))
if a.limit: rows = rows[:a.limit]
n_all = len(rows); RE = a.row_end or n_all; assert 0 <= a.row_start < RE <= n_all, f'bad row range {a.row_start}:{RE} of {n_all}'; rows = rows[a.row_start:RE]
n = len(rows); log(f'[s3_targets] start {L.device_line()} rows {n} psi = X1 x {len(th)} factors (abs_last {a.abs_last}) params {base.params_sha[:12]} consts {base.consts_sha[:12]}')
mm = lambda name, dt, shp=(): np.lib.format.open_memmap(f'{a.out}/{name}.npy', mode=('r+' if os.path.exists(f'{a.out}/{name}.npy') else 'w+'), dtype=dt, shape=(n,) + shp)
if a.guide == 'M0': cols = dict(EL=mm('EL', np.float64), nbEL=mm('nbEL', np.float64), diag=mm('diag', np.float64), sgn_psi=mm('sgn_psi', np.int8), sgn_rel=mm('sgn_rel', np.int8), lnBre=mm('lnBre', np.float64), nanti=mm('nanti', np.int16), elchk=mm('elchk', np.float64))
else: cols = dict(EL=mm('EL', np.float64), lnpsi_rel=mm('lnpsi_rel', np.float64), sgn_rel=mm('sgn_rel', np.int8), f1=mm('f1', np.float64), T=mm('T', np.float64), lnBre=mm('lnBre', np.float64), nanti=mm('nanti', np.int16))
if a.sign == 'nsum': cols.update(diag=mm('diag', np.float64), sgn_psi=mm('sgn_psi', np.int8))
if a.save_inputs: LR = mm('lr', np.float32, (base.NB,)); SG = mm('sg', np.int8, (base.NB,)); WD = mm('words', np.uint64)
pr = f'{a.out}/progress.json'; done = json.load(open(pr))['done'] if os.path.exists(pr) else 0
if done and a.sign != json.load(open(f'{a.out}/meta.json')).get('sign', 'lanczos'): sys.exit(f'resume with --sign {a.sign} but meta.json has another sign mode')
if done == 0: json.dump(dict(guide_kind=a.guide, sign=a.sign, guide=inf, pool=a.pool, subsample=a.subsample, n=n, row_start=a.row_start, row_end=RE, n_total=n_all, code_sha256={f: L.sha(os.path.join(HERE, f)) for f in ('s3_lib.py', 's3_targets.py', 'gfmc_b2.py', 's2_lib.py', 'pp2_lemma.py', 's1_8x8_lib.py', 'grade_hl.py')}), open(f'{a.out}/meta.json', 'w'), indent=1, default=float)
else: log(f'resume from {done}')
t0 = time.time(); d0 = done; chunk_err = []; rows_new = 0; bad_new = 0; rech = []; k = 0
def abort(msg): log('AUDIT_FAIL ' + msg + '; stopping (exit 7)'); np.save(f'{a.out}/chunk_audit.npy', np.asarray(chunk_err)); sys.exit(7)
for i in range(done, n, a.chunk):
    j = min(n, i + a.chunk); m = j - i; wd = np.asarray(words[rows[i:j]]); X = S1L.unpack_words(wd).astype(np.int8)
    if m < a.chunk and n > a.chunk: X = np.concatenate([X, np.repeat(X[:1], a.chunk - m, 0)])
    o, mon = (L.eval_rows_m0 if a.guide == 'M0' else L.eval_rows)(g, X, twin=twin, recheck_left=a.recheck - len(rech)); chunk_err.append((mon['raw'], mon['n_bad'], mon['post'])); rows_new += m; bad_new += mon['n_bad']
    if mon['post'] > a.audit_fail: abort(f'chunk {i}:{j} post-repair audit {mon["post"]:.2e} > {a.audit_fail:.0e}')
    if mon['n_bad'] / len(X) > a.share_chunk: abort(f'chunk {i}:{j} repaired share {mon["n_bad"] / len(X):.4f} > {a.share_chunk}')
    if rows_new >= 5120 and bad_new / rows_new > a.share_total: abort(f'overall repaired share {bad_new / rows_new:.5f} > {a.share_total}')
    rech += mon['recheck_rel']
    if mon['recheck_rel'] and max(mon['recheck_rel']) > 1e-9: abort(f'one-swap recheck of repaired rows: {max(mon["recheck_rel"]):.2e} > 1e-9')
    if a.sign == 'nsum': o['diag'] = L.diag_of(X, base.BI, base.BJ, base.JB)
    for c, v in cols.items(): v[i:j] = o[c][:m]
    if a.save_inputs:
        lr, sg = L.inputs_at_x(g, len(X)); LR[i:j] = lr[:m]; SG[i:j] = sg[:m]; WD[i:j] = wd
    k += 1
    if k % a.log_every == 0 or j == n:
        for v in cols.values(): v.flush()
        json.dump(dict(done=j, sec=time.time() - t0), open(pr, 'w'))
        log(f'[s3_targets] PROGRESS {j}/{n} rows elapsed {time.time() - t0:.0f}s rows_per_s {(j - d0) / (time.time() - t0):.2f} fallback {g.n_fallback_walkers} max_audit_err {g.max_audit_err:.1e} ' + (f'max elchk {float(np.max(cols["elchk"][:j])):.1e}' if a.guide == 'M0' else f'max|d| {g.max_abs_d.tolist()}'))
for v in cols.values(): v.flush()
ce = np.asarray(chunk_err); np.save(f'{a.out}/chunk_audit.npy', ce); sec = time.time() - t0
EL = np.asarray(cols['EL']); nonfin = int((~np.isfinite(EL)).sum())
summ = dict(n=n, rows_since_resume=rows_new, repaired_share=bad_new / max(1, rows_new), worst_post=float(ce[:, 2].max()) if len(ce) else 0.0, worst_raw=float(ce[:, 0].max()) if len(ce) else 0.0,
            recheck_rows=len(rech), recheck_max_rel=float(max(rech)) if rech else 0.0, nonfinite_EL=nonfin, stats=g.stats())
if a.weights:
    Z = np.load(a.weights); W = Z['W'] if 'W' in Z.files else (Z['Wtr'] + Z['Who'])
    W = np.asarray(W, np.float64)
    if SUB is not None and len(W) != n_all: W = W[SUB['idx']] / SUB['p']
    W = W[:n_all][a.row_start:RE]; W = W / W.sum(); lr_ = 2.0 * np.asarray(cols['lnpsi_rel']); Wk = W * np.exp(lr_ - lr_[W > 0].max()); Wk /= Wk.sum()
    ess = lambda q: float(1.0 / np.sum(q ** 2)); sgn = np.asarray(cols['sgn_rel']); Tx = np.asarray(cols['T'])
    summ.update(kish_ess_W=ess(W), kish_ess_Wk=ess(Wk), ess_share=ess(Wk) / ess(W), E_var_site=float(np.sum(Wk * EL) / 64), born_w_psi_flipped_vs_B0=float(Wk[sgn < 0].sum()), born_w_T_neg=float(Wk[Tx < 0].sum()),
                weights_note='W = Born weights of B_0 on the rows (sum of the split arrays Wtr + Who when given per split), W_k = W |psi/B_0|^2 renormalised')
    if a.consts_k:
        ck = json.load(open(a.consts_k)); ak, Ek = float(ck['alpha']), float(ck['E']); _, u = L.step_k(EL, ak, Ek); neg = u < 0
        summ.update(alpha_k=ak, E_k=Ek, born_w_u_neg=float(Wk[neg].sum()), step_share_u_neg=float(np.sum(Wk[neg] * u[neg] ** 2) / np.sum(Wk * u ** 2)), n_rows_u_neg=int(neg.sum()))
if a.sign == 'nsum':
    tn = time.time(); ck = json.load(open(a.consts_k)); NT = L.nsum_targets(EL, np.asarray(cols['diag']), float(ck['alpha']), float(ck['E']))
    for nm in ('lanczos', 'nsum_on', 'nsum_off'): np.save(f'{a.out}/target_{nm}.npy', NT[nm])
    np.save(f'{a.out}/s_flip.npy', NT['s_flip']); F = NT['s_flip'] < 0
    ns = dict(alpha_k=float(ck['alpha']), E_k=float(ck['E']), n_flip=int(F.sum()), n_ties=NT['n_ties'], n_u_neg=NT['n_u_neg'], n_flip_and_u_neg=int(np.sum(F & (NT['u'] < 0))), n_nonfinite_B=int((~np.isfinite(NT['B'])).sum()))
    if NT['n_ties']: log(f'NSUM_TIES {NT["n_ties"]} rows with E_L == H_xx exactly (kept: s_flip = +1)')
    if a.weights:
        wsel = np.asarray(words[rows]); lnpsi = np.asarray(cols['lnBre']) + np.asarray(cols['lnpsi_rel']); sp = np.asarray(cols['sgn_psi']).astype(np.float64)
        PT = L.pair_terms_words(wsel, lnpsi, sp, F, F, base.BI, base.BJ, base.HW)
        ns.update(L.flipset_dE(Wk, NT['B'], F, PT['C_in'], base.N, n_held_F=PT['n_held_F'], n_held=PT['n_held'], n_bond=PT['n_bond'], nblk=a.dE_blocks))
        ns['born_w_psi_u_neg'] = float(Wk[NT['u'] < 0].sum()); ns['born_w_flip_and_u_neg'] = float(Wk[F & (NT['u'] < 0)].sum())
        full = (PT['n_held'] == PT['n_bond']) & F & (PT['n_bond'] > 0)
        ns.update(n_F_rows_all_nbrs_held=int(full.sum()), closure_max_rel=float(np.max(np.abs(PT['C_held'][full] - NT['B'][full]) / np.maximum(1.0, np.abs(NT['B'][full])))) if full.any() else None,
                  weights_note_nsum='dE: W_k = Born weight of psi_{k-1} (as above); psi_{k-1} -> psi_{k-1} with the whole set s_flip = -1 flipped (not psi_{k-1}|u_k|); pair term only over neighbour pairs both among the evaluated rows')
        log('NSUM dE_site=%.4e(%.1e) dE_1_site=%.4e(%.1e) dE_pair_site=%.4e(%.1e) born_w_F=%.4e(%.1e) n_F=%d share_F_with_flipped_nbr=%.4f bond_coverage_F=%.4e ties=%d' % (
            ns['dE_site'], ns['dE_site_err'], ns['dE_1_site'], ns['dE_1_site_err'], ns['dE_pair_site'], ns['dE_pair_site_err'], ns['born_w_F'], ns['born_w_F_err'], ns['n_F'],
            ns.get('share_F_rows_with_flipped_nbr', float('nan')), ns.get('bond_coverage_F', float('nan')), NT['n_ties']))
        if ns['positive_2sigma']: log('NSUM_DE_POSITIVE dE_site=%.4e err=%.1e (%.1f sigma): flipping the whole neighbour-sum set raises the energy of psi_{k-1} on the pool' % (ns['dE_site'], ns['dE_site_err'], ns['dE'] / max(ns['dE_err'], 1e-300)))
    else: log('NSUM_DE_SKIPPED no --weights: the flip-set energy change needs the Born weights')
    ns['sec_post'] = time.time() - tn; summ['nsum'] = ns
json.dump(summ, open(f'{a.out}/summary.json', 'w'), indent=1, default=float)
log('S3_TARGETS DONE ' + ' '.join(f'{k}={v:.6g}' if isinstance(v, float) else f'{k}={v}' for k, v in summ.items() if k not in ('stats', 'weights_note', 'nsum')))
log(f'COST stage targets wall_s {time.time() - T_WALL:.0f} loop_s {sec:.0f} rows {n - d0} s_per_1000_rows {1000 * sec / max(1, n - d0):.2f} {L.device_line()}')
