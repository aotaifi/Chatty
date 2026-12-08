"""s3_nsum_post.py TARGETS_DIR --consts --consts_k CK.json --weights W.npz --pool POOLDIR [--subsample sub.npz] [--limit n] [--params B0_NPZ] [--out OUT] [--dE_blocks 50]
CPU post-processing that turns a FINISHED s3_targets.py run made with --sign lanczos (no --consts_k needed) into the outputs of --sign nsum (STORAGE 'POOR-START STORED LOOP' AMENDMENT 6),
without a new E_L pass.  Same row set as the targets run: pass the SAME --pool / --subsample / --limit / --params / --consts as it had (checked against its meta.json).
Reads TARGETS_DIR/{EL, lnpsi_rel, sgn_rel, lnBre}.npy, progress.json (must be complete), meta.json, summary.json.
Recomputes per row (all deterministic, the same expressions as s3_targets --sign nsum):
  diag.npy    H_xx = s3_lib.diag_of(X) from the pool words (no network);
  sgn_psi.npy sgn psi_{k-1} = sgn_rel * sgn(B_0), sgn(B_0) = sign Re[w e^{i Im ln B_0(x)}] (TGuide.x_values), ln B_0 from pp2_lemma.logB (one amplitude per row, jax CPU);
              check: max |Re ln B_0 - lnBre| (stored) is reported and must be <= 1e-9;
  s_flip.npy, target_lanczos.npy, target_nsum_on.npy, target_nsum_off.npy (s3_lib.nsum_targets with --consts_k);
  summary.json: the targets run's summary plus the --consts_k keys (alpha_k, E_k, born_w_u_neg, step_share_u_neg, n_rows_u_neg) and 'nsum' (s3_lib.pair_terms_words + flipset_dE:
              dE, dE_1, pair term, jackknife errors, Born weight of the set, share of flipped rows with a flipped held neighbour, bond coverage, closure), as s3_targets --sign nsum writes them.
OUT defaults to TARGETS_DIR (in place; the original summary.json is kept once as summary_lanczos.json, meta.json gets 'nsum_post').  s3_fit then reads OUT with spec 'target'.
Lines: 'NSUM ...', 'NSUM_DE_POSITIVE ...' if dE > 2 sigma, last 'S3_NSUM_POST DONE ...' and 'COST stage nsum_post ...'.  Exit 2 on a row-set or consistency mismatch."""
import os, sys, json, time, shutil, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('tdir'); ap.add_argument('--out', default=''); ap.add_argument('--params', default='/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz')
ap.add_argument('--consts', required=True); ap.add_argument('--consts_k', required=True); ap.add_argument('--weights', required=True); ap.add_argument('--pool', required=True)
ap.add_argument('--subsample', default=''); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--dE_blocks', type=int, default=50); ap.add_argument('--chunk', type=int, default=4096)
a = ap.parse_args(); T0 = time.time(); log = lambda m: print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {m}', flush=True)
def fail(m): log('NSUM_POST_FAIL ' + m); sys.exit(2)
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import s3_lib as L, s1_8x8_lib as S1L, pp2_lemma as PL
import jax; jax.config.update('jax_enable_x64', True)
T = a.tdir; OUT = a.out or T; os.makedirs(OUT, exist_ok=True)
meta = json.load(open(f'{T}/meta.json')); prog = json.load(open(f'{T}/progress.json')); n = int(meta['n'])
if meta.get('sign', 'lanczos') != 'lanczos': fail(f'targets run has sign {meta.get("sign")}, expected lanczos')
if prog['done'] != n: fail(f'targets run incomplete: done {prog["done"]} of {n}')
base = L.Base(a.params, a.consts); gi = meta['guide']
if gi.get('params_sha256') != base.params_sha: fail(f'params_sha256 of the targets run {str(gi.get("params_sha256"))[:12]} != given {base.params_sha[:12]}')
if gi.get('consts_sha256') != base.consts_sha:   # a rewritten consts file with the same numbers (metadata only) is accepted; the numbers must be identical
    if not (float(gi['alpha']) == base.alpha and float(gi['E']) == base.E and complex(*gi['w']) == base.w): fail(f'consts of the targets run (alpha, E, w) differ from {a.consts}')
    log(f'NSUM_POST_NOTE consts file sha {base.consts_sha[:12]} != targets run {str(gi.get("consts_sha256"))[:12]}, numbers (alpha, E, w) identical')
if os.path.abspath(meta['pool']) != os.path.abspath(a.pool) or (meta.get('subsample') or '') != a.subsample:   # e.g. the run's Paderborn paths: the rows are checked below by Re ln B_0 = lnBre
    log(f'NSUM_POST_NOTE pool/subsample paths differ from the targets run ({meta["pool"]} {meta.get("subsample")}); row identity checked by ln|B_0| (<= 1e-9) and the Born-weight keys')
words = np.load(f'{a.pool}/words.npy', mmap_mode='r'); SUB = np.load(a.subsample) if a.subsample else None
rows = SUB['idx'] if SUB is not None else np.arange(len(words))
if a.limit: rows = rows[:a.limit]
if len(rows) != n: fail(f'row count {len(rows)} != targets run n {n} (give the same --limit)')
EL = np.load(f'{T}/EL.npy'); lnrel = np.load(f'{T}/lnpsi_rel.npy'); sgn_rel = np.load(f'{T}/sgn_rel.npy'); lnBre = np.load(f'{T}/lnBre.npy')
wsel = np.asarray(words[rows]).astype(np.uint64)
if os.path.exists(f'{T}/words.npy') and not np.array_equal(np.load(f'{T}/words.npy'), wsel): fail('words.npy of the targets run differ from pool[rows]')
log(f'[s3_nsum_post] start rows {n} targets {T} out {OUT} params {base.params_sha[:12]} consts {base.consts_sha[:12]} consts_k {a.consts_k}')
# ---- per-row recomputation: diag (numpy) and sgn B_0 (one logB per row)
t1 = time.time(); diag = np.empty(n); sB = np.empty(n); dl = 0.0
for i in range(0, n, a.chunk):
    j = min(n, i + a.chunk); X = S1L.unpack_words(wsel[i:j]).astype(np.int8); diag[i:j] = L.diag_of(X, base.BI, base.BJ, base.JB)
    lB = np.asarray(PL.logB(base.p, X.astype(np.float64), dtype='f64'))
    sB[i:j] = np.where(np.real(base.w * np.exp(1j * np.imag(lB))) >= 0, 1.0, -1.0); dl = max(dl, float(np.max(np.abs(np.real(lB) - lnBre[i:j]))))
    if (i // a.chunk) % 20 == 0: log(f'[s3_nsum_post] PROGRESS {j}/{n} rows {time.time() - t1:.0f}s max|Re lnB - lnBre| {dl:.2e}')
sec_rows = time.time() - t1
if not dl <= 1e-9: fail(f'Re ln B_0 recomputed differs from the stored lnBre by {dl:.2e} (> 1e-9): wrong params or rows')
sgn_psi = (sgn_rel.astype(np.float64) * sB).astype(np.int8)
# ---- what s3_targets --sign nsum writes after its pass (same expressions, same order)
summ = json.load(open(f'{T}/summary.json'))
if OUT == T and not os.path.exists(f'{T}/summary_lanczos.json'): shutil.copy2(f'{T}/summary.json', f'{T}/summary_lanczos.json')
np.save(f'{OUT}/diag.npy', diag); np.save(f'{OUT}/sgn_psi.npy', sgn_psi)
Z = np.load(a.weights); W = Z['W'] if 'W' in Z.files else (Z['Wtr'] + Z['Who'])
W = np.asarray(W, np.float64)
if SUB is not None and len(W) != n: W = W[SUB['idx']] / SUB['p']
W = W[:n] / W[:n].sum(); lr_ = 2.0 * np.asarray(lnrel); Wk = W * np.exp(lr_ - lr_[W > 0].max()); Wk /= Wk.sum()
ess = lambda q: float(1.0 / np.sum(q ** 2))
chk = dict(kish_ess_Wk=ess(Wk), E_var_site=float(np.sum(Wk * EL) / 64), born_w_psi_flipped_vs_B0=float(Wk[sgn_rel < 0].sum()))
mism = {k: (v, summ.get(k)) for k, v in chk.items() if k in summ and summ[k] != v}
if mism: fail(f'Born weights differ from the targets run summary (weights file or rows differ): {mism}')
ck = json.load(open(a.consts_k)); ak, Ek = float(ck['alpha']), float(ck['E']); _, u = L.step_k(EL, ak, Ek); neg = u < 0
summ.update(alpha_k=ak, E_k=Ek, born_w_u_neg=float(Wk[neg].sum()), step_share_u_neg=float(np.sum(Wk[neg] * u[neg] ** 2) / np.sum(Wk * u ** 2)), n_rows_u_neg=int(neg.sum()))
tn = time.time(); NT = L.nsum_targets(EL, diag, ak, Ek)
for nm in ('lanczos', 'nsum_on', 'nsum_off'): np.save(f'{OUT}/target_{nm}.npy', NT[nm])
np.save(f'{OUT}/s_flip.npy', NT['s_flip']); F = NT['s_flip'] < 0
ns = dict(alpha_k=ak, E_k=Ek, n_flip=int(F.sum()), n_ties=NT['n_ties'], n_u_neg=NT['n_u_neg'], n_flip_and_u_neg=int(np.sum(F & (NT['u'] < 0))), n_nonfinite_B=int((~np.isfinite(NT['B'])).sum()))
if NT['n_ties']: log(f'NSUM_TIES {NT["n_ties"]} rows with E_L == H_xx exactly (kept: s_flip = +1)')
lnpsi = lnBre + lnrel; sp = sgn_psi.astype(np.float64)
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
ns['sec_post'] = time.time() - tn; summ['nsum'] = ns
summ['nsum_post'] = dict(code_sha256={f: L.sha(os.path.join(HERE, f)) for f in ('s3_nsum_post.py', 's3_lib.py')}, targets_dir=os.path.abspath(T), consts_k=os.path.abspath(a.consts_k), weights=os.path.abspath(a.weights),
                         max_abs_ReLnB_minus_lnBre=dl, sec_rows=sec_rows, born_check=chk)
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1, default=float)
if OUT == T: meta['nsum_post'] = summ['nsum_post']; json.dump(meta, open(f'{T}/meta.json', 'w'), indent=1, default=float)
log(f'S3_NSUM_POST DONE n={n} n_flip={ns["n_flip"]} dE_site={ns["dE_site"]:.4e} err={ns["dE_site_err"]:.1e} positive_2sigma={ns["positive_2sigma"]} max|ReLnB-lnBre|={dl:.2e}')
log(f'COST stage nsum_post wall_s {time.time() - T0:.0f} rows {n} s_per_1000_rows {1000 * (time.time() - T0) / max(1, n):.3f} logB+diag_s {sec_rows:.1f} host {os.uname().nodename}')
