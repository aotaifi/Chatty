"""s1_mixed_check.py: mixed f32/f64 pool targets (PLAN.md 'MIXED f32/f64 POOL TARGETS, REGISTERED').  Based on s1_f32_check.py (same rows, same bars).
usage: JAX_DEFAULT_MATMUL_PRECISION=highest python s1_mixed_check.py TARGETS_DIR OUTDIR [--chunk 500] [--ntime 100000]
Mixed path: lemma in float32 (one_swap_ratios 'f32' kernel _one_j, TF32 off), host post-processing in float64 (production code: inputs_from_lemma, D0, c1).  Per row u_f32 = 1 + alpha (E_L - E) and
e = 1e-5 |alpha| sum_b |H_b r_b| / |u_f32| (b over anti-aligned bonds); rows with |u_f32| < 0.05 or e > 1e-3 (or non-finite) are recomputed with the full f64 lemma path (exactly s1_targets.py: one_swap_ratios 'f64', same host code).
Part 1: the 6999 registered rows (5000 drawn with Wtr seed 20261130 + 2000 smallest |u|): bars (a) Wtr-weighted rms(c1_mixed - c1_f64) <= 6e-4 (kill > 2e-3), (b) sgn(M1) (sx) agrees on all rows vs the f64 rerun, (c) |d| <= 1e-2 on >= 99.9% of rows;
  recompute gate: recomputed rows equal the stored pure-f64 values (u rel <= 1e-10, sg identical).
Part 2: f32-only pass on all rows of TARGETS_DIR (u_f32, e): f64 fraction on the full set.
Part 3: end-to-end timing on --ntime random rows (seed 1): pure f64 loop vs mixed loop (f32 pass + f64 recompute of the flagged rows), each including host post-processing; also their c1 agreement.
Prints 'MIXED_CHECK VERDICT ...' and writes OUTDIR/result.json, rows.npz, full_flags.npz."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_8x8_lib as S
import pp2_lemma as PL
import jax, jax.numpy as jnp

ap = argparse.ArgumentParser(); ap.add_argument('targets'); ap.add_argument('out'); ap.add_argument('--chunk', type=int, default=500); ap.add_argument('--ntime', type=int, default=100000)
ap.add_argument('--ndraw', type=int, default=5000); ap.add_argument('--ncanc', type=int, default=2000); ap.add_argument('--seed', type=int, default=20261130)
ap.add_argument('--u_cut', type=float, default=0.05); ap.add_argument('--e_cut', type=float, default=1e-3); ap.add_argument('--e_coef', type=float, default=1e-5); ap.add_argument('--skip_full', action='store_true')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); D = a.targets; CH = a.chunk
T0 = time.time(); log = lambda m: print(f'[mixed {time.time() - T0:6.1f}s] {m}', flush=True)
assert os.environ.get('JAX_DEFAULT_MATMUL_PRECISION') == 'highest', 'TF32 must be off: set JAX_DEFAULT_MATMUL_PRECISION=highest'
L = lambda k, mm=None: np.load(f'{D}/{k}.npy', mmap_mode=mm)
meta = json.load(open(f'{D}/meta.json')); n = meta['n']; c1 = L('c1'); ho = L('ho'); chain = L('chain'); src = L('src'); lnB = L('lnB'); words = L('words')
zp = np.load(meta['pool']); betas = zp['betas']; del zp
m_d = {int(k): v for k, v in meta['px_decade_counts'].items()}; dec = S.decades_of(lnB, chain, meta['med2lnB'])
Wtr, _ = S.fn_weights(lnB, chain, betas, dec, c1, ~ho, src, m_d); Who, _ = S.fn_weights(lnB, chain, betas, dec, c1, ho, src, m_d)
Wrow = np.maximum(Wtr, Who)
rng = np.random.default_rng(a.seed)
idx_draw = np.sort(rng.choice(n, a.ndraw, replace=False, p=Wtr))
idx_canc = np.sort(np.argsort(c1, kind='stable')[:a.ncanc])
idx = np.unique(np.concatenate([idx_draw, idx_canc])); tag_draw = np.isin(idx, idx_draw); tag_canc = np.isin(idx, idx_canc); M = len(idx)
log(f'rows: draw {len(idx_draw)} canc {len(idx_canc)} union {M}; n total {n}; chunk {CH}; devices {jax.devices()}; matmul precision {os.environ["JAX_DEFAULT_MATMUL_PRECISION"]}')
alpha, E, w = S.load_consts(); p = S.load_B0(); P32 = p.cast('f32'); P64 = p.cast('f64')
BI, BJ, HW = S.BI, S.BJ, S.HW


def lemma(dtype, X):
    """lemma on rows X (m, 64) +-1 in chunks of CH (padded by repeating the last row: one compiled shape), outputs as complex128 numpy"""
    pc = P32 if dtype == 'f32' else P64; rd = jnp.float32 if dtype == 'f32' else jnp.float64; lBs, rs = [], []
    for i in range(0, len(X), CH):
        Xc = X[i:i + CH]; m = len(Xc)
        if m < CH: Xc = np.concatenate([Xc, np.repeat(Xc[-1:], CH - m, 0)])
        o = PL._one_j(pc, jnp.asarray(Xc, rd)); lBs.append(np.asarray(o[0])[:m].astype(np.complex128)); rs.append(np.asarray(o[1])[:m].astype(np.complex128))
    return np.concatenate(lBs), np.concatenate(rs)


def post(X, lB, r, m1):
    """host float64 post-processing (production code); returns dict incl. u, sx and the predicted f32 error e"""
    lr, sg, nclip = S.inputs_from_lemma(X, lB, r, m1); D0 = S.D0_of(X); c1_, EL, u = S.c1_from_inputs(lr, sg, D0, alpha, E)
    valid = X[:, BI] != X[:, BJ]; hr = (valid * np.abs(HW)[None, :] * np.abs(r)).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'): e = a.e_coef * abs(alpha) * hr / np.abs(u)
    return dict(lr=lr, sg=sg, c1=c1_, EL=EL, u=u, e=e, sx=m1.sx(lB))


def flagged(R):
    au = np.abs(R['u']); fu = au < a.u_cut; fe = R['e'] > a.e_cut; bad = ~(np.isfinite(R['u']) & np.isfinite(R['e']) & np.isfinite(R['c1']))
    return fu | fe | bad, fu, fe


def mixed(X, m1_32, m1_64, tm=None):
    """mixed path on rows X: f32 lemma on all, f64 lemma on flagged rows.  returns result dict (f64 values on flagged rows), flag arrays"""
    t = time.perf_counter(); lB, r = lemma('f32', X); R = post(X, lB, r, m1_32); t32 = time.perf_counter() - t
    fl, fu, fe = flagged(R); t = time.perf_counter()
    if fl.any():
        k = np.nonzero(fl)[0]; lB6, r6 = lemma('f64', X[k]); R6 = post(X[k], lB6, r6, m1_64)
        for key in ('lr', 'sg', 'c1', 'EL', 'u', 'e', 'sx'): R[key][k] = R6[key]
    t64 = time.perf_counter() - t
    if tm is not None: tm['t32'] += t32; tm['t64'] += t64
    return R, fl, fu, fe


res = dict(targets=D, chunk=CH, e_coef=a.e_coef, e_cut=a.e_cut, u_cut=a.u_cut, device=str(jax.devices()), matmul_precision=os.environ['JAX_DEFAULT_MATMUL_PRECISION'], seed=a.seed)
# ------------------------------------------------------------------------------------------------ part 1: the 6999 registered rows
X = S.unpack_words(words[idx]).astype(np.float64); lr_st = L('lr', 'r')[idx]; sg_st = L('sg', 'r')[idx]; c1_st = c1[idx]; EL_st = L('EL')[idx]
mA, mB, mC = S.M1SignLocal(p, w), S.M1SignLocal(p, w), S.M1SignLocal(p, w)
lB64, r64 = lemma('f64', X); R64 = post(X, lB64, r64, mA)
ctrl = dict(c1_maxdiff=float(np.abs(R64['c1'] - c1_st).max()), sg_diff_entries=int((R64['sg'] != sg_st).sum()), lr_maxdiff=float(np.abs(R64['lr'] - lr_st).max()))
log(f'f64 rerun vs stored: {ctrl}')
Rm, fl, fu, fe = mixed(X, mB, mC)
d = Rm['c1'] - c1_st; ad = np.abs(d); wt = Wtr[idx]; wr = Wrow[idx]
rms_draw = float(np.sqrt(np.mean(d[tag_draw] ** 2))); rms_canc = float(np.sqrt(np.mean(d[tag_canc] ** 2))); rms_union_w = float(np.sqrt(np.sum(wt * d ** 2) / wt.sum()))
sxd = Rm['sx'] != R64['sx']; sgd = (Rm['sg'] != R64['sg']).any(1); frac_c = float(np.mean(ad <= 1e-2)); dmax = float(ad.max())
kill_sign = bool(sxd[wr > 1e-6].any()); kill_a = rms_draw > 2e-3; pass_a = rms_draw <= 6e-4; pass_b = not bool(sxd.any()); pass_c = frac_c >= 0.999
# recompute gate: flagged rows vs the stored pure-f64 values
k = np.nonzero(fl)[0]; u_st = 1.0 + alpha * (EL_st - E)
rel_u = np.abs(Rm['u'][k] - u_st[k]) / np.abs(u_st[k]); relmax = float(rel_u.max()) if len(k) else 0.0
sg_rec_diff = int((Rm['sg'][k] != sg_st[k]).sum()); lr_rec_diff = float(np.abs(Rm['lr'][k] - lr_st[k]).max()) if len(k) else 0.0; c1_rec_diff = float(np.abs(Rm['c1'][k] - c1_st[k]).max()) if len(k) else 0.0
pass_rec = bool(relmax <= 1e-10 and sg_rec_diff == 0)
verdict = 'KILL' if (kill_a or kill_sign) else ('PASS' if (pass_a and pass_b and pass_c and pass_rec) else 'FAIL')
dec_idx = dec[idx]; bydec = {}
for dd in np.unique(dec_idx):
    m = dec_idx == dd
    bydec[int(dd)] = dict(n=int(m.sum()), rms=float(np.sqrt(np.mean(d[m] ** 2))), maxabs=float(ad[m].max()), n_f64=int((fl & m).sum()), frac_f64=float((fl & m).mean() if False else (fl[m]).mean()), n_canc=int((m & tag_canc).sum()),
                          rms_draw=(float(np.sqrt(np.mean(d[m & tag_draw] ** 2))) if (m & tag_draw).any() else None), rms_c1_f64=float(np.sqrt(np.mean(c1_st[m] ** 2))))
# the unflagged rows alone (what the f32 path really delivered)
nf = ~fl; d_nf = d[nf]; rms_nf = float(np.sqrt(np.mean(d_nf ** 2))); max_nf = float(np.abs(d_nf).max())
worst = np.argsort(-ad)[:10]
wl = [dict(row=int(idx[q]), abs_u=float(np.exp(c1_st[q])), decade=int(dec_idx[q]), d=float(d[q]), e_pred=float(Rm['e'][q]), flagged=bool(fl[q]), Wrow=float(wr[q]), canc=bool(tag_canc[q]), sx_differs=bool(sxd[q])) for q in worst]
# error-model check: on rows NOT flagged, |d| vs e (f32 run alone)
lB32, r32 = lemma('f32', X); R32 = post(X, lB32, r32, S.M1SignLocal(p, w)); d32 = np.abs(R32['c1'] - c1_st); e32 = R32['e']
res.update(part1=dict(verdict=verdict, M=M, n_draw=int(tag_draw.sum()), n_canc=int(tag_canc.sum()), rms_draw=rms_draw, rms_canc=rms_canc, rms_union_Wtr=rms_union_w, max_abs=dmax, frac_le_1e2=frac_c, n_sx_diff=int(sxd.sum()), n_rows_sg_diff=int(sgd.sum()),
          bars=dict(a_pass=pass_a, b_pass=pass_b, c_pass=pass_c, kill_a=kill_a, kill_sign=kill_sign, rec_pass=pass_rec),
          recompute_gate=dict(n_recomputed=int(len(k)), max_rel_u=relmax, sg_diff_entries=sg_rec_diff, max_lr_diff=lr_rec_diff, max_c1_diff=c1_rec_diff),
          f64_frac=dict(union=float(fl.mean()), draw=float(fl[tag_draw].mean()), canc=float(fl[tag_canc].mean()), n_by_u_only=int((fu & ~fe).sum()), n_by_e_only=int((fe & ~fu).sum()), n_both=int((fu & fe).sum())),
          unflagged=dict(n=int(nf.sum()), rms=rms_nf, max_abs=max_nf, n_draw=int((nf & tag_draw).sum()), rms_draw=float(np.sqrt(np.mean(d[nf & tag_draw] ** 2)))),
          err_model=dict(f32only_max_abs_d_over_e_on_unflagged=float(np.max(d32[nf] / np.maximum(e32[nf], 1e-300))), f32only_n_unflagged_with_d_gt_1e2=int((d32[nf] > 1e-2).sum())),
          control_f64_rerun=ctrl, by_decade=bydec, worst10=wl))
np.savez(f'{a.out}/rows.npz', idx=idx, tag_draw=tag_draw, tag_canc=tag_canc, c1_f64=c1_st, c1_mixed=Rm['c1'], c1_f32=R32['c1'], flagged=fl, e_f32=e32, u_f32=R32['u'], sx64=R64['sx'], sxm=Rm['sx'], Wtr=wt, Wrow=wr, dec=dec_idx)
json.dump(res, open(f'{a.out}/result.json', 'w'), indent=1)
log(f"(a) rms draw {rms_draw:.3e} (bar 6e-4, kill 2e-3); canc {rms_canc:.3e}; union Wtr-weighted {rms_union_w:.3e}; unflagged rows rms {rms_nf:.3e} max {max_nf:.3e}")
log(f'(b) sx differs on {int(sxd.sum())} rows; rows with sg differing {int(sgd.sum())}')
log(f'(c) frac |d| <= 1e-2: {frac_c:.5f}, max|d| {dmax:.3e}')
log(f"recompute gate: {len(k)} rows recomputed; max rel u vs stored f64 {relmax:.3e}; sg entries differing {sg_rec_diff}; max |lr diff| {lr_rec_diff:.3e}; max |c1 diff| {c1_rec_diff:.3e}")
log(f"f64 fraction on test rows: union {fl.mean():.4f} draw {fl[tag_draw].mean():.4f} canc {fl[tag_canc].mean():.4f}")
for kk, v in bydec.items(): log(f'decade {kk:3d}: n {v["n"]:5d} rms {v["rms"]:.3e} max {v["maxabs"]:.3e} f64 {v["frac_f64"]:.3f} (canc {v["n_canc"]})')
for q in wl: log(f'worst: |u| {q["abs_u"]:.3e} decade {q["decade"]} d {q["d"]:.3e} e_pred {q["e_pred"]:.2e} flagged {q["flagged"]} Wrow {q["Wrow"]:.2e}')
print(f'MIXED_CHECK PART1 VERDICT {verdict} rms_draw={rms_draw:.3e} frac_le_1e-2={frac_c:.5f} sx_diff={int(sxd.sum())} rec_rel_u={relmax:.2e} sg_rec_diff={sg_rec_diff} f64_frac_union={fl.mean():.4f} f64_frac_draw={fl[tag_draw].mean():.4f}', flush=True)

# ------------------------------------------------------------------------------------------------ part 2: f32-only pass on all rows
if not a.skip_full:
    u_all = np.zeros(n); e_all = np.zeros(n); t = time.time(); m1 = S.M1SignLocal(p, w)
    for i in range(0, n, CH):
        j = min(n, i + CH); Xc = S.unpack_words(words[i:j]).astype(np.float64); lB, r = lemma('f32', Xc); R = post(Xc, lB, r, m1); u_all[i:j] = R['u']; e_all[i:j] = R['e']
        if (i // CH) % 200 == 0: log(f'PROGRESS full f32 pass {j}/{n} ({time.time() - t:.0f}s)')
    au = np.abs(u_all); fu_all = au < a.u_cut; fe_all = e_all > a.e_cut; bad = ~(np.isfinite(u_all) & np.isfinite(e_all)); fl_all = fu_all | fe_all | bad
    Wt = Wtr + Who
    res['part2_full'] = dict(n=n, f64_frac=float(fl_all.mean()), n_f64=int(fl_all.sum()), frac_u_lt_cut=float(fu_all.mean()), frac_e_gt_cut=float(fe_all.mean()), n_nonfinite=int(bad.sum()), frac_by_u_only=float((fu_all & ~fe_all).mean()), frac_by_e_only=float((fe_all & ~fu_all).mean()),
                             frac_tail=float(fl_all[src == 0].mean()), frac_bulk=float(fl_all[src == 1].mean()), W_share_flagged_train=float(Wtr[fl_all].sum()), W_share_flagged_ho=float(Who[fl_all].sum()), wall_s=time.time() - t,
                             by_decade={int(dd): dict(n=int((dec == dd).sum()), frac=float(fl_all[dec == dd].mean())) for dd in np.unique(dec)})
    np.savez_compressed(f'{a.out}/full_flags.npz', u_f32=u_all.astype(np.float32), e=e_all.astype(np.float32), flagged=fl_all)
    json.dump(res, open(f'{a.out}/result.json', 'w'), indent=1)
    log(f"f64 fraction on all {n} rows: {fl_all.mean():.4f} (|u|<{a.u_cut}: {fu_all.mean():.4f}, e>{a.e_cut}: {fe_all.mean():.4f}); tail {fl_all[src == 0].mean():.4f} bulk {fl_all[src == 1].mean():.4f}; W-share of flagged rows: train {Wtr[fl_all].sum():.3e} ho {Who[fl_all].sum():.3e}")

# ------------------------------------------------------------------------------------------------ part 3: end-to-end timing on random rows
rt = np.sort(np.random.default_rng(1).choice(n, min(a.ntime, n), replace=False)); XT = S.unpack_words(words[rt]).astype(np.float64); nt = len(rt)
w0 = XT[:CH]; lemma('f64', w0); lemma('f32', w0); jax.block_until_ready(PL._one_j(P64, jnp.asarray(w0, jnp.float64)))   # compile both
m64 = S.M1SignLocal(p, w); t = time.perf_counter(); c1_64 = np.zeros(nt); u_64 = np.zeros(nt); sg_64 = np.zeros((nt, S.NB), np.int8); sx_64 = np.zeros(nt, np.int8)
for i in range(0, nt, CH):
    Xc = XT[i:i + CH]; lB, r = lemma('f64', Xc); R = post(Xc, lB, r, m64); c1_64[i:i + CH] = R['c1']; u_64[i:i + CH] = R['u']; sg_64[i:i + CH] = R['sg']; sx_64[i:i + CH] = R['sx']
t_f64 = time.perf_counter() - t; log(f'timing f64: {nt} rows {t_f64:.1f}s = {nt / t_f64:.0f} rows/s (end to end: lemma + host post)')
m32, m64b = S.M1SignLocal(p, w), S.M1SignLocal(p, w); tm = dict(t32=0.0, t64=0.0); c1_m = np.zeros(nt); u_m = np.zeros(nt); sx_m = np.zeros(nt, np.int8); fl_t = np.zeros(nt, bool); sg_m = np.zeros((nt, S.NB), np.int8)
# the mixed path as a deployment would run it: f32 pass over a block, then ONE f64 batch for the block's flagged rows (BLK rows per block so the f64 batches are full)
BLK = 20 * CH; t = time.perf_counter()
for i in range(0, nt, BLK):
    Xc = XT[i:i + BLK]; R, fl_b, _, _ = mixed(Xc, m32, m64b, tm); c1_m[i:i + BLK] = R['c1']; u_m[i:i + BLK] = R['u']; sx_m[i:i + BLK] = R['sx']; fl_t[i:i + BLK] = fl_b; sg_m[i:i + BLK] = R['sg']
t_mix = time.perf_counter() - t
dd = c1_m - c1_64; kk = np.nonzero(fl_t)[0]
res['part3_timing'] = dict(n_rows=nt, t_f64_s=t_f64, t_mixed_s=t_mix, t_mixed_f32_part_s=tm['t32'], t_mixed_f64_part_s=tm['t64'], net_factor_measured=t_f64 / t_mix, f64_frac_on_timing_rows=float(fl_t.mean()), rows_per_s_f64=nt / t_f64, rows_per_s_mixed=nt / t_mix,
                           f32_rows_per_s_incl_host=nt / tm['t32'], net_factor_at_full_frac_computed=(None if a.skip_full else (t_f64 / nt) / (tm['t32'] / nt + res['part2_full']['f64_frac'] * (t_f64 / nt))),
                           agreement=dict(rms_plain=float(np.sqrt(np.mean(dd ** 2))), max_abs=float(np.abs(dd).max()), frac_le_1e2=float(np.mean(np.abs(dd) <= 1e-2)), n_sx_diff=int((sx_m != sx_64).sum()), n_rows_sg_diff=int((sg_m != sg_64).any(1).sum()),
                                          recomputed_max_rel_u=(float((np.abs(u_m[kk] - u_64[kk]) / np.abs(u_64[kk])).max()) if len(kk) else 0.0)))
res['wall_s'] = time.time() - T0; res['code_sha256'] = S.sha256(os.path.abspath(__file__)); res['lib_sha256'] = S.sha256(S.__file__)
json.dump(res, open(f'{a.out}/result.json', 'w'), indent=1)
P3 = res['part3_timing']; log(f"timing mixed: {nt} rows {t_mix:.1f}s (f32 part {tm['t32']:.1f}s, f64 part {tm['t64']:.1f}s, f64 fraction {fl_t.mean():.4f}); NET FACTOR measured {P3['net_factor_measured']:.2f}x; agreement {P3['agreement']}")
print(f"MIXED_CHECK VERDICT {verdict} rms_draw={rms_draw:.3e} frac_le_1e-2={frac_c:.5f} sx_diff={int(sxd.sum())} rec_rel_u={relmax:.2e} f64_frac_test={fl.mean():.4f} f64_frac_full={res.get('part2_full', {}).get('f64_frac', float('nan')):.4f} net_factor={P3['net_factor_measured']:.2f}", flush=True)
sys.exit(0)
