"""s1_f32_check.py: does the 8x8 pool target build survive the f32 lemma?  (PLAN.md 'PI task 2026-11-30: 10x faster tests', step 1b)
usage: python s1_f32_check.py TARGETS_DIR OUTDIR [--chunk 250] [--guard2 1e-3]
Truth = the f64 targets on disk (TARGETS_DIR = r8x8_stage1/S1/targets).  Rows (pre-registered): 5000 drawn with the S1 TRAINING weights Wtr (fixed seed, without replacement) + the 2000 rows with the smallest |u| = e^{c1} (all rows).
What is f32 (variant A): pp2_lemma.one_swap_ratios(p, X, 'f32', return_logB=True): params complex64, X float32, the whole lemma (per-image O(N^3) part and one-swap updates) in float32/complex64.
Everything after the lemma is the production code in float64 on the host: the f32 outputs (lB, r) are upcast to complex128, then S.inputs_from_lemma (ln|r|, M1 sign, GUARD 1e-8), D0, E_L = D0 + sum_b H_b s_b rho_b accumulated in float64, c1.
Variant A2 = A with M1SignLocal.GUARD = --guard2 (rows whose sign margin is below it recompute the endpoint sign from the direct f64 logB): sign agreement only.
Control: the f64 lemma rerun on the same rows must reproduce the stored c1 (and sg) to 1e-9; it also supplies the f64 sgn(M1) per row (sx), which the targets do not store.
Bars (written by the lead before the run): PASS (a) W-weighted rms(c1_f32 - c1_f64) <= 6e-4, (b) sx agrees on all rows, (c) max|d| <= 1e-2 on >= 99.9% of rows.  KILL: (a) > 2e-3 or any sx differs on a row with W-share > 1e-6.
(a) = sqrt(mean d^2) over the 5000 W-drawn rows (an importance sample of W: the estimate of the W-weighted rms); also printed: Wtr-normalised rms over the union (rows with Wtr = 0 dropped) and the rms of the 2000 cancellation rows alone.
Prints 'F32_CHECK VERDICT PASS|KILL|FAIL ...' and writes OUTDIR/result.json, rows.npz."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_8x8_lib as S
import pp2_lemma as PL
import jax, jax.numpy as jnp

ap = argparse.ArgumentParser(); ap.add_argument('targets'); ap.add_argument('out'); ap.add_argument('--chunk', type=int, default=250); ap.add_argument('--guard2', type=float, default=1e-3)
ap.add_argument('--ndraw', type=int, default=5000); ap.add_argument('--ncanc', type=int, default=2000); ap.add_argument('--seed', type=int, default=20261130)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); D = a.targets
T0 = time.time(); log = lambda m: print(f'[f32check {time.time() - T0:6.1f}s] {m}', flush=True)
L = lambda k, mm=None: np.load(f'{D}/{k}.npy', mmap_mode=mm)
meta = json.load(open(f'{D}/meta.json')); n = meta['n']; c1 = L('c1'); ho = L('ho'); chain = L('chain'); src = L('src'); lnB = L('lnB'); words = L('words')
zp = np.load(meta['pool']); betas = zp['betas']; del zp
m_d = {int(k): v for k, v in meta['px_decade_counts'].items()}; dec = S.decades_of(lnB, chain, meta['med2lnB'])
Wtr, _ = S.fn_weights(lnB, chain, betas, dec, c1, ~ho, src, m_d); Who, _ = S.fn_weights(lnB, chain, betas, dec, c1, ho, src, m_d)
Wrow = np.maximum(Wtr, Who)          # a row's share of its own (train or held-out) weight set
rng = np.random.default_rng(a.seed)
idx_draw = np.sort(rng.choice(n, a.ndraw, replace=False, p=Wtr))
idx_canc = np.sort(np.argsort(c1, kind='stable')[:a.ncanc])
idx = np.unique(np.concatenate([idx_draw, idx_canc])); tag_draw = np.isin(idx, idx_draw); tag_canc = np.isin(idx, idx_canc); M = len(idx)
log(f'rows: draw {len(idx_draw)} canc {len(idx_canc)} union {M}; |u| of canc rows max {np.exp(c1[idx_canc]).max():.3e}; Wtr on draw: Kish ESS of Wtr {1 / np.sum(Wtr ** 2):.0f}; canc rows: Wrow sum {Wrow[idx_canc].sum():.3e}')
alpha, E, w = S.load_consts(); p = S.load_B0(); X = S.unpack_words(words[idx]).astype(np.float64)
lr_st = L('lr', 'r')[idx]; sg_st = L('sg', 'r')[idx]; c1_st = c1[idx]; EL_st = L('EL')[idx]


def run(dtype, guard, chunk):
    m1 = S.M1SignLocal(p, w); m1.GUARD = guard; rd = jnp.float64 if dtype == 'f64' else jnp.float32
    pc = p.cast(dtype); outs_lB, outs_r = [], []; tk = 0.0; nt = 0
    for i in range(0, M, chunk):
        Xc = jnp.asarray(X[i:i + chunk], rd); t = time.perf_counter(); o = PL._one_j(pc, Xc); jax.block_until_ready(o); dt = time.perf_counter() - t
        if i > 0 and len(Xc) == chunk: tk += dt; nt += len(Xc)          # first chunk = compile
        outs_lB.append(np.asarray(o[0]).astype(np.complex128)); outs_r.append(np.asarray(o[1]).astype(np.complex128))
    lB = np.concatenate(outs_lB); r = np.concatenate(outs_r)
    lr, sg, nclip = S.inputs_from_lemma(X, lB, r, m1); D0 = S.D0_of(X); c1_, EL, u = S.c1_from_inputs(lr, sg, D0, alpha, E); sx = m1.sx(lB)
    marg = np.abs(np.real(m1.w * np.exp(1j * np.imag(lB))))
    return dict(lB=lB, r=r, lr=lr, sg=sg, c1=c1_, EL=EL, u=u, sx=sx, marg=marg, nclip=nclip, kernel_calls_per_s=(nt / tk if tk > 0 else float('nan')), n_fallback=m1.n_fallback, n_checked=m1.n_checked)


R64 = run('f64', 1e-8, a.chunk); log(f"f64 rerun: kernel {R64['kernel_calls_per_s']:.0f} calls/s; max|c1 - stored| {np.abs(R64['c1'] - c1_st).max():.2e}; sg differs on {int((R64['sg'] != sg_st).sum())} entries; max|lr - stored| {np.abs(R64['lr'] - lr_st).max():.2e}")
ctrl = dict(c1_maxdiff=float(np.abs(R64['c1'] - c1_st).max()), sg_diff_entries=int((R64['sg'] != sg_st).sum()))
R32 = run('f32', 1e-8, a.chunk); log(f"f32 A: kernel {R32['kernel_calls_per_s']:.0f} calls/s")
R32b = run('f32', a.guard2, a.chunk)
d = R32['c1'] - c1_st; d2 = R32b['c1'] - c1_st; ad = np.abs(d)
wr = Wrow[idx]; wt = Wtr[idx]
rms_draw = float(np.sqrt(np.mean(d[tag_draw] ** 2))); rms_canc = float(np.sqrt(np.mean(d[tag_canc] ** 2)))
ww = wt[tag_draw | (wt > 0)]; rms_union_w = float(np.sqrt(np.sum(wt * d ** 2) / wt.sum())) if wt.sum() > 0 else float('nan')
# (b) signs
sxd = R32['sx'] != R64['sx']; sxd2 = R32b['sx'] != R64['sx']; sgd = (R32['sg'] != R64['sg']).any(1); sgd2 = (R32b['sg'] != R64['sg']).any(1)
frac_c = float(np.mean(ad <= 1e-2)); dmax = float(ad.max())
# expected number of sx flips on all n rows from the margin: P(margin < eps) with eps = f32 error of Im lB (measured as the max |dIm lB|)
dph = np.abs(np.imag(R32['lB']) - np.imag(R64['lB'])); dph = np.minimum(dph, 2 * np.pi - dph)
dec_idx = dec[idx]; udec = np.unique(dec_idx)
bydec = {}
for dd in udec:
    m = dec_idx == dd; bydec[int(dd)] = dict(n=int(m.sum()), rms=float(np.sqrt(np.mean(d[m] ** 2))), maxabs=float(ad[m].max()), n_canc=int((m & tag_canc).sum()), rms_draw=(float(np.sqrt(np.mean(d[m & tag_draw] ** 2))) if (m & tag_draw).any() else None), rms_c1_f64=float(np.sqrt(np.mean(c1_st[m] ** 2))))
worst = np.argsort(-ad)[:10]
wl = [dict(row=int(idx[k]), abs_u=float(np.exp(c1_st[k])), decade=int(dec_idx[k]), c1_f64=float(c1_st[k]), c1_f32=float(R32['c1'][k]), d=float(d[k]), Wrow=float(wr[k]), src=int(src[idx[k]]), canc=bool(tag_canc[k]), sx_differs=bool(sxd[k])) for k in worst]
kill_sign = bool(sxd[wr > 1e-6].any()); kill_a = rms_draw > 2e-3
pass_a = rms_draw <= 6e-4; pass_b = not bool(sxd.any()); pass_c = frac_c >= 0.999
verdict = 'KILL' if (kill_a or kill_sign) else ('PASS' if (pass_a and pass_b and pass_c) else 'FAIL')
# f32 error in E_L relative to its scale, and where |d| comes from
relEL = np.abs(R32['EL'] - EL_st) / np.maximum(np.abs(EL_st - E), 1e-300)
res = dict(verdict=verdict, M=M, n_draw=int(tag_draw.sum()), n_canc=int(tag_canc.sum()), rms_draw=rms_draw, rms_canc=rms_canc, rms_union_Wtr=rms_union_w, rms_all7000_plain=float(np.sqrt(np.mean(d ** 2))), max_abs=dmax, frac_le_1e2=frac_c,
           frac_le_1e2_draw=float(np.mean(ad[tag_draw] <= 1e-2)), frac_le_1e2_canc=float(np.mean(ad[tag_canc] <= 1e-2)), n_sx_diff=int(sxd.sum()), n_sx_diff_A2=int(sxd2.sum()), n_rows_sg_diff=int(sgd.sum()), n_rows_sg_diff_A2=int(sgd2.sum()),
           sx_diff_Wrow=[float(x) for x in wr[sxd]], sg_diff_Wrow=[float(x) for x in wr[sgd]], rms_draw_A2=float(np.sqrt(np.mean(d2[tag_draw] ** 2))), rms_canc_A2=float(np.sqrt(np.mean(d2[tag_canc] ** 2))), max_abs_A2=float(np.abs(d2).max()),
           bars=dict(a_pass=pass_a, b_pass=pass_b, c_pass=pass_c, kill_a=kill_a, kill_sign=kill_sign), control_f64_rerun=ctrl, max_dImlB_f32=float(dph.max()), median_dImlB_f32=float(np.median(dph)),
           min_margin_f64=float(R64['marg'].min()), n_margin_below_1em4=int((R64['marg'] < 1e-4).sum()), n_margin_below_1em3=int((R64['marg'] < 1e-3).sum()), n_fallback_A=R32['n_fallback'], n_fallback_A2=R32b['n_fallback'], n_checked=R32['n_checked'],
           relEL_median=float(np.median(relEL)), relEL_max=float(relEL.max()), by_decade=bydec, worst10=wl,
           kernel_calls_per_s=dict(f64=R64['kernel_calls_per_s'], f32=R32['kernel_calls_per_s'], chunk=a.chunk), device=str(jax.devices()), seed=a.seed, targets=D,
           code_sha256=S.sha256(os.path.abspath(__file__)), lib_sha256=S.sha256(S.__file__), wall_s=time.time() - T0)
json.dump(res, open(f'{a.out}/result.json', 'w'), indent=1)
np.savez(f'{a.out}/rows.npz', idx=idx, tag_draw=tag_draw, tag_canc=tag_canc, c1_f64=c1_st, c1_f32=R32['c1'], c1_f32_A2=R32b['c1'], sx64=R64['sx'], sx32=R32['sx'], sx32_A2=R32b['sx'], Wtr=wt, Wrow=wr, dec=dec_idx, marg=R64['marg'], EL32=R32['EL'], EL64=EL_st)
log(f'(a) rms draw {rms_draw:.3e} (bar 6e-4, kill 2e-3); canc {rms_canc:.3e}; union Wtr-weighted {rms_union_w:.3e}')
log(f'(b) sx differs on {int(sxd.sum())} rows (A2 guard {a.guard2:g}: {int(sxd2.sum())}); rows with any s(x)s(y_b) differing {int(sgd.sum())} (A2 {int(sgd2.sum())})')
log(f'(c) frac |d| <= 1e-2: {frac_c:.5f}, max|d| {dmax:.3e}; A2 rms draw {res["rms_draw_A2"]:.3e}')
for k, v in bydec.items(): log(f'decade {k:3d}: n {v["n"]:5d} rms {v["rms"]:.3e} max {v["maxabs"]:.3e} (rms c1 {v["rms_c1_f64"]:.3e}, canc {v["n_canc"]})')
for q in wl: log(f'worst: |u| {np.exp(q["c1_f64"]):.3e} decade {q["decade"]} d {q["d"]:.3e} Wrow {q["Wrow"]:.2e} canc {q["canc"]} sx_diff {q["sx_differs"]}')
print(f'F32_CHECK VERDICT {verdict} rms_draw={rms_draw:.3e} rms_canc={rms_canc:.3e} max_abs={dmax:.3e} frac_le_1e-2={frac_c:.5f} sx_diff={int(sxd.sum())} kill_a={kill_a} kill_sign={kill_sign} f32_calls_per_s={R32["kernel_calls_per_s"]:.0f} f64_calls_per_s={R64["kernel_calls_per_s"]:.0f}', flush=True)
sys.exit(0)
