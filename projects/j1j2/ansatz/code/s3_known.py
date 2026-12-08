"""s3_known.py CASE OUTDIR [--n 1024]: known cases of the poor-start stored loop code (s3_lib, s3_targets, s3_fit, s3_offpool, s3_grade), AMENDMENT 5 form; each with its broken version.
Base for every case: rb8_prod final + M1 consts (gfmc_aug8.PROD8 / M1CONSTS, the regression base; env G8_PROD8 / G8_CONSTS).  Configs: X0_pair_0 (--X), pool rows: stage-1 S1 targets (--pool).
  a  : make_guide P0 / X1 from (params path, consts json) vs grade_hl.build_guide('B0', mode P0 / K): walker E_L, n configs, pass max rel diff <= 1e-12.  broken: consts alpha x 1.01 (X1 must differ).
  b  : TGuide (X1 x (1 + d)) with no d, with d = zero-output net: walker E_L == X1 (mode K) to 1e-12; d = constant c (analytic and as a net, c = 0.37): E_L unchanged (1e-12), ln|psi| shifted by ln(1 + c) (1e-6, f32 net).
       broken: 'T_x_only' (the factor applied at x only) must change E_L.
  r1 : round 1 inside the class: psi_0 = Re[w B_0] (mode K at alpha = 0) times t = 1 + d, d = alpha_1 (E_L[psi_0] - E_1) computed analytically from the B_0 lemma at each point, vs mode K (alpha_1): walker E_L 1e-12.
       broken: d with alpha_1 x 1.01.
  c  : the targets builder (s3_lib.eval_rows: two-swap pass, guard + monitor, TGuide) at d = 0 vs the X1 guide's walker E_L (mode K, one-swap path) on n pool rows, pass 1e-10.  broken: 'wrong_hop'.
       also times the builder with one d-net (s per 1000 rows).
  d  : s3_fit on a synthetic target that IS a d-net output (teacher = zero-output init(8000) with every hidden leaf perturbed and a random output layer; rms ~0.05), 60k stage-1 pool rows, 4 lambdas: best held-out ratio < 0.05.
       broken: target permuted over rows (lambda 0), ratio must stay > 0.5.
  op : s3_offpool with psi_{k-1} = X1, d_k = case d's fitted net, walkers = X0_pair_0,1 (M1 FN walkers), pool |d| from case d's d_all: PASS; broken: the largest output weight x 100: STOP.
  g  : s3_grade smoke: kind T with case d's net, 3 blocks, M 1024: walkers.npy has 3 block-end configurations equal to the chain state (xhash of blocks.jsonl), E_mix finite; s per block.
Writes OUTDIR/known_<case>.json and prints 'KNOWN_<case> PASS|FAIL ...'."""
import os, sys, json, time, argparse, subprocess, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('case'); ap.add_argument('out'); ap.add_argument('--n', type=int, default=1024); ap.add_argument('--ratios', default='twoswap')
ap.add_argument('--X', default='/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_exp1_r2/inputs/X0_pair_0.npy'); ap.add_argument('--X2', default=''); ap.add_argument('--Xs', default='', help='comma list of X0 files concatenated for cases a, b, r1 (n >= 1000)'); ap.add_argument('--params_wrong', default='/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz'); ap.add_argument('--audit_tol', type=float, default=1e-5); ap.add_argument('--c_ratios', default='twoswap')
ap.add_argument('--pool', default='/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/targets'); ap.add_argument('--weights', default='/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/fit_lin_s1/weights.npz')
ap.add_argument('--op_nd', type=int, default=8192); ap.add_argument('--op_swaps', type=int, default=8); ap.add_argument('--steps', type=int, default=4000); ap.add_argument('--nfit', type=int, default=60000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
import jax; jax.config.update('jax_enable_x64', True)
import gfmc_aug8 as G8, grade_hl as H, s3_lib as L, s1_8x8_lib as S1L
rel = lambda x, y: float(np.max(np.abs(np.asarray(x) - np.asarray(y)) / np.maximum(1.0, np.abs(np.asarray(y)))))
base = L.Base(G8.PROD8, G8.M1CONSTS); assert base.params_sha == G8.PROD8_SHA
X = np.concatenate([np.load(f) for f in (a.Xs.split(',') if a.Xs else [a.X])]).astype(np.int8)[:a.n]
res = dict(case=a.case, n=int(len(X)), params=base.params_path, consts=base.consts_path, ratios=a.ratios, device=L.device_line()); t0 = time.time()
kw = dict(ratios=a.ratios, eval_path='dedup', tswc=32, audit=2, audit_tol=1e-11)
PY = sys.executable


def done(ok, line):
    res.update(ok=bool(ok), sec=time.time() - t0); json.dump(res, open(f'{a.out}/known_{a.case}.json', 'w'), indent=1, default=float)
    print(f'KNOWN_{a.case} {"PASS" if ok else "FAIL"} {line} [{time.time() - t0:.0f}s]', flush=True); sys.exit(0 if ok else 1)


if a.case == 'a':
    out = {}
    for kind, mode in (('P0', 'P0'), ('X1', 'K')):
        gm, _ = L.make_guide(kind, base, **kw); gr, _ = H.build_guide('B0', 256, mode=mode, **kw)
        e_r = L.el_of_guide(gr, X); out[kind] = dict(true=rel(L.el_of_guide(gm, X), e_r), el_mean_site=float(e_r.mean() / 64))
    c = json.load(open(G8.M1CONSTS)); c['alpha'] = 1.01 * c['alpha']; tmp = f'{a.out}/consts_alpha101.json'; json.dump(c, open(tmp, 'w')); bb = L.Base(G8.PROD8, tmp)
    for kind, mode in (('P0', 'P0'), ('X1', 'K')):
        gm, _ = L.make_guide(kind, bb, **kw); gr, _ = H.build_guide('B0', 256, mode=mode, **kw); out[kind]['broken_alpha101'] = rel(L.el_of_guide(gm, X), L.el_of_guide(gr, X))
    bw = L.Base(a.params_wrong, G8.M1CONSTS); gm, _ = L.make_guide('P0', bw, **kw); gr, _ = H.build_guide('B0', 256, mode='P0', **kw); out['P0']['broken_wrong_params'] = rel(L.el_of_guide(gm, X), L.el_of_guide(gr, X))
    res.update(out); ok = out['P0']['true'] <= 1e-12 and out['X1']['true'] <= 1e-12 and out['X1']['broken_alpha101'] > 1e-12 and out['P0']['broken_wrong_params'] > 1e-12
    done(ok, f"P0 {out['P0']['true']:.2e} (broken: params_00100 in place of final {out['P0']['broken_wrong_params']:.2e}; alpha x1.01 {out['P0']['broken_alpha101']:.2e}, P0 has no alpha)  X1 {out['X1']['true']:.2e}  broken alpha x1.01 {out['X1']['broken_alpha101']:.2e}  n {len(X)}")

if a.case == 'b':
    c = 0.37; tz = f'{a.out}/theta_zero.npy'; np.save(tz, L.zero_theta()); tc = f'{a.out}/theta_const.npy'; np.save(tc, L.const_theta(c))
    gX, _ = L.make_guide('X1', base, **kw); eX = L.el_of_guide(gX, X)
    r_ = {}
    for nm, th, df in (('noD', [], []), ('zero_net', [tz], []), ('const_analytic', [], [L.ConstD(c)]), ('const_net', [tc], [])):
        g, _ = L.make_guide('T', base, thetas=th, dfuncs=df, **kw); e = L.el_of_guide(g, X); s_, lr_, _, _, _ = g.x_values(len(X)); r_[nm] = dict(el=rel(e, eX), lnrel=lr_)
    gb, _ = L.make_guide('T', base, dfuncs=[L.ConstD(c)], broken_t='T_x_only', **kw); eb = L.el_of_guide(gb, X)
    sh = lambda nm: float(np.max(np.abs(r_[nm]['lnrel'] - r_['noD']['lnrel'] - np.log1p(c))))
    res.update({f'{k}_vs_X1': v['el'] for k, v in r_.items()}, shift_const_analytic=sh('const_analytic'), shift_const_net=sh('const_net'), c=c, broken_T_x_only=rel(eb, eX))
    ok = all(v['el'] <= 1e-12 for v in r_.values()) and res['shift_const_analytic'] <= 1e-12 and res['shift_const_net'] <= 1e-6 and res['broken_T_x_only'] > 1e-6
    done(ok, ' '.join(f"{k} {v['el']:.2e}" for k, v in r_.items()) + f"  ln|psi| shift - ln(1+c): analytic {res['shift_const_analytic']:.2e} net {res['shift_const_net']:.2e}  broken T_x_only {res['broken_T_x_only']:.2e}  n {len(X)}")

if a.case == 'r1':
    gK, _ = L.make_guide('X1', base, **kw); eK = L.el_of_guide(gK, X)
    g1, _ = L.make_guide('T', base, dfuncs=[L.AnalyticD1(base, base.alpha, base.E)], alpha=0.0, **kw); e1 = L.el_of_guide(g1, X)
    gb, _ = L.make_guide('T', base, dfuncs=[L.AnalyticD1(base, 1.01 * base.alpha, base.E)], alpha=0.0, **kw); eb = L.el_of_guide(gb, X)
    res.update(round1_in_class=rel(e1, eK), broken_alpha101=rel(eb, eK), t_neg_rows_x=int(g1.n_t_neg_x), max_im_K=float(gK.max_im))
    ok = res['round1_in_class'] <= 1e-12 and res['broken_alpha101'] > 1e-12
    done(ok, f"Re[w B_0] (1 + alpha_1(E_L[psi_0] - E_1)) vs mode K: {res['round1_in_class']:.2e}  broken alpha x1.01 {res['broken_alpha101']:.2e}  t<0 at {res['t_neg_rows_x']} of {len(X)} x rows  n {len(X)}")

if a.case == 'c':
    words = np.load(f'{a.pool}/words.npy', mmap_mode='r'); rows = np.sort(np.random.default_rng(11).choice(len(words), a.n, replace=False))
    Xp = S1L.unpack_words(np.asarray(words[rows])).astype(np.int8); res['pool_rows_seed'] = 11
    kw = dict(kw, audit_tol=a.audit_tol, ratios=a.c_ratios); res['audit_tol'] = a.audit_tol; res['c_ratios'] = a.c_ratios
    gT, _ = L.make_guide('T', base, rec=False, **kw); L.install_monitor(gT); twin, _ = L.make_guide('T', base, ratios='oneswap', rec=False)
    L.eval_rows(gT, Xp[:256]); t1 = time.time(); outs = [L.eval_rows(gT, Xp[i:i + 256], twin=twin, recheck_left=50) for i in range(0, len(Xp), 256)]; tb = time.time() - t1
    EL = np.concatenate([o['EL'] for o, _ in outs]); f1 = np.concatenate([o['f1'] for o, _ in outs]); nbad = sum(m['n_bad'] for _, m in outs); rech = sum((m['recheck_rel'] for _, m in outs), [])
    gX, _ = L.make_guide('X1', base, ratios='oneswap', rec=False); eX, scl = [], []
    for i in range(0, len(Xp), 256):                                   # scale of each E_L sum: |diag| + sum_b |K_b psi(y_b)/psi(x)| (keep + violating terms)
        Z = Xp[i:i + 256]; r_, d_ = gX.rows(Z); dg = gX.diag0(Z); eX.append(d_ - r_.sum(1)); scl.append(np.abs(dg) + r_.sum(1) + (d_ - dg))
    eX = np.concatenate(eX); scl = np.concatenate(scl); err = np.abs(EL - eX)
    np.savez(f'{a.out}/known_c_rows.npz', EL_builder=EL, EL_X1=eX, scale=scl, f1=f1, rows=rows)
    iw = int(np.argmax(err / np.maximum(1.0, np.abs(eX)))); res.update(err_over_scale=float(np.max(err / scl)), worst_row=dict(err=float(err[iw]), EL=float(eX[iw]), scale=float(scl[iw]), u1=float(f1[iw])),
                                                                          frac_rows_rel_gt_1e10=float(np.mean(err / np.maximum(1.0, np.abs(eX)) > 1e-10)))
    gW, _ = L.make_guide('T', base, broken_t='wrong_hop', rec=False, **kw); eW = np.concatenate([L.el_of_guide(gW, Xp[i:i + 256]) for i in range(0, len(Xp), 256)])
    gW0, _ = L.make_guide('T', base, dfuncs=[L.ConstD(0.0)], broken_t='wrong_hop', rec=False, **kw)
    tt = f'{a.out}/theta_teacher.npy'
    if os.path.exists(tt):
        gN, _ = L.make_guide('T', base, thetas=[tt], rec=False, **kw); L.install_monitor(gN); L.eval_rows(gN, Xp[:256]); t1 = time.time()
        for i in range(0, len(Xp), 256): L.eval_rows(gN, Xp[i:i + 256])
        res['s_per_1000_rows_one_dnet'] = 1000 * (time.time() - t1) / len(Xp)
    res.update(builder_vs_X1=rel(EL, eX), broken_wrong_hop_noD=rel(eW, eX), s_per_1000_rows=1000 * tb / len(Xp), repaired=int(nbad), recheck_n=len(rech), recheck_max=float(max(rech)) if rech else 0.0)
    if 'theta_teacher' and os.path.exists(tt):
        gWn, _ = L.make_guide('T', base, thetas=[tt], broken_t='wrong_hop', rec=False, **kw); gTn, _ = L.make_guide('T', base, thetas=[tt], rec=False, **kw)
        res['broken_wrong_hop_dnet'] = rel(np.concatenate([L.el_of_guide(gWn, Xp[i:i + 256]) for i in range(0, len(Xp), 256)]), np.concatenate([L.el_of_guide(gTn, Xp[i:i + 256]) for i in range(0, len(Xp), 256)]))
    ok = res['err_over_scale'] <= 1e-10 and res.get('broken_wrong_hop_dnet', 0.0) > 1e-6
    done(ok, f"builder(d=0, {a.c_ratios}, audit_tol {a.audit_tol:g}) vs X1 guide E_L: max |diff|/max(1,|E_L|) {res['builder_vs_X1']:.2e}, max |diff|/(|diag| + sum|terms|) {res['err_over_scale']:.2e} (worst row u_1 {res['worst_row']['u1']:.3g}, scale {res['worst_row']['scale']:.3g})  broken wrong hop: with d=0 {res['broken_wrong_hop_noD']:.2e} (T = 1: no effect), with the teacher net {res.get('broken_wrong_hop_dnet', float('nan')):.2e}  "
         f"n {len(Xp)}  {res['s_per_1000_rows']:.1f} s/1000 rows (d=0), {res.get('s_per_1000_rows_one_dnet', float('nan')):.1f} (one d-net)  repaired {nbad}")

if a.case == 'teacher':                                    # helper: the synthetic teacher theta and its target on the fit rows (used by c, d, op, g)
    import jax.numpy as jnp
    rng = np.random.default_rng(7); tree, _ = L.theta_tree(L.zero_theta(8000)); ko = L.out_layer_name(tree)
    def pert(x, scale): x = np.asarray(x, np.float32); s = float(np.std(x)) or 0.05; return jnp.asarray(x + scale * s * rng.standard_normal(x.shape).astype(np.float32))
    new = {}
    for k, v in tree.items():
        if k == ko: new[k] = dict(kernel=jnp.asarray(rng.standard_normal(np.shape(v['kernel'])).astype(np.float32) / 8.0), bias=jnp.asarray(np.zeros(np.shape(v['bias']), np.float32)))
        elif isinstance(v, dict): new[k] = jax.tree_util.tree_map(lambda q: pert(q, 0.3), v)
        else: new[k] = pert(v, 0.3)
    th = L.flat_of(new)
    n_all = len(np.load(f'{a.pool}/words.npy', mmap_mode='r')); idx = np.sort(np.random.default_rng(12).choice(n_all, a.nfit, replace=False)); np.savez(f'{a.out}/sub_fit.npz', idx=idx, p=np.full(len(idx), len(idx) / n_all), seed=12)
    np.save(f'{a.out}/theta_teacher_raw.npy', th); net = L.NetD(base, f'{a.out}/theta_teacher_raw.npy').net
    lr = np.load(f'{a.pool}/lr.npy', mmap_mode='r')[idx]; sg = np.load(f'{a.pool}/sg.npy', mmap_mode='r')[idx]; Xf = S1L.unpack_words(np.load(f'{a.pool}/words.npy', mmap_mode='r')[idx]).astype(np.float64)
    y = net.r_from_inputs(Xf, lr, sg); ZW = np.load(a.weights); W = (ZW['Wtr'] + ZW['Who'])[idx] / np.exp(np.load(f'{a.pool}/c1.npy', mmap_mode='r')[idx]); W = W / W.sum(); s = 0.05 / float(np.sqrt(np.sum(W * y ** 2)))
    tree2, _ = L.theta_tree(th); o = dict(tree2[ko]); o['kernel'] = o['kernel'] * s; o['bias'] = o['bias'] - s * float(np.sum(W * y)); tree2[ko] = o; th2 = L.flat_of(tree2); np.save(f'{a.out}/theta_teacher.npy', th2)
    y2 = L.NetD(base, f'{a.out}/theta_teacher.npy').net.r_from_inputs(Xf, lr, sg); np.save(f'{a.out}/synthetic.npy', y2)
    res.update(mean_w_target=float(np.sum(W * y2)), rms_w_target=float(np.sqrt(np.sum(W * y2 ** 2))), max_abs_target=float(np.abs(y2).max()), scale=s, n=len(idx))
    done(np.isfinite(y2).all(), f"teacher theta {L.sha(f'{a.out}/theta_teacher.npy')[:12]} rms_w {res['rms_w_target']:.4f} max|d| {res['max_abs_target']:.3f} rows {len(idx)}")

if a.case == 'd':
    sp = dict(name='known_d', inputs=a.pool, weights=a.weights, born_from_c1=f'{a.pool}/c1.npy', subsample=f'{a.out}/sub_fit.npz', synthetic=f'{a.out}/synthetic.npy', steps=a.steps, ho_every=500)
    json.dump(sp, open(f'{a.out}/spec_d.json', 'w')); json.dump(dict(sp, lams=[0.0], shuffle_target=True, name='known_d_broken'), open(f'{a.out}/spec_d_broken.json', 'w'))
    r1 = subprocess.run([PY, os.path.join(HERE, 's3_fit.py'), f'{a.out}/fit_d', f'{a.out}/spec_d.json']); r2 = subprocess.run([PY, os.path.join(HERE, 's3_fit.py'), f'{a.out}/fit_d_broken', f'{a.out}/spec_d_broken.json'])
    f1 = json.load(open(f'{a.out}/fit_d/fit_result.json')); f2 = json.load(open(f'{a.out}/fit_d_broken/fit_result.json'))
    res.update(true=dict(best_lambda=f1['best_lambda'], eps=f1['eps_k'], per_lambda={k: v['ratio'] for k, v in f1['per_lambda'].items()}, s_per_step=f1['median_s_per_step']), broken=dict(eps=f2['eps_k']), steps=a.steps)
    ok = r1.returncode == 0 and r2.returncode == 0 and f1['eps_k'] < 0.05 and f2['eps_k'] > 0.5
    done(ok, f"held-out ratio per lambda {json.dumps({k: round(v, 4) for k, v in res['true']['per_lambda'].items()})} best {f1['best_lambda']:g} -> {f1['eps_k']:.4f}; broken (target permuted) {f2['eps_k']:.4f}; {f1['median_s_per_step']:.4f} s/step; {a.steps} steps")

if a.case == 'op':
    tb = f'{a.out}/fit_d/theta_best.npy'; th0 = np.load(tb); net = L.NetD(base, tb).net; import jax.numpy as jnp
    sub = np.load(f'{a.out}/sub_fit.npz')['idx'][:4096]; lr = np.load(f'{a.pool}/lr.npy', mmap_mode='r')[sub]; sg = np.load(f'{a.pool}/sg.npy', mmap_mode='r')[sub]; Xf = S1L.unpack_words(np.load(f'{a.pool}/words.npy', mmap_mode='r')[sub]).astype(np.float64)
    d0 = net.r_from_inputs(Xf, lr, sg); tree, _ = L.theta_tree(th0); ko = L.out_layer_name(tree); Kk = np.asarray(tree[ko]['kernel']); eff = np.zeros(Kk.size)
    for q in range(Kk.size):                                            # 'one weight x100' = the output-layer entry whose x100 changes d most on pool rows (largest |w| alone is not decisive: S3 run 2)
        tr = dict(tree); o = dict(tr[ko]); K2 = Kk.copy(); K2.flat[q] *= 100.0; o['kernel'] = jnp.asarray(K2); tr[ko] = o
        net.theta = jnp.asarray(L.flat_of(tr)); eff[q] = float(np.sqrt(np.mean((net.r_from_inputs(Xf, lr, sg) - d0) ** 2)))
    q = int(np.argmax(eff)); tr = dict(tree); o = dict(tr[ko]); K2 = Kk.copy(); K2.flat[q] *= 100.0; o['kernel'] = jnp.asarray(K2); tr[ko] = o; th_b = L.flat_of(tr)
    info = dict(layer=ko, flat_index=q, value_before=float(Kk.flat[q]), pool_rms_change=float(eff[q]), largest_abs_w_index=int(np.argmax(np.abs(Kk))), pool_rms_change_of_largest_abs_w=float(eff[int(np.argmax(np.abs(Kk)))]))
    np.save(f'{a.out}/theta_x100.npy', th_b)
    W = a.X + (',' + a.X2 if a.X2 else ''); com = [PY, os.path.join(HERE, 's3_offpool.py'), None, '--params', G8.PROD8, '--consts', G8.M1CONSTS, '--consts_k', G8.M1CONSTS, '--walkers', W, '--pool_d', f'{a.out}/fit_d/d_all.npy', '--n_el', '512', '--n_d', '2048', '--theta_k']
    o1 = subprocess.run([q if q else f'{a.out}/op_true' for q in com] + [tb], capture_output=True, text=True); o2 = subprocess.run([q if q else f'{a.out}/op_broken' for q in com] + [f'{a.out}/theta_x100.npy'], capture_output=True, text=True)
    print(o1.stdout[-2000:], o1.stderr[-3000:] if o1.returncode else '', o2.stdout[-2000:], o2.stderr[-3000:] if o2.returncode else '', flush=True)
    j1 = json.load(open(f'{a.out}/op_true/offpool.json')); j2 = json.load(open(f'{a.out}/op_broken/offpool.json'))
    # broken versions 2 and 3 (design doc 12-08): d_b = d + c 1[x not in pool keys] at c = 2x / 0.5x the line; d_b = d + c max(0, |lr|_max - pool max |lr|_max) (zero on pool rows). d check only (--skip_el); x100 above stays informational.
    pcom = com[:-1] + ['--n_d', str(a.op_nd), '--pool_dir', a.pool, '--skip_el', '--walkers_swaps', str(a.op_swaps), '--theta_k', tb]; var = {}
    ot = subprocess.run([q if q else f'{a.out}/op_true_swapped' for q in pcom], capture_output=True, text=True); print(ot.stdout[-1500:], ot.stderr[-2000:] if ot.returncode else '', flush=True); jt = json.load(open(f'{a.out}/op_true_swapped/offpool.json'))
    for nm, kind, mult in (('notin_2x', 'notin', 2.0), ('notin_0.5x', 'notin', 0.5), ('range_2x', 'range', 2.0), ('range_0.5x', 'range', 0.5)):
        od = f'{a.out}/op_{nm}'; o = subprocess.run([q if q else od for q in pcom] + ['--broken', kind, '--broken_c_x_line', str(mult)], capture_output=True, text=True); print(o.stdout[-1500:], o.stderr[-2000:] if o.returncode else '', flush=True)
        j = json.load(open(f'{od}/offpool.json')); var[nm] = dict(verdict=j['verdict'], walker_max_absd=j['walker_max_absd'], d_line=j['d_line'], n_d_over=j['n_d_over'], n_d=j['n_d'], **{('b_' + k): v for k, v in j['broken'].items()})
    res.update(true=j1, true_swapped=jt, broken=j2, broken_weight=info, variants=var)
    ok = j1['verdict'] == 'PASS' and jt['verdict'] == 'PASS' and var['notin_2x']['verdict'] == 'STOP' and var['notin_0.5x']['verdict'] == 'PASS'
    vl = '; '.join(f"{k} {v['verdict']} (max|d_b| {v['walker_max_absd']:.3f} vs line {v['d_line']:.3f}, {v['n_d_over']} of {v['n_d']} over, {v['b_n_walkers_nonzero_extra']} walkers with nonzero extra term)" for k, v in var.items())
    done(ok, f"true {j1['verdict']} (walker max|d| {j1['walker_max_absd']:.4f} vs 3 x pool q9999 {j1['d_line']:.4f}; max|E_L-E| {j1['max_dev_in_sigma']:.2f} sigma)  broken x100 {j2['verdict']} (walker max|d| {j2['walker_max_absd']:.4f}, {j2['n_d_over']} over; {j2['max_dev_in_sigma']:.2f} sigma) [informational]; true with {a.op_swaps} random exchanges per walker (off-pool walkers, d line only) {jt['verdict']} (walker max|d| {jt['walker_max_absd']:.3f}); {vl}")

if a.case == 'e1':                                          # flip-off guide: s3_lib kind E1 vs grade_hl.build_guide mode E1 (E_L on the same configs, <= 1e-10); broken: sign of u kept (kind X1 = mode K) must differ
    n = min(256, len(X)); Xe = X[:n]; kw2 = dict(ratios=a.ratios, eval_path='dedup', tswc=32, audit=2, audit_tol=1e-11)
    gE, _ = L.make_guide('E1', base, rec=False, **kw2); gH, _ = H.build_guide('B0', 256, mode='E1', **kw2); gK, _ = L.make_guide('X1', base, rec=False, **kw2)
    ev = lambda g: np.concatenate([L.el_of_guide(g, Xe[i:i + 64]) for i in range(0, n, 64)])
    eE, eH, eK = ev(gE), ev(gH), ev(gK); d_true = rel(eE, eH); d_brk = rel(eK, eH)
    res.update(n=n, e1_vs_gradehl=d_true, broken_signkept_vs_gradehl=d_brk, frac_rows_differ=float(np.mean(np.abs(eK - eH) / np.maximum(1.0, np.abs(eH)) > 1e-8)))
    done(d_true <= 1e-10 and d_brk > 1e-6, f"kind E1 E_L vs grade_hl mode E1 on {n} configs: max rel diff {d_true:.2e} (<= 1e-10); broken (sign of u kept = mode K) {d_brk:.2e}, {res['frac_rows_differ']:.2f} of rows differ > 1e-8")

if a.case == 'g':
    od = f'{a.out}/grade_g'; r = subprocess.run([PY, os.path.join(HERE, 's3_grade.py'), od, '--kind', 'T', '--params', G8.PROD8, '--consts', G8.M1CONSTS, '--thetas', f'{a.out}/fit_d/theta_best.npy', '--X0', a.X, '--M', str(len(np.load(a.X))), '--blocks', '3', '--seed', '3101'])
    Wk = np.load(f'{od}/walkers.npy'); bl = [json.loads(l) for l in open(f'{od}/blocks.jsonl')]
    xh = [int(hashlib.sha256(np.ascontiguousarray(Wk[i]).tobytes()).hexdigest()[:15], 16) for i in range(len(bl))]; em = np.load(f'{od}/E_mix.npy')
    cost = [l for l in open(f'{od}/progress.txt') if 'COST' in l]
    res.update(rc=r.returncode, xhash_match=[x == b['xhash'] for x, b in zip(xh, bl)], E_mix=em.tolist(), sec_blocks=[b['sec'] for b in bl], cost=cost[-1].strip() if cost else None)
    ok = r.returncode == 0 and all(res['xhash_match']) and len(bl) == 3 and np.all(np.isfinite(em))
    done(ok, f"walkers.npy block-end configs match the chain xhash {res['xhash_match']}  E_mix/site {em.round(6).tolist()}  s/block {[round(s, 1) for s in res['sec_blocks']]}")
sys.exit(f'unknown case {a.case}')
