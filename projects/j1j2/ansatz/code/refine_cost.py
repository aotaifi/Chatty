"""refine_cost.py OUT [opts]: timing proxy for the FN guide 'one exact Lanczos step on a stored state' (docs/designs/2026-12-07_D3_equal_cost_8x8.md s.3, s.6).
Stored state psi_1 = X1 (1 + d_1(spins, B_0 one-hop ratios)) (s3_lib.TGuide, d_1 = NetD(theta_PSI1)); the refined guide psi_2 = psi_1 u, u = 1 + alpha (E_L[psi_1] - E),
needs E_L[psi_1] at the walker x AND at every anti-aligned one-hop neighbour y_b of x (B_0 three hops out).  No refined guide class exists; this script times that work:
  K    : mode-K walker step = el_of_guide(X1 guide, X)  (E_L[B_0] at x and every y_b, one two-swap pass per walker)                        [the reference, 5.0 H100 s/block]
  T    : the stored psi_1's own walker step = el_of_guide(TGuide, X)
  S1   : the existing M1 stored psi_1 as graded (grade_hl mode S1, s|B_0| exp(r), theta_PSI1)
  REF  : refined walker step = el_of_guide(TGuide, [x; y_1..y_n]) for each walker, rows fed in chunks of 256 (the grader's walker batch), no dedup across rows.
Calibration in the same job: real GFMC blocks (grade_hl.GFMCRec, dtau 0.1, M = 256) of K, T and S1 give s/block and walker rows/block on THIS card.
  projected REF s/block (this card) = rows/block(K real) x REF s per walker;  ratio = that / K s/block (real);  H100 s/block = ratio x 5.0 (STORAGE 'COST OF A STORED ROUND').
Known case (before the timing is trusted): E_L[psi_1] from the batched REF path on x and neighbour rows == the same TGuide on the ONE-swap path (independent lemma path), <= 1e-10 rel;
  broken: alpha x 1.01 in psi_1's X1 factor; wrong hop (each neighbour row replaced by the next bond's neighbour).  Same check for the S1-mode guide (two-swap vs one-swap).
Writes OUT/result.json, OUT/progress.txt (PROGRESS lines, last 'REFINE_COST_DONE')."""
import os, sys, json, time, argparse, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('out')
ap.add_argument('--X', default='/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_exp1_r2/inputs/X0_pair_0.npy')
ap.add_argument('--theta', default='/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_exp1_r2/inputs/theta_PSI1.npy')
ap.add_argument('--M', type=int, default=256); ap.add_argument('--nref', type=int, default=256, help='walkers whose full refined step is timed')
ap.add_argument('--nref_s1', type=int, default=16, help='walkers for the refined step on the S1-mode psi_1 (cross-check)')
ap.add_argument('--nkc', type=int, default=2, help='walkers (x + all neighbours) in the known case'); ap.add_argument('--blocks', type=int, default=3); ap.add_argument('--burn', type=int, default=1)
ap.add_argument('--maxsec', type=float, default=2400.0, help='wall cap of the REF loop'); ap.add_argument('--chunk', type=int, default=256); ap.add_argument('--reps', type=int, default=3)
ap.add_argument('--skip_blocks', action='store_true')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); PROG = os.path.join(a.out, 'progress.txt')


def P(msg):
    line = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} PROGRESS {msg}'; print(line, flush=True); open(PROG, 'a').write(line + '\n')


import jax; jax.config.update('jax_enable_x64', True)
import gfmc_aug8 as G8, grade_hl as H, s3_lib as L
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
rel = lambda x, y: float(np.max(np.abs(np.asarray(x) - np.asarray(y)) / np.maximum(1.0, np.abs(np.asarray(y)))))
T0 = time.time(); res = dict(device=L.device_line(), X=a.X, X_sha256=sha(a.X), theta=a.theta, theta_sha256=sha(a.theta), args=vars(a),
                             code_sha256={f: sha(os.path.join(HERE, f)) for f in ('refine_cost.py', 's3_lib.py', 'grade_hl.py', 'gfmc_b2.py', 'pp2_lemma.py', 's1_8x8_lib.py', 'gfmc_aug8.py')})
P(f'start {res["device"]}')
base = L.Base(G8.PROD8, G8.M1CONSTS); assert base.params_sha == G8.PROD8_SHA; res['base'] = base.info()
kw = dict(ratios='twoswap', eval_path='dedup', tswc=32, audit=2, audit_tol=1e-11)
X = np.load(a.X).astype(np.int8)[:a.M]; assert X.shape == (a.M, 64), X.shape
gK, _ = L.make_guide('X1', base, wchunk=256, **kw)
gT, infT = L.make_guide('T', base, thetas=[a.theta], wchunk=256, **kw)
gS, _ = H.build_guide('B0', 256, mode='S1', theta=a.theta, **kw)
BI, BJ = base.BI, base.BJ


def nbrs(Xw, wrong=False):
    """[x; y_1..y_n] of each walker (walker order), y_b = x with anti-aligned bond b swapped; wrong=True: y_b -> the next anti-aligned bond's neighbour (cyclic in the walker)."""
    out, own = [], []
    for i, x in enumerate(Xw):
        bs = np.nonzero(x[BI] != x[BJ])[0]
        if wrong: bs = np.roll(bs, 1)
        Y = np.repeat(x[None], len(bs), 0); q = np.arange(len(bs)); Y[q, BI[bs]] = x[BJ[bs]]; Y[q, BJ[bs]] = x[BI[bs]]
        out.append(np.concatenate([x[None], Y])); own.append(np.full(len(bs) + 1, i))
    return np.concatenate(out).astype(np.int8), np.concatenate(own)


def el_chunked(g, Z, ch=a.chunk):
    return np.concatenate([L.el_of_guide(g, Z[i:i + ch]) for i in range(0, len(Z), ch)])


nanti = (X[:, BI] != X[:, BJ]).sum(1); res['nanti_mean'] = float(nanti.mean()); res['nanti_minmax'] = [int(nanti.min()), int(nanti.max())]; res['NB'] = int(len(BI))
P(f'M {a.M} NB {len(BI)} n_anti mean {nanti.mean():.1f} [{nanti.min()},{nanti.max()}]; guides built {time.time() - T0:.0f}s')

# ---------------------------------------------------------------- compile (every guide on the shapes used below)
tc = time.time(); Zc, _ = nbrs(X[:2])
for g in (gK, gT, gS): L.el_of_guide(g, X); L.el_of_guide(g, Zc[:a.chunk]); L.el_of_guide(g, X[:7])
res['compile_sec'] = time.time() - tc; P(f'compile done {res["compile_sec"]:.0f}s')

# ---------------------------------------------------------------- known case
Zk, _ = nbrs(X[:a.nkc]); Zw, _ = nbrs(X[:a.nkc], wrong=True)
tk = time.time()
e_two = el_chunked(gT, Zk)                                                                    # the REF path (two-swap, batched)
gT1, _ = L.make_guide('T', base, thetas=[a.theta], wchunk=256, ratios='oneswap'); e_one = el_chunked(gT1, Zk)   # psi_1's own E_L, one-swap lemma at every row and endpoint
gTa, _ = L.make_guide('T', base, thetas=[a.theta], wchunk=256, alpha=1.01 * base.alpha, **kw); e_alpha = el_chunked(gTa, Zk)
e_wrong = el_chunked(gT, Zw)
xs = np.nonzero(np.r_[True, np.zeros(len(Zk) - 1, bool)])[0]
e_walk = L.el_of_guide(gT, X[:a.nkc]); xrows = np.cumsum(np.r_[0, (nanti[:a.nkc] + 1)[:-1]])
eS_two = el_chunked(gS, Zk); gS1, _ = H.build_guide('B0', 256, mode='S1', theta=a.theta, ratios='oneswap'); eS_one = el_chunked(gS1, Zk)
kc = dict(rows=int(len(Zk)), T_true=rel(e_two, e_one), T_broken_alpha101=rel(e_alpha, e_one), T_broken_wrong_hop=rel(e_wrong, e_one),
          T_x_rows_vs_walker_batch=rel(e_two[xrows], e_walk), S1_true=rel(eS_two, eS_one), el_site_mean=float(e_one.mean() / 64), sec=time.time() - tk)
kc['pass'] = bool(kc['T_true'] <= 1e-10 and kc['S1_true'] <= 1e-10 and kc['T_x_rows_vs_walker_batch'] <= 1e-10 and kc['T_broken_alpha101'] > 1e-6 and kc['T_broken_wrong_hop'] > 1e-6)
res['known'] = kc; json.dump(res, open(os.path.join(a.out, 'result.json'), 'w'), indent=1, default=float)
P(f'KNOWN {"PASS" if kc["pass"] else "FAIL"} rows {len(Zk)}: true {kc["T_true"]:.2e} (S1 {kc["S1_true"]:.2e}, x rows {kc["T_x_rows_vs_walker_batch"]:.2e}); broken alpha x1.01 {kc["T_broken_alpha101"]:.2e}, wrong hop {kc["T_broken_wrong_hop"]:.2e} [{kc["sec"]:.0f}s]')

# ---------------------------------------------------------------- one walker batch (M rows) per guide
bt = {}
for nm, g in (('K', gK), ('T', gT), ('S1', gS)):
    ts = []
    for _ in range(a.reps): t = time.time(); L.el_of_guide(g, X); ts.append(time.time() - t)
    bt[nm] = dict(sec=ts, med=float(np.median(ts)), per_walker=float(np.median(ts) / a.M))
res['batch'] = bt; P('batch of %d walkers, s (median of %d): ' % (a.M, a.reps) + ', '.join(f'{k} {v["med"]:.3f}' for k, v in bt.items()))

# ---------------------------------------------------------------- real GFMC blocks on this card
blk = {}
if not a.skip_blocks:
    for nm, g in (('K', gK), ('T', gT), ('S1', gS)):
        r0 = g.n_rows; t = time.time(); gf = H.GFMCRec(g, X.copy(), 0.1, 11); tinit = time.time() - t; recs = []
        for b in range(a.burn + a.blocks):
            r0 = g.n_rows; c0 = g.n_calls; t = time.time(); r = gf.block(); recs.append(dict(sec=time.time() - t, rows=int(g.n_rows - r0), calls=int(g.n_calls - c0), hops=int(r['hops']), emix_site=r['emix'] / 64))
        post = recs[a.burn:]
        blk[nm] = dict(init_sec=tinit, blocks=recs, sec_med=float(np.median([q['sec'] for q in post])), rows_med=float(np.median([q['rows'] for q in post])), sec_per_row=float(np.sum([q['sec'] for q in post]) / np.sum([q['rows'] for q in post])))
        P(f'blocks {nm}: s/block {blk[nm]["sec_med"]:.2f}, rows/block {blk[nm]["rows_med"]:.0f}, s/row {blk[nm]["sec_per_row"]:.4f}  ' + ' '.join(f'{q["sec"]:.1f}s/{q["rows"]}r' for q in recs))
        res['blocks'] = blk; json.dump(res, open(os.path.join(a.out, 'result.json'), 'w'), indent=1, default=float)

# ---------------------------------------------------------------- refined walker steps
def ref_loop(g, nw, cap, tag):
    Z, own = nbrs(X[:nw]); t = time.time(); done_rows = 0; E = []; tl = t
    for i in range(0, len(Z), a.chunk):
        E.append(L.el_of_guide(g, Z[i:i + a.chunk])); done_rows = min(i + a.chunk, len(Z))
        if time.time() - tl > 120: tl = time.time(); P(f'REF {tag} heartbeat {done_rows}/{len(Z)} rows {tl - t:.0f}s')
        if time.time() - t > cap: break
    sec = time.time() - t; wdone = int(np.sum(np.bincount(own[:done_rows], minlength=nw) == np.bincount(own, minlength=nw)))
    per_row = sec / done_rows; per_walker = per_row * (len(Z) / nw)
    P(f'REF {tag}: {done_rows}/{len(Z)} rows ({wdone}/{nw} walkers complete) in {sec:.0f}s: {per_row * 1e3:.2f} ms/row, {per_walker:.2f} s per walker step')
    return dict(walkers=nw, walkers_complete=wdone, rows_total=int(len(Z)), rows_done=int(done_rows), sec=sec, sec_per_row=per_row, sec_per_walker=per_walker, capped=bool(done_rows < len(Z)))


res['ref_S1'] = ref_loop(gS, a.nref_s1, a.maxsec, 'S1-mode psi_1')
res['ref_T'] = ref_loop(gT, a.nref, a.maxsec, 'TGuide psi_1 = X1 (1 + d_1)')

# ---------------------------------------------------------------- ratios
K_row256 = bt['K']['per_walker']; rT = res['ref_T']['sec_per_walker']
out = dict(ratio_per_walker_batch256=rT / K_row256, ratio_S1_per_walker_batch256=res['ref_S1']['sec_per_walker'] / K_row256,
           check_S1_over_K_batch256=bt['S1']['per_walker'] / K_row256, check_T_over_K_batch256=bt['T']['per_walker'] / K_row256)
if blk:
    proj = blk['K']['rows_med'] * rT; out.update(ref_s_per_block_this_card=proj, K_s_per_block_this_card=blk['K']['sec_med'], ratio_block=proj / blk['K']['sec_med'],
                                                  check_S1_over_K_blocks=blk['S1']['sec_med'] / blk['K']['sec_med'], check_T_over_K_blocks=blk['T']['sec_med'] / blk['K']['sec_med'])
    out['H100_s_per_block'] = out['ratio_block'] * 5.0
else: out['H100_s_per_block'] = out['ratio_per_walker_batch256'] * 5.0
out['decision'] = 'AFFORDABLE (<= 15 H100 s/block)' if out['H100_s_per_block'] <= 15 else 'NOT AFFORDABLE (> 15 H100 s/block)'
res['ratio'] = out; res['sec_total'] = time.time() - T0; json.dump(res, open(os.path.join(a.out, 'result.json'), 'w'), indent=1, default=float)
P('REFINE_COST_DONE ' + ' '.join(f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}' for k, v in out.items()) + f' known {"PASS" if kc["pass"] else "FAIL"} [{res["sec_total"]:.0f}s]')
