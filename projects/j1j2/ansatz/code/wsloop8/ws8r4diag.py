"""ws8r4diag.py MODE STATE_NPZ SEEDS_NPZ OUT_JSON [NQ3]: GROWTH ROUND 4 8x8 DIAGNOSIS, existing data only (CPU; no new fit, no new walkers).  q(x) = |psi(x)| / sum over pieces |piece(x)|; pieces of a seeded state = incumbent P D_f and a_j P D_f'_j.
MODE seed: Q1 on the own-state rows that are still on disk, Q2 frozen-linear state, Q3 target as 257 terms (needs H psi_3: local-energy pass on existing rows).  MODE null: the null-fit state's q weight on the pool rows (Q3 reference) and the same Q1 statistics.
Rows: pool = rnd_r4_pool.npz (16384 Born rows of psi_3, not used by the fit), c0 = rnd_r4_c0.npz (32768 Born rows of psi_3 used as the start component), A = the 1024 stage-3 walker end positions (Born rows of the stage-2 fitted state, from loop_<tag>_state.npz).
The own-sample rows of final_eval were NOT saved; B = pool + c0 start rows reweighted by |Phi|^2/psi_3^2 (self-normalised, ESS reported) stand for them.  Loss weights: w = 1/psi_3^2 on start-Born rows (the fit's 1/q weight for rows drawn from the start component), normalised."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W, ppsum8lib as S, ws8be, ws8rnd as RND, ws8sdlib as SD
from ws8r2 import groups
BE = ws8be.backend(); log = W.log
D = '/scratch/a/A.Otaifi/wsloop_8x8_data'; ALPHA = -0.184232170203215; EV = -31.92169
mode, stp, sdp, outp = sys.argv[1:5]; nq3 = int(sys.argv[5]) if len(sys.argv) > 5 else 8192
f1 = np.array(np.load(f'{D}/psi3_ctrl.npz')['f'], float); z = np.load(stp); f = z['f']; a = z['a']; sd = SD.Seeds.from_npz(sdp); out = dict(mode=mode, alpha=ALPHA, E=EV, state=stp, seeds=sdp)
pool = np.load(f'{D}/r4fit/rnd_r4_pool.npz')['rows'].astype(np.uint64); c0 = np.load(f'{D}/r4fit/rnd_r4_c0.npz')['rows'].astype(np.uint64)
def wq(x, w, p):
    o = np.argsort(x); cw = np.cumsum(w[o]); return float(x[o][np.searchsorted(cw, p * cw[-1])])
def qstats(f, a, sd, words, w):
    v, Sv = BE.sdval(f, sd, a, words); base = v - Sv @ a; sa = np.abs(Sv) * np.abs(a)[None]; tot = np.abs(base) + sa.sum(1); return v, base, sa, tot, np.abs(v) / tot
def weights_of(p): w = 1.0 / p ** 2; return w / w.sum()
def wsum(w, m): return float(w[m].sum())
def own_block(words, born, tag):
    """Q1 on rows `words`; born = True: reweight start rows by |Phi|^2/psi_3^2."""
    P, H = BE.hpsi(f1, 1.0, words); T = P + ALPHA * (H - EV * P); fs, cs = sd.terms(f, a, 1.0); Pm, Hm = BE.hpsiT(fs, cs, words); el = Hm / Pm
    v, base, sa, tot, q = qstats(f, a, sd, words, None); assert np.allclose(np.abs(v), np.abs(Pm), rtol=1e-7)
    w = (v / P) ** 2 if born else np.ones(len(words)); w = w / w.sum(); m = np.sum(w * el); d2 = w * (el - m) ** 2; var = d2.sum(); r = dict(n=int(len(words)), ess=float(1 / np.sum(w ** 2)), E_mean=float(m), var_EL=float(var))
    for th in (0.1, 0.3):
        k = q < th; r[f'q_lt_{th}'] = dict(n=int(k.sum()), weight=wsum(w, k), var_share=float(d2[k].sum() / var))
        if k.any():
            inc = np.abs(base[k]) / tot[k]; sab = np.abs(sa.sum(1) * 0 + (a[None] * (v - base)[:, None] * 0).sum(1))[k]
            ssum = np.abs(Sv_sum(words)[k]) if False else None
            r[f'q_lt_{th}'].update(incumbent_share_median=float(np.median(inc)), incumbent_share_wmean=float(np.sum(w[k] * inc) / w[k].sum()), incumbent_share_wmean_var_weighted=float(np.sum(d2[k] * inc) / d2[k].sum()))
            ss = np.abs(v[k] - base[k]) / np.maximum(sa[k].sum(1), 1e-300); r[f'q_lt_{th}'].update(seedsum_over_seedabs_median=float(np.median(ss)), seedsum_over_seedabs_wmean=float(np.sum(w[k] * ss) / w[k].sum()))
            ov = np.abs(v[k] / base[k]); r[f'q_lt_{th}'].update(abs_psi_over_abs_incumbent_median=float(np.median(ov)))
            jm = int(np.argmax(np.abs(a))); tj = sa[k, jm] / np.abs(v[k]); r[f'q_lt_{th}']['jmax'] = dict(j=jm, a=float(a[jm]), term_over_psi_median=float(np.median(tj)), wmean=float(np.sum(w[k] * tj) / w[k].sum()), max=float(tj.max()), frac_rows_where_largest_seed_term=float(np.mean(np.argmax(sa[k], 1) == jm)))
    rr = (v / T) ** 2
    for pc in (0.99, 0.999):
        thr = wq(rr, w, pc); k = rr > thr; r[f'psi_over_T_sq_above_p{pc}'] = dict(thr=thr, n=int(k.sum()), weight=wsum(w, k), var_share=float(d2[k].sum() / var))
    r['q_min'] = float(q.min()); r['T_evaluated'] = 'T = psi_3 + alpha (H psi_3 - E psi_3), local-energy pass on these rows (BE.hpsi of psi_3)'; out[tag] = r; log(tag + ' ' + json.dumps(r)); return r
# ---- Q1
stz = f'{D}/r4fit/loop_{os.path.basename(stp).replace("loop_", "").replace(".npz", "")}_state.npz'
# ---- pool-row q stats of this state (Q3 null reference when mode == null; reference otherwise)
p = BE.values(f1, pool); w = weights_of(p); tp = RND.tvals(f1, pool, ALPHA, EV, 0.0, 0.0)[2]; v, base, sa, tot, q = qstats(f, a, sd, pool, w); dis = np.sign(v) * np.sign(p) != np.sign(tp) * np.sign(p)
wb = (v / p) ** 2; wb = wb / wb.sum()
out['pool_rows_this_state'] = dict(n=int(len(pool)), n_q_lt_0p1=int((q < 0.1).sum()), loss_weight_q_lt_0p1=wsum(w, q < 0.1), born_weight_q_lt_0p1=wsum(wb, q < 0.1), n_q_lt_0p3=int((q < 0.3).sum()), loss_weight_q_lt_0p3=wsum(w, q < 0.3), sign_differs_from_target_loss_weight=wsum(w, np.sign(v) != np.sign(tp)), n_sign_differs=int((np.sign(v) != np.sign(tp)).sum()))
log('pool_rows_this_state ' + json.dumps(out['pool_rows_this_state']))
SKIP = os.environ.get('SKIP', '')
if mode == 'seed' and 'q2' not in SKIP:
    # ---- Q2 frozen-linear: f = psi_3's f, a from the closed-form amplitude LS (same 16 bonds, ridge grid of ws8ep_bond: lam x trace/dim, best by held-out R2)
    sel = np.load(f'{D}/r4fit/rnd_r4_sel.npz'); ws_ = sel['rows'].astype(np.uint64); gs = sel['gid']; tr, he = groups(gs); P, H = BE.hpsi(f1, 1.0, ws_); y = ALPHA * (H / P - EV)
    v0, S0 = BE.sdval(f1, sd, np.zeros(sd.k), ws_); Z = S0 / v0[:, None]; assert np.allclose(np.abs(v0), np.abs(P), rtol=1e-7); G = Z[tr].T @ Z[tr]; sc = np.trace(G) / G.shape[0]; b = Z[tr].T @ y[tr]; best = None; scan = {}
    for lam in [1e-8, 1e-6, 1e-4, 1e-2]:
        al = np.linalg.solve(G + lam * sc * np.eye(sd.k), b); r2 = lambda idx: float(1 - np.sum((y[idx] - Z[idx] @ al) ** 2) / np.sum(y[idx] ** 2)); scan[f'{lam:g}'] = dict(R2_train=r2(tr), R2_held=r2(he), a=al.tolist())
        if best is None or scan[f'{lam:g}']['R2_held'] > scan[best]['R2_held']: best = f'{lam:g}'
    al = np.array(scan[best]['a']); vl, Sl = BE.sdval(f1, sd, al, pool); basel = vl - Sl @ al; totl = np.abs(basel) + (np.abs(Sl) * np.abs(al)[None]).sum(1); ql = np.abs(vl) / totl; wbl = (vl / p) ** 2; wbl = wbl / wbl.sum()
    out['Q2_frozen_linear'] = dict(rows='pool', n=int(len(pool)), fit_rows_sel=int(len(ws_)), ridge_best=best, scan={k: dict(R2_train=v_['R2_train'], R2_held=v_['R2_held']) for k, v_ in scan.items()}, a=al.tolist(), n_q_lt_0p1=int((ql < 0.1).sum()), loss_weight_q_lt_0p1=wsum(w, ql < 0.1), born_weight_q_lt_0p1=wsum(wbl, ql < 0.1),
        n_q_lt_0p3=int((ql < 0.3).sum()), loss_weight_q_lt_0p3=wsum(w, ql < 0.3), n_sign_differs_from_target=int((np.sign(vl) != np.sign(tp)).sum()), loss_weight_sign_differs_from_target=wsum(w, np.sign(vl) != np.sign(tp)), born_weight_sign_differs_from_target=wsum(wbl, np.sign(vl) != np.sign(tp)),
        reference_start_psi3_sign_differs_from_target_loss_weight=wsum(w, np.sign(p) != np.sign(tp)))
    log('Q2 ' + json.dumps(out['Q2_frozen_linear']))
if mode == 'seed':
    # ---- Q3 target as 1 + 256 terms on the first nq3 pool rows: T0 = psi (1 - alpha E + alpha hd), T_b = alpha J_b/2 psi(y_b) for antiparallel bonds
    x = pool[:nq3]; px = p[:nq3]; sig = S.unpack(x); hd = 0.25 * (sig[:, S.BI] * sig[:, S.BJ] * S.JB[None]).sum(1); T0 = px * (1 - ALPHA * EV + ALPHA * hd); Tb = np.zeros((len(x), len(S.BI))); t0 = time.time()
    for bb in range(len(S.BI)):
        pb, qb = int(S.BI[bb]), int(S.BJ[bb]); idx = np.nonzero(sig[:, pb] != sig[:, qb])[0]
        if len(idx): y_ = x[idx] ^ (np.uint64(1) << np.uint64(pb)) ^ (np.uint64(1) << np.uint64(qb)); Tb[idx, bb] = ALPHA * 0.5 * S.JB[bb] * BE.values(f1, y_)
    tt = T0 + Tb.sum(1); err = float(np.max(np.abs(tt - tp[:nq3]) / np.maximum(np.abs(tp[:nq3]), 1e-300))); tot3 = np.abs(T0) + np.abs(Tb).sum(1); q3 = np.abs(tt) / tot3; w3 = weights_of(px); w3b = (tt / px) ** 2; w3b = w3b / w3b.sum()
    out['Q3_target_257_terms'] = dict(rows='first %d pool rows' % len(x), n=int(len(x)), identity_max_rel_err=err, wall=time.time() - t0, n_q_lt_0p1=int((q3 < 0.1).sum()), loss_weight_q_lt_0p1=wsum(w3, q3 < 0.1), born_weight_q_lt_0p1=wsum(w3b, q3 < 0.1), n_q_lt_0p3=int((q3 < 0.3).sum()), loss_weight_q_lt_0p3=wsum(w3, q3 < 0.3), born_weight_q_lt_0p3=wsum(w3b, q3 < 0.3), q_median=float(np.median(q3)), incumbent_share_median=float(np.median(np.abs(T0) / tot3)))
    log('Q3 ' + json.dumps(out['Q3_target_257_terms']))
json.dump(out, open(outp, 'w'), indent=1, default=float)
if os.path.exists(stz): own_block(np.ascontiguousarray(np.load(stz, allow_pickle=True)['wphi'], np.uint64), False, 'Q1_A_stage3_walkers'); json.dump(out, open(outp, 'w'), indent=1, default=float)
own_block(np.concatenate([pool, c0])[:int(os.environ.get('NB', 8192))], True, 'Q1_B_start_rows_reweighted')
json.dump(out, open(outp, 'w'), indent=1, default=float)
