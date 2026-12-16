"""ws8sdrnd.py: GROWTH ROUND 4, 8x8 (theory doc item 80).  Same pipeline as ws8rnd.py (rounds 2-3): start = the stored psi_3 (1024-image pair product), target t = (1 + alpha (H - E)) psi_3 (c = 0: the PLAIN step),
mixture rows = Born rows of the start (fixed) + Born rows of the current fitted state, MBAR weights, infidelity loss, LM refit (ws8sdlm).  The FORM is the seeded state Phi(x, a) = P D_f + sum_{j<=16} a_j P D_{f'_j(f)}
(ws8sdlib: 16 bond seeds f'_j = Q_bj f Q_bj^T tied to f, or 16 random symmetric rank-2 null seeds f + R_j), f free (2016) and the 16 a_j free from 0.
usage: ws8sdrnd.py OUT DAT TAG START_NPZ [--stages N] [--its K] [--phase prep|fit|all];  env SD_SEEDS (Seeds npz, required for fit), EV (E of the target), EPV (f_J reference, unused at c = 0), ALPHA0, CHOICE (choice json to reuse).
prep: Born rows of the start DAT/rnd_r4_c0.npz (1024 x 32) and DAT/rnd_r4_pool.npz (1024 x 16), (alpha) by the round-2/3 scan at c = 0 (the joint scan of ws8rnd.joint is run; c is forced to 0 and reported if the scan preferred c > 0) -> OUT/choice_r4.json.
fit: stages as ws8rnd.loop with the seeded state; the walkers of the current state use ppsum8lib.walk with the 1 + 16 terms (a = 0: the single term).  final: fresh Born rows of start and final state, I, D, ESS, E_own (1 + 16 term H psi), sign
disagreement with K, with the target t and Born-weighted by the start; cancellation rows (|Phi| < 0.1 x sum of |terms|).  Writes OUT/loop_<TAG>.json and .npz."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W
import ppsum8lib as S
import fit8 as F
import ws8be, ws8sdlm
import ws8rnd as RND
import ws8fit as FIT
import ws8sdlib as SD
BE = ws8be.backend(); log = W.log
NW = RND.NW; NS = RND.NS; THIN = RND.THIN; BURN0 = RND.BURN0; BURN = RND.BURN; NPOOLW = RND.NPOOLW; NPOOLS = RND.NPOOLS


def sample_sd(f, a, sd, start, nburn, nsamp, rng):
    cur = np.array(start, np.uint64); nw = len(cur); zero = not np.any(np.asarray(a) != 0)
    fs, cs = sd.terms(f, a, 1.0)
    def adv(ns):
        if zero: o, acc, dr = BE.walk(f, 1.0, cur, ns, rng)
        else: o, acc, dr = BE.walkT(fs, cs, cur, ns, rng)
        return o, acc, dr
    cur, acc, dr = adv(nburn); log(f'sample: burn {nburn} sweeps acc {acc:.3f} drift {dr:.1e} terms {1 if zero else len(cs)}'); rows = []; gid = []
    for s in range(nsamp):
        cur, acc, dr = adv(THIN); rows.append(cur.copy()); gid.append(np.arange(nw))
    return np.concatenate(rows), np.concatenate(gid), cur


class MixS(RND.Mix2):
    """Mix2 with the fitted-state values given (seeded state)."""
    def __init__(self, words, comp, gid, tp, phi):
        self.words = np.ascontiguousarray(words, np.uint64); self.comp = comp; self.gid = gid; self.n = len(words); self.p, self.h, self.t = tp; self.phi = phi
        lu = np.stack([2 * W.logabs(self.p), 2 * W.logabs(self.phi)], 1); self.shift = np.median(lu, 0); self.lz, self.lq = W.mbar(np.where(np.isfinite(lu), lu - self.shift[None], -700), comp, 2)
        self.sc = float(np.median(np.abs(self.t))); self.w = np.exp(-self.lq); self.w = self.w / np.median(self.w); self.tt = self.t / self.sc
        hold = (gid % 20) >= 17; self.held = np.where(hold)[0]; self.train = np.where(~hold)[0]


def cancel_report(M, f, a, sd, idx, c=None):
    """rows where the pieces nearly cancel: q = |Phi| / (|P D_f| + sum_j |a_j S_j|) < 0.1 / 0.01 over rows idx: count and share of the weighted loss sum w (c Phi - t)^2."""
    v, Sv = BE.sdval(f, sd, a, M.words[idx]); base = v - Sv @ a; tot = np.abs(base) + (np.abs(Sv) * np.abs(a)[None, :]).sum(1); q = np.abs(v) / np.maximum(tot, 1e-300)
    w, t = M.w[idx], M.tt[idx]; c = np.sum(w * t * v) / np.sum(w * v * v) if c is None else c; e = w * (c * v - t) ** 2; r = dict(n=int(len(idx)))
    for th in (0.1, 0.01):
        m = q < th; r[f'n_q_lt_{th}'] = int(m.sum()); r[f'loss_share_q_lt_{th}'] = float(e[m].sum() / e.sum()); r[f'weight_share_q_lt_{th}'] = float(w[m].sum() / w.sum())
    r['q_min'] = float(q.min()); r['q_median'] = float(np.median(q)); r['base_share_median'] = float(np.median(np.abs(base) / np.maximum(tot, 1e-300))); return r


def loop(OUT, DAT, tag, f1, sd, ch, E, EP, c0rows, stages, its, f_init):
    alpha, c = ch['alpha'], 0.0; rng = np.random.default_rng(4321 + abs(hash(tag)) % 1000); w0, g0 = c0rows; f = f_init.copy(); a = np.zeros(sd.k); wphi = RND.starts(rng, NW); hist = []; ckp = f'{DAT}/loop_{tag}_state.npz'; stage0 = 0
    if os.path.exists(ckp):
        z = np.load(ckp, allow_pickle=True); f = z['f']; a = z['a']; stage0 = int(z['stage']); wphi = z['wphi']; hist = list(z['hist'])
        if sd.kind == 'rand': sd.u1 = z['u1']; sd.u2 = z['u2']
        log(f'resumed after stage {stage0}')
    for r in range(stage0, stages):
        pr, pg, wphi = sample_sd(f, a, sd, wphi, BURN0 if r == 0 else BURN, NS, rng)
        words = np.concatenate([w0, pr]); comp = np.concatenate([np.zeros(len(w0), int), np.ones(len(pr), int)]); gid = np.concatenate([g0, pg])
        tp = RND.tvals(f1, words, alpha, E, 0.0, EP); phi0 = BE.sdval(f, sd, a, words)[0]; M = MixS(words, comp, gid, tp, phi0)
        log(f'stage {r}: rows {M.n} (start {len(w0)}, phi {len(pr)}), logZ {M.lz}, train {len(M.train)} held {len(M.held)}')
        m0 = FIT.metrics(M, M.phi, M.held); log(f'stage {r} start held-out ' + json.dumps(m0))
        ft = ws8sdlm.fit(BE, M, f, a, sd, len(M.train), 100 + r, f'{tag}_s{r}', maxit=its, log=log)
        f, a = ft['f'], ft['a']; vals = BE.sdval(f, sd, a, M.words)[0]; mh = FIT.metrics(M, vals, M.held); mt = FIT.metrics(M, vals, M.train)
        log(f'stage {r} END held ' + json.dumps(mh)); log(f'stage {r} END train ' + json.dumps(mt)); cr = cancel_report(M, f, a, sd, np.arange(M.n)); log(f'stage {r} cancel ' + json.dumps(cr))
        hist.append(dict(stage=r, held=mh, train=mt, start_held=m0, iters=ft['iters'], train_loss=ft['train_loss'], lm_counts=ft['lm_counts'], a=a.tolist(), cancel=cr, logZ=M.lz.tolist(), wall=ft['wall']))
        np.savez(ckp, f=f, a=a, stage=r + 1, wphi=wphi, hist=np.array(hist, dtype=object), u1=getattr(sd, 'u1', 0), u2=getattr(sd, 'u2', 0))
    return f, a, hist, alpha


def final_eval(f1, f, a, sd, alpha, E, EP, rng):
    w0, g0, _ = sample_sd(f1, np.zeros(sd.k), sd, RND.starts(rng, NW), BURN0, 16, rng); wp, gp, _ = sample_sd(f, a, sd, RND.starts(rng, NW), BURN0, 16, rng)
    words = np.concatenate([w0, wp]); comp = np.concatenate([np.zeros(len(w0), int), np.ones(len(wp), int)]); gid = np.concatenate([g0, gp])
    tp = RND.tvals(f1, words, alpha, E, 0.0, EP); phi, Sv = BE.sdval(f, sd, a, words); M = MixS(words, comp, gid, tp, phi); allr = np.arange(M.n); res = dict(n_rows=int(M.n), logZ=M.lz.tolist())
    res['I_held_out'] = FIT.metrics(M, M.phi, allr); res['D_mixture'] = FIT.metrics(M, M.p, allr); res['residual'] = FIT.residual_report(M, M.phi, allr); res['cancel'] = cancel_report(M, f, a, sd, allr)
    fs, cs = sd.terms(f, a, 1.0); i1 = np.where(comp == 1)[0]; P, H = BE.hpsiT(fs, cs, M.words[i1]); el = H / P
    res['E_own'] = float(el.mean()); res['E_own_err'] = W.boot_chain(gid[i1], lambda s: el[s].mean()); res['E_own_rel_K_FN'] = (res['E_own'] - W.K_FN) / abs(W.K_FN); res['var_EL_own'] = float(el.var())
    i0 = np.where(comp == 0)[0]; el0 = M.h[i0] / M.p[i0]; res['E_start_fresh'] = float(el0.mean()); res['E_start_err'] = W.boot_chain(gid[i0], lambda s: el0[s].mean()); res['var_EL_start'] = float(el0.var())
    s2 = res['var_EL_start']; res['D_analytic'] = alpha * alpha * s2 / (1 + alpha * alpha * s2)
    sg = np.sign(M.phi); st = np.sign(M.t); dis = (sg != st).astype(float); wt = M.w * M.t ** 2; wp0 = M.w * M.p ** 2
    res['sign_disagreement_target_t2weighted'] = float((wt * dis).sum() / wt.sum()); res['sign_disagreement_target_startBorn'] = float((wp0 * dis).sum() / wp0.sum()); res['sign_disagreement_target_unweighted_mixture_rows'] = float(dis.mean())
    sgp = np.sign(M.p); dis0 = (sgp != st).astype(float); res['sign_disagreement_start_vs_target_t2weighted'] = float((wt * dis0).sum() / wt.sum())
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('OUT'); ap.add_argument('DAT'); ap.add_argument('TAG'); ap.add_argument('START'); ap.add_argument('--stages', type=int, default=3); ap.add_argument('--its', type=int, default=8)
    ap.add_argument('--phase', default='all'); ap.add_argument('--alpha0', type=float, default=-0.13329865324313458); a_ = ap.parse_args(); OUT, DAT, tag = a_.OUT, a_.DAT, a_.TAG; os.makedirs(OUT, exist_ok=True); os.makedirs(DAT, exist_ok=True)
    E = float(os.environ['EV']); EP = float(os.environ['EPV']); z = np.load(a_.START); f1 = np.array(z['f'], float); rng = np.random.default_rng(99)
    cp = os.environ.get('CHOICE') or f'{OUT}/choice_r4.json'
    if a_.phase in ('prep', 'all'):
        pw, pg = RND.get_rows(DAT, 'rnd_r4_pool', f1, 1.0, NPOOLW, NPOOLS, BURN0, rng); c0 = RND.get_rows(DAT, 'rnd_r4_c0', f1, 1.0, NW, NS, BURN0, rng)
        if not os.path.exists(cp):
            ch = RND.joint(OUT, DAT, 'r4', f1, a_.alpha0, E, EP, pw, pg)
            if ch['c'] != 0.0:
                t0 = ch['table']['0.0']; log(f'scan preferred c = {ch["c"]} (3 sigma rule); round 4 uses the plain step c = 0 (alpha {t0["s_opt"] * a_.alpha0:.6f})'); ch.update(c_scan_preferred=ch['c'], c=0.0, s_star=t0['s_opt'], alpha=t0['s_opt'] * a_.alpha0, E_var_t=t0['E'], E_var_t_rel_K_FN=t0['rel_K_FN'])
            ch['E_target'] = E; ch['EP'] = EP; json.dump(ch, open(cp, 'w'), indent=1, default=float)
        log('PREP DONE')
    if a_.phase == 'prep': return
    ch = json.load(open(cp)); c0 = RND.get_rows(DAT, 'rnd_r4_c0', f1, 1.0, NW, NS, BURN0, rng); sd = SD.Seeds.from_npz(os.environ['SD_SEEDS']); log(f'seeds {sd.kind} k {sd.k} alpha {ch["alpha"]:.6f} E {E} stages {a_.stages} its {a_.its}')
    known = os.environ.get('KNOWN', '')
    f, a, hist, alpha = loop(OUT, DAT, tag, f1, sd, ch, E, EP, c0, a_.stages, a_.its, f1)
    res = final_eval(f1, f, a, sd, alpha, E, EP, np.random.default_rng(777)); res.update(tag=tag, alpha_used=alpha, E_used=E, EP_used=EP, stages=hist, choice=ch, a=a.tolist(), abs_a_sorted=sorted(np.abs(a).tolist(), reverse=True), seeds=os.environ['SD_SEEDS'], seed_kind=sd.kind)
    e = np.load(F.INP + '/eval_K.npz'); lk = e['lnB_K']; sK = np.where(np.cos(lk.imag) >= 0, 1.0, -1.0); wk = e['words'].astype(np.uint64); sub = np.arange(len(wk)); wk = wk[sub]; sK = sK[sub]
    P = BE.sdval(f, sd, a, wk)[0]; ov = np.sign(np.sum(np.sign(P) * sK)); dis = (np.sign(P) * ov != sK); res['sign_disagreement_K'] = float(dis.mean()); res['sign_disagreement_K_err'] = W.boot_chain(e['chain'][sub], lambda s: dis[s].mean()); res['sign_rows'] = int(len(wk))
    P0 = BE.values(f1, wk); ov0 = np.sign(np.sum(np.sign(P0) * sK)); d0 = (np.sign(P0) * ov0 != sK); res['sign_disagreement_K_start'] = float(d0.mean())
    ev = res['E_start_fresh']; ec = ch['E_var_t']; res['kept_share_var'] = dict(E_start=ev, E_own=res['E_own'], E_var_t=ec, share=float((ev - res['E_own']) / (ev - ec)), note='(E_var[start] - E_var[stored]) / (E_var[start] - E_var[t]); E_var[t] from the pool scan, E_start and E_own from fresh own rows')
    json.dump(res, open(f'{OUT}/loop_{tag}.json', 'w'), indent=1, default=float); np.savez(f'{OUT}/loop_{tag}.npz', f=f, a=a, c=1.0, u1=getattr(sd, 'u1', 0), u2=getattr(sd, 'u2', 0), kind=sd.kind, bonds=np.array(getattr(sd, 'bonds', [])))
    log(f'LOOP DONE {tag}: I held-out {res["I_held_out"]["infidelity"]:.3e}, D mixture {res["D_mixture"]["infidelity"]:.3e}, D analytic {res["D_analytic"]:.3e}, E_own rel K_FN {res["E_own_rel_K_FN"]:.3e}, E_start {res["E_start_fresh"]:.5f}, kept share {res["kept_share_var"]["share"]:.3f}')


if __name__ == '__main__': main()
