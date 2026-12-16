"""ws8sdlm.py: LM / Gauss-Newton fit of the SEEDED whole state Phi(x, a) = P D_f + sum_j a_j P D_{f'_j(f)} (ws8sdlib) to the target t; identical scheme to ws8lm.fit (Marquardt diagonal with the floor 1e-6 max,
c by least squares after every step, gauge |Phi|_w = 1 by scaling f (and the additive null changes R_j with it: Seeds.rescale), relative-gain stop) with the parameter vector (x (2016), a (k)) and the
J^T J / J^T r accumulation delegated to the backend (BE.sdjtj).  The coefficients a start at a0 (zero in round 4).  Counters: LM trial steps rejected, non-finite trial values."""
import time
import numpy as np
import scipy.linalg as sla
import ppsum8lib as S


def fit(BE, D, f0, a0, sd, Ns, seed, tag, maxit=10, dg_floor=1e-6, max_rej=20, log=print, small_stop=3):
    rng = np.random.default_rng(seed); idx = np.sort(rng.choice(D.train, min(Ns, len(D.train)), replace=False)); cs = np.ascontiguousarray(D.words[idx]); tt, w = D.target(idx)
    tw = float(np.sum(w * tt ** 2)); x = S.f_to_x(f0); a = np.array(a0, float); t1 = time.time(); n = S.n; k = sd.k; cnt = dict(rejected=0, nonfinite=0, nonfinite_step=0)

    def phis(x_, a_): return BE.sdval(S.x_to_f(x_), sd, a_, cs)[0]

    def gauge(x_, Phi):
        nr = np.sqrt(np.sum(w * Phi ** 2)); s = nr ** (-1.0 / n); sd.rescale(s); return x_ * s, Phi / nr

    def ls_c(Phi): return float(np.sum(w * tt * Phi) / np.sum(w * Phi * Phi))
    Phi = phis(x, a); x, Phi = gauge(x, Phi); c = ls_c(Phi); loss = float(np.sum(w * (c * Phi - tt) ** 2) / tw); lam = 1e-3; hist = [loss]; small = 0; it = 0
    log(f'PROGRESS fit {tag} rows {len(idx)} it 0 loss {loss:.5e} ({time.time() - t1:.0f}s)')
    while it < maxit:
        it += 1; ti = time.time(); v, JTJ, g = BE.sdjtj(S.x_to_f(x), sd, a, cs, tt, w, c)
        dg = np.maximum(np.diag(JTJ), dg_floor * np.diag(JTJ).max()); ok = False; ntr = 0
        for rej in range(max_rej):
            Aq = JTJ + lam * np.diag(dg); ntr += 1
            try: step = -sla.solve(Aq, g, assume_a='pos')
            except Exception: step = -np.linalg.lstsq(Aq, g, rcond=None)[0]
            ln = np.inf
            if np.all(np.isfinite(step)):
                xn = x + step[:S.NX]; an = a + step[S.NX:S.NX + k]; Pn = phis(xn, an)
                if np.all(np.isfinite(Pn)):
                    cn = ls_c(Pn); ln = float(np.sum(w * (cn * Pn - tt) ** 2) / tw)
                else: cnt['nonfinite'] += 1
            else: cnt['nonfinite_step'] += 1
            if ln < loss: ok = True; break
            cnt['rejected'] += 1; lam *= 5.0
        if not ok: log(f'fit {tag}: no step lowers the loss (lambda {lam:.1e}); stop'); break
        rel = (loss - ln) / loss; a = an; x, Phi = gauge(xn, Pn); c = ls_c(Phi); loss = float(np.sum(w * (c * Phi - tt) ** 2) / tw); lam = max(lam / 3.0, 1e-8); hist.append(loss)
        log(f'PROGRESS fit {tag} it {it} loss {loss:.5e} rel_gain {rel:.2e} lambda {lam:.1e} trials {ntr} max|a| {np.abs(a).max():.3e} iter {time.time() - ti:.0f}s ({time.time() - t1:.0f}s)')
        small = small + 1 if rel < 1e-3 else 0
        if small >= small_stop or loss < 1e-14: break
    return dict(f=S.x_to_f(x), a=a, c=c, train_loss=loss, iters=it, hist=hist, n_rows=int(len(idx)), wall=time.time() - t1, lm_counts=cnt)
