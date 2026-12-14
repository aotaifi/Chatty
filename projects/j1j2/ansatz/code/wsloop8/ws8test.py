"""ws8test.py: kernels / targets known cases (local): pp_hpsi_off vs ppsum8lib.pp_hpsi; c = 0 target == Lanczos-only row by row; ht_two_hop (neighbour form) == H^2 form at c = 0; broken: c != 0 changes t."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, ws8lib as W, ppsum8lib as S
w, ch = W.pool_rows(); idx = np.arange(0, len(w), 5000)[:24]; c = w[idx]
st = W.Start(c=0.0); q = st.quant(c); p, h = st.psi_h(c)
print('psi', np.abs(q['psi'] - p).max(), 'h', np.abs(q['h'] - h).max())
tl = p + st.alpha * (h - st.E * p); print('c=0 row-by-row', np.abs(st.t_q(q) - tl).max())
_, _, ht = st.ht_two_hop(c)
sig = S.unpack(c); hd = 0.25 * (sig[:, S.BI] * sig[:, S.BJ] * S.JB[None]).sum(1); h2 = hd * h
for b in range(len(S.BI)):
    pb, qb = int(S.BI[b]), int(S.BJ[b]); ii = np.nonzero(sig[:, pb] != sig[:, qb])[0]
    y = c[ii] ^ (np.uint64(1) << np.uint64(pb)) ^ (np.uint64(1) << np.uint64(qb)); _, hy = st.psi_h(y); h2[ii] += 0.5 * S.JB[b] * hy
htold = h + st.alpha * (h2 - st.E * h); print('two-hop forms', np.abs(ht - htold).max() / np.abs(htold).max())
st2 = W.Start(c=1.3); q2 = st2.quant(c); a2 = W.add_of(q2, 1.3); print('c=1.3 add range', a2.min(), a2.max(), 'nonode', (a2 > -60).mean(), 'differs', np.abs(st2.t_q(q2) - tl).max() > 1e-6)
print('SK/psi range', q2['SK'].min(), q2['SK'].max())
