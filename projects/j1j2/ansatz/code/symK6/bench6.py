import sys, time, numpy as np
sys.path.insert(0, '.')
import symk6lib as S
RUN = '/project/theorie/a/A.Otaifi/Chatty/runs/rbmpp6/runs/'
geo = S.Geo(6, 0.5)
z = np.load('/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz'); reps = z['reps']
P = dict(np.load(RUN + 'rpT4_sr2_17164867/params_final.npz')); print({k: v.shape for k, v in P.items()}, P.get('rbm'))
t = time.time(); R = S.build_reps(geo, reps[:200000]); print('reps from 200k full reps', len(R), time.time() - t)
sub = reps[::3000][:5000]
S.log_psi(geo, sub[:10], P, 'simple')
t = time.time(); l = S.log_psi(geo, sub[:2000], P, 'simple'); dt = time.time() - t; print('psi simple 2000 states', dt, 's  ->', dt / 2000 * 1.26e8 / 3600, 'thread-h for 126M (threads', S.nb.get_num_threads(), ')')
t = time.time(); lF = S.log_psi(geo, sub, P, 'full'); print('psi full 5000', time.time() - t)
# known case: stored table_A (guide = real combination of the full-projected state)
st = np.load(RUN + 'rpTabA_17168764/sym_tables_A.npz'); n = z['orbit'].astype(float)
j = np.searchsorted(reps, sub)
la = st['lP'][j]; sA = st['sP'][j]
psi = np.exp(lF - lF.real.max())
# stored g = c0 Re + c1 Im of exp(l) with c from the table; table im_weight ~ 1e-26 -> real up to global phase
ph = np.angle(psi[np.argmax(np.abs(psi))])
g = (psi * np.exp(-1j * ph)).real
r = np.log(np.abs(g) + 1e-300) - (la + np.log(1.0)) 
sel = np.abs(g) > 1e-6 * np.abs(g).max()
print('log|psi_full| - stored lP: spread', np.ptp(r[sel]), ' sign agree', np.mean(np.sign(g[sel]) * sA[sel] == np.sign(g[sel] * sA[sel])[0]), 'im frac', np.abs((psi * np.exp(-1j * ph)).imag).max() / np.abs(g).max())
print('sign product constant?', set(np.unique(np.sign(g[sel]) * sA[sel])))
