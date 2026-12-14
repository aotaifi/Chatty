"""test_fg.py: log-derivatives vs finite differences of log_psi (6x6, random configs, all parameter blocks), for psi and P psi; plus speed."""
import os, sys, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fglib as F, symk6lib as S
geo = S.Geo(6, 0.5); z = np.load('/project/theorie/a/A.Otaifi/Chatty/runs/rbmpp6/runs/rpT4_sr2_17164867/params_final.npz'); P0 = {k: z[k] for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
R = np.load('/scratch/a/A.Otaifi/symK_6x6_data/R.npy', mmap_mode='r'); rng = np.random.default_rng(1); sel = np.sort(rng.choice(len(R), 6, replace=False)); codes = np.asarray(R[sel])
def psi_real(P, point):
    if not point: return np.exp(S.log_psi(geo, codes, P, 'simple')).real
    tot = 0
    for p in range(8):
        cp = F._apply_tab_vec(geo.tabP, p, codes); tot = tot + np.exp(S.log_psi(geo, cp, P, 'simple'))
    return tot.real / 8
res = {}
for point in (False, True):
    O, l = F.O_proj(geo, codes, P0, 'simple', point); base = psi_real(P0, point); bad = 0; worst = 0
    names = [('f', (a, b)) for a, b in [(0, 1), (5, 17), (30, 2)]] + [('Wre', (3, 4)), ('Wim', (10, 7)), ('bre', (5,)), ('bim', (9,))]
    off = {'f': lambda ix: ix[0] * 36 + ix[1], 'Wre': lambda ix: 1296 + ix[0] * 16 + ix[1], 'Wim': lambda ix: 1296 + 576 + ix[0] * 16 + ix[1], 'bre': lambda ix: 1296 + 1152 + ix[0], 'bim': lambda ix: 1296 + 1152 + 16 + ix[0]}
    for nm, ix in names:
        e = 1e-6; Pp = {k: v.copy() for k, v in P0.items()}; Pm = {k: v.copy() for k, v in P0.items()}; Pp[nm][ix] += e; Pm[nm][ix] -= e
        fd = (psi_real(Pp, point) - psi_real(Pm, point)) / (2 * e) / base; an = O[:, off[nm](ix)]
        worst = max(worst, float(np.max(np.abs(fd - an) / (np.abs(fd) + 1e-3))))
    res['point' if point else 'plain'] = worst; print('P psi' if point else 'psi', 'max rel err of O vs finite difference over blocks:', worst)
    assert worst < 1e-5
# speed
n = 2000; cc = np.asarray(R[:n]); t0 = time.time(); F.val_grad(geo, cc, P0); t1 = time.time(); l = S.log_psi(geo, cc, P0, 'simple'); t2 = time.time()
import numba as nb; print(f'{nb.get_num_threads()} threads: val+grad {t1 - t0:.2f}s, value only {t2 - t1:.2f}s for {n} configs -> core-s per config: {(t1 - t0) * nb.get_num_threads() / n * 1e3:.2f} ms vs {(t2 - t1) * nb.get_num_threads() / n * 1e3:.2f} ms')
print('TEST_FG PASS')
