"""vmc8.py: VMC of a symmetric pair-product sum on its OWN Born distribution (ppsum8lib.walk: Metropolis bond exchanges with rank-2 fast
updates, inverses rebuilt at every block), the independent check of the reweighted energy of the fitted T = 1 state (FN-lead via the amp
lead, 2026-12-10 07:1x).  usage: python vmc8.py OUT STATE [STATE ...]   STATE in pp_id (the optimised pure pair product as it is, identity
image only), pp_sym (its 1024-image sum, no fit), fit_T1 (fit_T1.npz of runs/j1j2/ppsum_8x8_fitK).
Two independent chains per state: A = W walkers started on K's held-out Born rows (chains % 5 == 3), B = W walkers from random S^z = 0
configurations (opposite start); a block = NPICK bond picks per walker then E_L of every walker (ppsum8lib.hpsi); series = walker-mean E_L
per block, one per chain, in time order -> quotable.check_series with burn = BURN blocks.  Stop per state when the error <= target or, for
fit_T1, when E_rel separates from 0 and from 3e-4 at 3 sigma (error of E_S only; E_K's own error 3.1e-5 rel is quoted beside), or at the
state's core-h cap; the whole run stops at CAP_CORE_H.  Writes OUT/vmc_<state>.json and OUT/vmc_<state>_E_{A,B}.npy.
Also (fit_T1): the Hill tail index of w = |S/K|^2 on K's held-out rows (the reweighting weights; index > 2 = finite variance)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
import ppsum8lib as S
import quotable as Q

INP = '/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sign_r2/inputs'
RUN = '/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_8x8_fitK'
E_K = -31.9157865689746; E_K_ERR = 0.0009922700341382985
NC = int(os.environ.get('NUMBA_NUM_THREADS', '1')); T0 = time.time()
W = int(os.environ.get('WALKERS', '256')); NPICK = int(os.environ.get('NPICK', '128')); BURN = int(os.environ.get('BURN', '60'))
CAP = float(os.environ.get('CAP_CORE_H', '380'))
# per state: (target abs error on E, state core-h cap)
TGT = {'pp_id': (1.0e-3, 30.0), 'pp_sym': (3.0e-3, 60.0), 'fit_T1': (2e-5 * abs(E_K), 300.0)}


def log(m):
    print(f'[{time.strftime("%m-%d %H:%M:%S")} {time.time() - T0:7.0f}s] {m}', flush=True)


def core_h():
    return (time.time() - T0) * NC / 3600.0


def state(name):
    f0 = np.load(f'{INP}/pp_params_final.npz')['f']; f0 = 0.5 * (f0 + f0.T); np.fill_diagonal(f0, 0.0)
    if name == 'pp_id': return np.array([f0]), np.array([1.0]), (S.IMG[:1], S.FL[:1], S.INV[:1])
    if name == 'pp_sym': return np.array([f0]), np.array([1.0]), (S.IMG, S.FL, S.INV)
    z = np.load(f'{RUN}/fit_T1.npz'); return z['fs'], z['c'], (S.IMG, S.FL, S.INV)


def hpsi_img(fs, cs, codes, im):
    P, H, ns = S.pp_hpsi(np.ascontiguousarray(fs, np.float64), np.ascontiguousarray(cs, np.float64), np.ascontiguousarray(codes, np.uint64),
                         im[0], im[1], im[2], S.BI, S.BJ, S.JB)
    return H / P


def starts(rng):
    e = np.load(f'{INP}/eval_K.npz'); held = np.where(e['chain'] % 5 == 3)[0]
    A = e['words'][rng.choice(held, W, replace=False)].astype(np.uint64)
    X = np.ones((W, S.N)); X[:, S.N // 2:] = -1
    for r in range(W): rng.shuffle(X[r])
    return A, S.pack(X)


def run_state(OUT, name, seed):
    fs, cs, im = state(name); tgt, scap = TGT[name]; t_s = core_h()
    rng = np.random.default_rng(seed); cA, cB = starts(rng)
    ser = {'A': [], 'B': []}; cur = {'A': cA, 'B': cB}; acc = {'A': [0, 0], 'B': [0, 0]}; dmax = 0.0; blk = 0; res = None
    while True:
        blk += 1
        for ch in ('A', 'B'):
            sd = rng.integers(1, 2 ** 62, W).astype(np.uint64)
            cur[ch], a, at, dr = S.walk(fs, cs, cur[ch], NPICK, sd, *im)
            acc[ch][0] += int(a.sum()); acc[ch][1] += int(at.sum()); dmax = max(dmax, float(dr.max()))
            ser[ch].append(float(np.mean(hpsi_img(fs, cs, cur[ch], im))))
        if blk % 20 == 0 or blk == 1:
            log(f'PROGRESS vmc {name} block {blk} E_A {np.mean(ser["A"][BURN:] or [np.nan]):.5f} E_B {np.mean(ser["B"][BURN:] or [np.nan]):.5f} '
                f'acc {acc["A"][0] / max(1, acc["A"][1]):.3f} drift {dmax:.1e} core-h {core_h():.1f}')
        if blk >= BURN + 50 and blk % 20 == 0:
            a_ = np.array(ser['A'][BURN:]); b_ = np.array(ser['B'][BURN:])
            rc, lines = Q.check_series(f'E_{name}', [a_, b_], names=['A', 'B']); verdict = lines[0]
            try:
                import argparse
                val, err, fails, info = Q.run_series(argparse.Namespace(files=['A', 'B'], burn=0, plot=None), [a_, b_])
            except Exception as ex:
                log(f'run_series error {ex}'); continue
            if not (np.isfinite(val) and np.isfinite(err)): continue
            rel = (val - E_K) / abs(E_K); rel_e = err / abs(E_K)
            sep = name == 'fit_T1' and abs(rel) > 3 * rel_e and abs(rel - 3e-4) > 3 * rel_e
            stop = (rc == 0 and (err <= tgt or sep)) or core_h() - t_s > scap or core_h() > CAP
            if stop:
                why = 'cap' if rc != 0 or not (err <= tgt or sep) else ('target' if err <= tgt else 'separated')
                res = dict(state=name, E=val, E_err=err, verdict=verdict, E_rel=rel, E_rel_err=rel_e, E_rel_err_with_EK=float(np.hypot(err, E_K_ERR) / abs(E_K)),
                           chain_means=[float(a_.mean()), float(b_.mean())], blocks=blk, burn=BURN, walkers=W, npick=NPICK, acc=acc['A'][0] / max(1, acc['A'][1]),
                           drift_max=dmax, stop=why, core_h=core_h() - t_s, var_EL_proxy=None)
                break
    np.save(f'{OUT}/vmc_{name}_E_A.npy', np.array(ser['A'])); np.save(f'{OUT}/vmc_{name}_E_B.npy', np.array(ser['B']))
    json.dump(res, open(f'{OUT}/vmc_{name}.json', 'w'), indent=1, default=float)
    log(f'VMC {name}: E {res["E"]:.5f} +- {res["E_err"]:.5f} rel to E_K {res["E_rel"]:.3e} +- {res["E_rel_err"]:.1e} ({res["stop"]}; {res["verdict"]})')
    return res


def hill(OUT):
    """Hill tail index of w = |S/K|^2 on K's held-out rows for the fitted T = 1 state."""
    from fit8 import Data
    D = Data(); fs, cs, _ = state('fit_T1'); hi = D.held
    P = S.values(fs, D.words[hi], log=log) @ cs
    t, w = D.target(hi); q = w * P ** 2; q = q / q.mean()
    s = np.sort(q)[::-1]; out = {}
    for k in (100, 300, 1000, 3000):
        out[f'k{k}'] = float(1.0 / np.mean(np.log(s[:k] / s[k])))
    out.update(max_over_mean=float(s[0]), ESS=float(q.sum() ** 2 / np.sum(q ** 2)), n=int(len(q)))
    json.dump(out, open(f'{OUT}/hill_fit_T1.json', 'w'), indent=1)
    log(f'HILL fit_T1: ' + ', '.join(f'{k} {v:.4g}' for k, v in out.items()))


if __name__ == '__main__':
    OUT = sys.argv[1]
    for i, nm in enumerate(sys.argv[2:]):
        if nm == 'hill': hill(OUT); continue
        if os.path.exists(f'{OUT}/vmc_{nm}.json'): log(f'{nm} done, skipped'); continue
        run_state(OUT, nm, 1000 + i)
        if core_h() > CAP: log('CAP reached'); break
    log('VMC8 DONE')
