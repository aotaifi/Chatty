"""ws8vmc.py OUT NPZ [--tag T]: own-sample VMC of the stored state (NPZ: f, c), 1024 images, ppsum8lib.walk.  Two chains: A = walkers started on psi_0's Born rows
(pool chains >= 512), B = walkers from random S^z = 0 configurations (opposite start).  Block = NPICK bond picks per walker then walker-mean E_L.  Series -> quotable
(check_series + run_series); stop when error <= TGT_REL * |K_FN| (default 1e-4) with QUOTABLE, or at CAP_CORE_H.  Writes OUT/vmc_<tag>.json, _E_A.npy, _E_B.npy."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W
import ppsum8lib as S
import quotable as Q
NC = int(os.environ.get('NUMBA_NUM_THREADS', '1')); WK = int(os.environ.get('WALKERS', '256')); NPICK = int(os.environ.get('NPICK', '128')); BURN = int(os.environ.get('BURN', '60'))
TGT = float(os.environ.get('TGT_REL', '1e-4')) * abs(W.K_FN); CAP = float(os.environ.get('CAP_CORE_H', '150')); T0 = time.time(); log = W.log
core_h = lambda: (time.time() - T0) * NC / 3600


def main_pool(OUT, f, c, tag, rng, words0, chain0, cA, cB):
    import ws8pool as PL
    pl = PL.Pool(os.environ['WS_POOL'], log=log); NCH = int(os.environ.get('NCHAIN', '4')); per = int(os.environ.get('BLOCKS_PER_TASK', '40'))
    # chains 0,2,.. start on psi_0 Born rows (pool chains >= 512), 1,3,.. from random S^z = 0; each chain is WK walkers; block = NPICK picks + walker-mean E_L
    starts = []
    for k in range(NCH):
        if k % 2 == 0: starts.append(words0[rng.choice(np.where(chain0 >= 512)[0], WK, replace=False)])
        else:
            X = np.ones((WK, S.N)); X[:, S.N // 2:] = -1
            for r in range(WK): rng.shuffle(X[r])
            starts.append(S.pack(X))
    ser = [[] for _ in range(NCH)]; rnd = 0
    while True:
        rnd += 1
        r = pl.map('vmcchain', [(dict(seed=int(rng.integers(1, 2 ** 31)), nblocks=per, npick=NPICK), dict(f=f, c=np.array(c), codes=starts[k])) for k in range(NCH)], tag=' vmcchain')
        for k in range(NCH): ser[k] += list(r[k]['series']); starts[k] = r[k]['codes']
        n = len(ser[0])
        if n < BURN + 50: continue
        arrs = [np.array(x[BURN:]) for x in ser]; names = [f'c{k}' for k in range(NCH)]
        rc, lines = Q.check_series(f'E_{tag}', arrs, names=names)
        import argparse
        try: val, err, fails, info = Q.run_series(argparse.Namespace(files=names, burn=0, plot=None), arrs)
        except Exception as ex: log(f'run_series error {ex}'); continue
        log(f'PROGRESS vmc {tag} blocks/chain {n} E {val:.5f} +- {err:.2e} rc {rc}')
        if (rc == 0 and err <= TGT) or core_h() > CAP:
            res = dict(tag=tag, E=val, E_err=err, verdict=lines[0], rc=int(rc), E_rel_K_FN=(val - W.K_FN) / abs(W.K_FN), E_rel_err=err / abs(W.K_FN), E_rel_K_var=(val - W.E_K_VAR) / abs(W.E_K_VAR),
                       chain_means=[float(np.mean(a)) for a in arrs], blocks=n, burn=BURN, walkers=WK, npick=NPICK, nchains=NCH, npz=os.path.abspath(sys.argv[2]))
            break
    np.save(f'{OUT}/vmc_{tag}_series.npy', np.array(ser)); json.dump(res, open(f'{OUT}/vmc_{tag}.json', 'w'), indent=1, default=float)
    log(f'VMC {tag}: E {res["E"]:.5f} +- {res["E_err"]:.5f} rel K_FN {res["E_rel_K_FN"]:.3e} +- {res["E_rel_err"]:.1e} ({res["verdict"]})')


def main():
    OUT, NPZ = sys.argv[1], sys.argv[2]; tag = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else 'psi1'
    z = np.load(NPZ); f = np.array(z['f']); c = float(z['c']); rng = np.random.default_rng(31)
    words0, chain0 = W.pool_rows(); sel = rng.choice(np.where(chain0 >= 512)[0], WK, replace=False); cA = words0[sel]
    X = np.ones((WK, S.N)); X[:, S.N // 2:] = -1
    for r in range(WK): rng.shuffle(X[r])
    if os.environ.get('WS_POOL'): return main_pool(OUT, f, c, tag, rng, words0, chain0, cA, S.pack(X))
    cur = {'A': cA, 'B': S.pack(X)}; ser = {'A': [], 'B': []}; acc = [0, 0]; blk = 0; dmax = 0.0
    while True:
        blk += 1
        for ch in 'AB':
            sd = rng.integers(1, 2 ** 62, WK).astype(np.uint64)
            cur[ch], a, at, dr = S.walk(np.array([f]), np.array([c]), cur[ch], NPICK, sd); acc[0] += int(a.sum()); acc[1] += int(at.sum()); dmax = max(dmax, float(dr.max()))
            P, H = W.hpsi_im([f], [c], cur[ch], W.IMF); ser[ch].append(float(np.mean(H / P)))
        if blk % 20 == 0 or blk == 1: log(f'PROGRESS vmc {tag} block {blk} E_A {np.mean(ser["A"][BURN:] or [np.nan]):.5f} E_B {np.mean(ser["B"][BURN:] or [np.nan]):.5f} acc {acc[0] / max(1, acc[1]):.3f} drift {dmax:.1e} core-h {core_h():.1f}')
        if blk >= BURN + 50 and blk % 20 == 0:
            a_, b_ = np.array(ser['A'][BURN:]), np.array(ser['B'][BURN:])
            rc, lines = Q.check_series(f'E_{tag}', [a_, b_], names=['A', 'B'])
            import argparse
            try: val, err, fails, info = Q.run_series(argparse.Namespace(files=['A', 'B'], burn=0, plot=None), [a_, b_])
            except Exception as ex: log(f'run_series error {ex}'); continue
            if not (np.isfinite(val) and np.isfinite(err)): continue
            if (rc == 0 and err <= TGT) or core_h() > CAP:
                res = dict(tag=tag, E=val, E_err=err, verdict=lines[0], rc=int(rc), E_rel_K_FN=(val - W.K_FN) / abs(W.K_FN), E_rel_err=err / abs(W.K_FN), E_rel_K_var=(val - W.E_K_VAR) / abs(W.E_K_VAR),
                           chain_means=[float(a_.mean()), float(b_.mean())], blocks=blk, burn=BURN, walkers=WK, npick=NPICK, acc=acc[0] / max(1, acc[1]), drift_max=dmax, core_h=core_h(), npz=os.path.abspath(NPZ))
                break
    np.save(f'{OUT}/vmc_{tag}_E_A.npy', np.array(ser['A'])); np.save(f'{OUT}/vmc_{tag}_E_B.npy', np.array(ser['B']))
    json.dump(res, open(f'{OUT}/vmc_{tag}.json', 'w'), indent=1, default=float)
    log(f'VMC {tag}: E {res["E"]:.5f} +- {res["E_err"]:.5f} rel K_FN {res["E_rel_K_FN"]:.3e} +- {res["E_rel_err"]:.1e} ({res["verdict"]})')


if __name__ == '__main__': main()
