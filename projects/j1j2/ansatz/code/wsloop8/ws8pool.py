"""ws8pool.py: file-based task pool (cluster queues for 64-core numba jobs start in weeks, th-ws / th-night desktops of 4-6 threads start now).
Client (master process): Pool(dir).map(op, [(meta, arrays), ...]) writes tasks to <dir>/q, workers claim a task by atomic rename into <dir>/run, compute, write <dir>/res/<id>.npz, the client collects.
Stale claims (worker died / timed out: claimed file not touched for STALE s) are returned to the queue by the client.  Worker: `ws8pool.py worker DIR [idle_minutes]`; stops when DIR/STOP exists or idle.
Ops (worker side, numba threads = the job's cpus): values, jtj, hpsi, walk, tsamp, joint, ht2, vmcchain, logder."""
import os, sys, time, json, uuid, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
STALE = float(os.environ.get('WS_STALE', '1800'))


def _save(path, d):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as fh: np.savez(fh, **d)
    os.replace(tmp, path)


class Pool:
    def __init__(self, d, log=print):
        self.d = d; self.log = log
        for s in ('q', 'run', 'res'): os.makedirs(f'{d}/{s}', exist_ok=True)

    def map(self, op, items, poll=3.0, tag=''):
        jid = uuid.uuid4().hex[:8]; n = len(items)
        for k, (meta, arr) in enumerate(items):
            _save(f'{self.d}/q/{jid}_{k:05d}.npz', dict(__op=np.array(op), __meta=np.array(json.dumps(meta)), **arr))
        out = [None] * n; t0 = time.time(); last = 0; lastn = -1
        while any(o is None for o in out):
            for k in range(n):
                if out[k] is None:
                    p = f'{self.d}/res/{jid}_{k:05d}.npz'
                    if os.path.exists(p):
                        try:
                            z = np.load(p); out[k] = {x: z[x] for x in z.files}; z.close(); os.remove(p)
                            if '__err' in out[k]: raise RuntimeError(f'worker task {k} failed: ' + str(out[k]['__err']))
                        except RuntimeError: raise
                        except Exception: pass
            if any(o is None for o in out):
                if time.time() - last > 60:
                    last = time.time(); nres = sum(o is not None for o in out)
                    for r in glob.glob(f'{self.d}/run/{jid}_*'):
                        try: age = time.time() - os.path.getmtime(r)
                        except OSError: continue  # file finished (renamed) between glob and stat
                        if age > STALE:
                            base = os.path.basename(r).split('.npz')[0] + '.npz'
                            try: os.replace(r, f'{self.d}/q/{base}'); self.log(f'pool: requeued stale {base}')
                            except Exception: pass
                    self.log(('PROGRESS ' if nres != lastn else '') + f'pool {op}{tag}: {nres}/{n} done, {len(glob.glob(self.d + "/q/" + jid + "_*"))} queued, {len(glob.glob(self.d + "/run/" + jid + "_*"))} running, {time.time() - t0:.0f}s'); lastn = nres
                time.sleep(poll)
        return out


# ------------------------------------------------------------------------------------------ worker side
def run_op(op, meta, z):
    import ws8lib as W, ppsum8lib as S
    if op == 'values':
        return dict(v=S.values([z['f']], z['codes'])[:, 0])
    if op == 'jtj':
        f, codes, tt, w, c = z['f'], z['codes'], z['tt'], z['w'], float(z['c'])
        v, J, ns = S.valjac(f, codes); sw = np.sqrt(w); r = v * c - tt
        Jm = np.concatenate([sw[:, None] * (c * J), (sw * v)[:, None]], 1); return dict(v=v, JTJ=Jm.T @ Jm, g=Jm.T @ (sw * r), nsvd=np.array(ns))
    if op == 'hpsi':
        im = W.IMF if meta.get('full', True) else W.IM1; P, H = W.hpsi_im([z['f']], [float(z['c'])], z['codes'], im); return dict(P=P, H=H)
    if op == 'walk':
        out, acc, att, dr = S.walk(np.array([z['f']]), np.array([float(z['c'])]), z['codes'], int(meta['nsweep']) * len(S.BI), z['seeds']); return dict(codes=out, acc=acc, att=att, drift=dr)
    if op == 'tsamp':
        st = W.Start(alpha=meta['alpha'], c=meta['c'], EP=meta['EP']); rng = np.random.default_rng(int(meta['seed'])); out, acc = W.walk_t(st, z['codes'], int(meta['nsweep']), rng); return dict(codes=out, acc=np.array(acc))
    if op == 'ht2':
        st = W.Start(alpha=meta['alpha'], c=meta['c'], EP=meta['EP']); p, h, ht = st.ht_two_hop(z['codes']); return dict(p=p, h=h, ht=ht)
    if op == 'joint':
        import ws8joint as J
        st = W.Start(c=0.0); T, M = J.table(st, z['codes'], quiet=True); scales = meta['scales']; cs = meta['cs']; cur = J.energy_curves(st, T, M, scales, cs, W.EP_FN_PSI0)
        keys = [(c, s) for c in cs for s in scales]; num = np.stack([cur[k][0] for k in keys], 1); den = np.stack([cur[k][1] for k in keys], 1)
        return dict(num=num, den=den, SK=T['SK'][:, 0], h=T['h'][:, 0], psi=T['psi'][:, 0])
    if op in ('sdval', 'sdjtj'):
        import ws8sdlib as SD
        sd = SD.Seeds('bond', bonds=z['sd_bonds']) if 'sd_bonds' in z else SD.Seeds('rand', u1=z['sd_u1'], u2=z['sd_u2']); a = np.array(z['a'], float)
        if op == 'sdval':
            v, Sv, _, ns = SD.evaluate(z['f'], sd, a, z['codes'], jac=False); return dict(v=v, S=Sv, nsing=np.array(ns))
        f, codes, tt, w, c = z['f'], z['codes'], z['tt'], z['w'], float(z['c'])
        v, Sv, J, ns = SD.evaluate(f, sd, a, codes, jac=True); sw = np.sqrt(w); r = v * c - tt
        Jm = np.concatenate([sw[:, None] * (c * J), sw[:, None] * (c * Sv), (sw * v)[:, None]], 1); return dict(v=v, S=Sv, JTJ=Jm.T @ Jm, g=Jm.T @ (sw * r), nsing=np.array(ns))
    if op == 'walkT':
        out, acc, att, dr = S.walk(z['fs'], z['cs'], z['codes'], int(meta['nsweep']) * len(S.BI), z['seeds']); return dict(codes=out, acc=acc, att=att, drift=dr)
    if op == 'hpsiT':
        im = W.IMF; P, H = W.hpsi_im(z['fs'], z['cs'], z['codes'], im); return dict(P=P, H=H)
    if op == 'zb':
        import ws8seed as SB
        v, Z, _, ns = SB.seeds(z['f'], z['codes']); return dict(val=v, Z=Z, nsing=np.array(ns))
    if op == 'feat':
        import ws8feat as FE
        v, ft, nl, ns = FE.feats(z['f'], z['codes']); return dict(val=v, feat=ft, nul=nl, nsing=np.array(ns))
    if op == 'quantF':
        q = W.quant(z['codes'], z['f'], W.IMF); return dict(psi=q['psi'], h=q['h'], SK=q['SK'], VA=q['VA'], hxx=q['hxx'])
    if op == 'joint2':
        import ws8joint as J
        st = W.StateF(z['f'], meta['alpha'], meta['E']); T, M = J.table(st, z['codes'], quiet=True); scales = meta['scales']; cs = meta['cs']; cur = J.energy_curves(st, T, M, scales, cs, meta['EP'])
        keys = [(c, s) for c in cs for s in scales]; num = np.stack([cur[k][0] for k in keys], 1); den = np.stack([cur[k][1] for k in keys], 1)
        return dict(num=num, den=den, SK=T['SK'][:, 0], h=T['h'][:, 0], psi=T['psi'][:, 0])
    if op == 'logder':
        import ws8r2 as R2
        im = W.IMF if meta.get('full', True) else W.IM1; val, O = R2.logder(z['f'], float(z['c']), z['codes'], im); return dict(val=val, O=O)
    if op == 'vmcchain':
        f, c = z['f'], float(z['c']); cur = z['codes']; rng = np.random.default_rng(int(meta['seed'])); ser = []
        for b in range(int(meta['nblocks'])):
            cur, a, at, dr = S.walk(np.array([f]), np.array([c]), cur, int(meta['npick']), rng.integers(1, 2 ** 62, len(cur)).astype(np.uint64))
            P, H = W.hpsi_im([f], [c], cur, W.IMF); ser.append(float(np.mean(H / P)))
        return dict(series=np.array(ser), codes=cur, drift=np.array(float(dr.max())))
    raise ValueError(op)


def worker(d, idle_min=60.0):
    for s in ('q', 'run', 'res'): os.makedirs(f'{d}/{s}', exist_ok=True)
    wid = f'{os.uname().nodename}.{os.getpid()}'; t_idle = time.time(); n = 0
    while True:
        if os.path.exists(f'{d}/STOP') or time.time() - t_idle > idle_min * 60: print(f'worker {wid} exit after {n} tasks', flush=True); return
        got = False
        for p in sorted(glob.glob(f'{d}/q/*.npz'))[:64]:
            base = os.path.basename(p); dst = f'{d}/run/{base}.{wid}'
            try: os.rename(p, dst)
            except OSError: continue
            os.utime(dst, None); got = True
            try:
                z = np.load(dst); op = str(z['__op']); meta = json.loads(str(z['__meta'])); zz = {k: z[k] for k in z.files if not k.startswith('__')}; z.close()
                t0 = time.time(); res = run_op(op, meta, zz); _save(f'{d}/res/{base}', res); os.remove(dst); n += 1
                print(f'{time.strftime("%T")} {wid} {op} {base} {time.time() - t0:.1f}s', flush=True)
            except Exception as ex:
                print(f'task {base} failed: {ex!r}', flush=True); _save(f'{d}/res/{base}', {'__err': np.array(repr(ex))}); os.remove(dst)
            t_idle = time.time(); break
        if not got: time.sleep(2.0)


if __name__ == '__main__':
    if sys.argv[1] == 'worker': worker(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 60.0)
