"""prof_fn_grade.py: MEASURE-ONLY profiling harness for the 8x8 FN grade (grade_hl.py -> gfmc_b2.P1Guide -> pp2_lemma._one_j; m1/gfmc_fn_lib walker).
Nothing is rewritten: the production modules are imported and patched with timing proxies that compute the same values (P1Guide._chunks is
re-stated with block_until_ready around each stage; its arithmetic is the original's).  Written 2026-11-30 for the j1j2 amplitude lead.

  python prof_fn_grade.py chain OUT -- <grade_hl.py args>       profiled grade_hl.main; writes OUT/prof.json (per block: parts a-f), OUT/run output as usual
  python prof_fn_grade.py micro OUT --X0 file.npy [--ns 64,...] [--reps 5] [--dtypes f64,f32]   lemma time vs batch size, f64 vs f32, lemma-only vs full jit (el/elg/sgr)

Parts per block (seconds, host wall clock):  rows = g.rows total;  dev = device calls of the jitted lemma+E_L/sign function (jit + block_until_ready);
h2d / d2h = jnp.asarray(blk) + block, np.asarray(result);  guide_host = rows - dev - h2d - d2h (numpy: Y build, concat, ratios, finish);
bookkeeping = block - rows (walker numpy: waiting times, hops, cumsum, histograms, sysres);  loop = block-to-block wall - block (jsonl, progress, xhash).
Within dev the lemma share is split by micro (lemma-only _one_j time / full-jit time at the same batch)."""
import json, os, sys, time, math, logging
T_PROC0 = time.time()
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def chain(argv):
    out = argv[0]; rest = argv[argv.index('--') + 1:] if '--' in argv else argv[1:]
    os.makedirs(out, exist_ok=True)
    import jax, jax.numpy as jnp
    t_jax = time.time()
    jax.config.update('jax_log_compiles', True)
    ncomp_log = [0]; msgs = []

    class H_(logging.Handler):
        def emit(self, r):
            m = r.getMessage()
            if 'ompil' in m and 'Finished' not in m: ncomp_log[0] += 1; msgs.append(m[:160])
    logging.getLogger('jax').addHandler(H_()); logging.getLogger('jax').setLevel(logging.WARNING)
    import grade_hl as H, gfmc_b2 as G2, gfmc_aug8 as G8
    pc = time.perf_counter
    R = dict(chunks=[], rows=[], blocks=[], sysres=[], starts=[], ends=[])
    marks = dict(t_proc0=T_PROC0, t_jax_imported=t_jax, t_modules_imported=time.time())

    def _chunks(self, Z, fn, nout):
        K = len(Z); outs = [[] for _ in range(nout)]
        for i in range(0, K, self.chunk):
            blk = Z[i:i + self.chunk]; m = len(blk)
            if m < self.chunk and (K > self.chunk or self.mode != 'K'): blk = np.concatenate([blk, np.repeat(blk[:1], self.chunk - m, 0)])
            t0 = pc(); zj = jnp.asarray(blk, self.rd); zj.block_until_ready(); t1 = pc()
            res = fn(self.p, zj); jax.block_until_ready(res); t2 = pc()
            arrs = [np.asarray(q) for q in res]; t3 = pc()
            R['chunks'].append((K, m, len(blk), t1 - t0, t2 - t1, t3 - t2, int(zj.size * zj.dtype.itemsize), int(sum(a.nbytes for a in arrs))))
            for o, q in zip(outs, arrs): o.append(q[:m])
        self.n_eval += K; return [np.concatenate(o) for o in outs]
    G2.P1Guide._chunks = _chunks
    rows0 = G2.P1Guide.rows

    def rows(self, X):
        n0 = len(R['chunks']); t = pc(); o = rows0(self, X); R['rows'].append((X.shape[0], pc() - t, n0, len(R['chunks']))); return o
    G2.P1Guide.rows = rows
    sr0 = H.sysres

    def sysres(w, rng, M):
        t = pc(); o = sr0(w, rng, M); R['sysres'].append(pc() - t); return o
    H.sysres = sysres
    bl0 = H.GFMCRec.block

    def block(self):
        nr, nc, ns = len(R['rows']), len(R['chunks']), len(R['sysres']); nco = G8.PROF.n_compiles(); lg = ncomp_log[0]
        t = pc(); R['starts'].append(t)
        o = bl0(self); tb = pc() - t; R['ends'].append(pc())
        R['blocks'].append(dict(t_block=tb, rows_idx=(nr, len(R['rows'])), chunk_idx=(nc, len(R['chunks'])), sysres=sum(R['sysres'][ns:]), compiles_prof=G8.PROF.n_compiles() - nco,
                                compiles_log=ncomp_log[0] - lg, hops=o['hops'], iters=o['iters']))
        return o
    H.GFMCRec.block = block
    bg0 = H.build_guide

    def build_guide(*a, **k):
        marks['t_build_start'] = time.time(); o = bg0(*a, **k); marks['t_build_end'] = time.time(); return o
    H.build_guide = build_guide
    res = H.main(rest)
    marks['t_main_end'] = time.time()
    # ---- aggregate
    ch = np.array(R['chunks'], float) if R['chunks'] else np.zeros((0, 8)); rw = R['rows']
    blocks = []
    for b, d in enumerate(R['blocks']):
        r0, r1 = d['rows_idx']; c0, c1 = d['chunk_idx']; c = ch[c0:c1]; rr = rw[r0:r1]
        t_rows = sum(x[1] for x in rr)
        e = dict(block=b, t_block=d['t_block'], t_rows=t_rows, t_dev=float(c[:, 4].sum()), t_h2d=float(c[:, 3].sum()), t_d2h=float(c[:, 5].sum()), n_rows_calls=len(rr), n_rows=int(sum(x[0] for x in rr)),
                 n_chunks=len(c), n_slots=int(c[:, 2].sum()), n_valid=int(c[:, 1].sum()), bytes_up=int(c[:, 6].sum()), bytes_dn=int(c[:, 7].sum()), n_transfers=2 * len(c),
                 t_sysres=d['sysres'], compiles_prof=d['compiles_prof'], compiles_log=d['compiles_log'], hops=d['hops'], iters=d['iters'],
                 K_per_call=[int(x) for x in sorted(set(c[:, 0]))][:0] or [int(c[np.where((c[:, 0] >= 0))][0, 0])] if False else None)
        # K per rows call (evaluations sent in one amp call): first chunk of each call carries K
        Ks = []
        for x in rr:
            cc = ch[x[2]:x[3]]; Ks.append(int(cc[0, 0]) if len(cc) else 0)
        e['K_calls'] = Ks; e.pop('K_per_call')
        e['t_guide_host'] = t_rows - e['t_dev'] - e['t_h2d'] - e['t_d2h']; e['t_book'] = d['t_block'] - t_rows
        blocks.append(e)
    st = R['starts']; en = R['ends']
    for b in range(len(blocks)):
        blocks[b]['t_loop'] = (st[b + 1] - en[b]) if b + 1 < len(blocks) else None
    chunk_hist = {}
    for x in ch: chunk_hist[int(x[1])] = chunk_hist.get(int(x[1]), 0) + 1
    out_d = dict(argv=rest, marks=marks, blocks=blocks, chunk_valid_hist=chunk_hist, compile_msgs=msgs[:40], n_compile_log=ncomp_log[0], prof_events=res.get('events'),
                 init=res.get('init'), guide_stats=res.get('guide_stats'), jax=jax.__version__, device=str(jax.devices()[0]),
                 init_chunks=None)
    json.dump(out_d, open(os.path.join(out, 'prof.json'), 'w'), default=float, indent=1)
    print('PROF_DONE', out, flush=True)


def micro(argv):
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--X0', required=True); ap.add_argument('--ns', default='64,128,256,512,1024,2048,4096,8192')
    ap.add_argument('--reps', type=int, default=5); ap.add_argument('--dtypes', default='f64,f32'); ap.add_argument('--net', default='B0'); a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    import jax, jax.numpy as jnp
    import grade_hl as H, gfmc_b2 as G2, pp2_lemma as PL
    pc = time.perf_counter
    g, info = H.build_guide(a.net, 256, mode='K'); lat = g.lat
    X0 = np.load(a.X0).astype(np.int8)
    # realistic pool: the walkers and one-swap endpoints of every antiparallel bond (what rows() sends)
    anti = X0[:, g.BI] != X0[:, g.BJ]; wi, bi = np.nonzero(anti); s = X0.astype(np.float64)
    Y = s[wi].copy(); q = np.arange(len(wi)); Y[q, g.BI[bi]] = s[wi, g.BJ[bi]]; Y[q, g.BJ[bi]] = s[wi, g.BI[bi]]
    pool = np.concatenate([s, Y]); rng = np.random.default_rng(1)
    res = dict(device=str(jax.devices()[0]), jax=jax.__version__, pool=len(pool), n_anti_mean=float(anti.sum(1).mean()), rows=[])
    for dt in a.dtypes.split(','):
        p = g.p if dt == 'f64' else g.p.cast('f32'); rd = jnp.float64 if dt == 'f64' else jnp.float32
        for n in [int(x) for x in a.ns.split(',')]:
            idx = rng.choice(len(pool), n, replace=n > len(pool)); Z = pool[idx]
            row = dict(dtype=dt, n=n)
            for name, fn in (('lemma', lambda pp, z: PL._one_j(pp, z)), ('el_full', g._el)):
                if name == 'el_full' and dt != 'f64': continue
                try:
                    zj = jnp.asarray(Z, rd); t0 = pc(); jax.block_until_ready(fn(p, zj)); row['compile_' + name] = pc() - t0
                    jax.block_until_ready(fn(p, zj)); ts = []
                    for _ in range(a.reps):
                        t0 = pc(); jax.block_until_ready(fn(p, zj)); ts.append(pc() - t0)
                    row['t_' + name] = float(np.median(ts)); row['tmin_' + name] = float(np.min(ts))
                except Exception as e:
                    row['err_' + name] = str(e)[:200]; break
            if 't_lemma' in row: row['evals_per_s'] = n / row['t_lemma']; row['us_per_eval'] = 1e6 * row['t_lemma'] / n
            try: row['peak_GiB'] = jax.devices()[0].memory_stats()['peak_bytes_in_use'] / 2 ** 30
            except Exception: pass
            res['rows'].append(row); print(json.dumps(row), flush=True)
    json.dump(res, open(os.path.join(a.out, 'micro.json'), 'w'), indent=1, default=float)
    print('MICRO_DONE', a.out, flush=True)


if __name__ == '__main__':
    {'chain': chain, 'micro': micro}[sys.argv[1]](sys.argv[2:])
