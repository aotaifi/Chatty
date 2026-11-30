"""a40_audit.py: MEASURE-ONLY audit of what an A40 (full card or time-sliced slice) gives the 8x8 one-swap lemma kernel.  New file; pp2_lemma.py is only imported.
Kernel: pp2_lemma.one_swap_ratios(p, X, 'f64'|'f32', return_logB=True) on rb8_prod (end to end: p.cast, H2D, kernel, D2H via np.asarray), configurations from
pool_x/prod/out_40.npz (beta == 1 rows).  Written 2026-11-30 for the j1j2 amplitude lead (PLAN 'PI task 10x faster tests', step 1b follow-up).
  python a40_audit.py env     OUT                                     device, jax, flags, memory limit -> env.json
  python a40_audit.py sweep   OUT --dtype f64|f32 [--ns ...]          rate and device memory vs batch, ascending, stops at the first OOM -> sweep_<dtype>.json
  python a40_audit.py rate    OUT --tag T [--dtype f64] [--batch 256] [--seconds 120] [--subwin 10] [--wait-until EPOCH]
                                                                      timed loop in sub-windows + nvidia-smi samples -> rate_<tag>.json
  python a40_audit.py setting OUT --tag T --dtype D [--batch 256] [--seconds 40] [--nconf 300] [--ref ref.npz]
                                                                      rate at the chain batch + K-type local energies E_L = diag + sum_b HW_b r_b on nconf configurations
                                                                      (host f64 sum of the device ratios) -> setting_<tag>.json, el_<tag>.npz; vs --ref: rel diffs
Environment (set by the launcher, recorded here): XLA_FLAGS, JAX_DEFAULT_MATMUL_PRECISION, NVIDIA_TF32_OVERRIDE, XLA_PYTHON_CLIENT_*.
A 'call' = one configuration (256 bonds).  K chain block = 103151 lemma slots (job 18330236, speed/fn_grade/S/summary.json) at wchunk 256."""
import os, sys, json, time, argparse, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PARAMS = '/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz'
CONF = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/pool_x/prod/out_40.npz'
ENVKEYS = ('XLA_FLAGS', 'JAX_DEFAULT_MATMUL_PRECISION', 'NVIDIA_TF32_OVERRIDE', 'XLA_PYTHON_CLIENT_PREALLOCATE', 'XLA_PYTHON_CLIENT_MEM_FRACTION', 'XLA_PYTHON_CLIENT_ALLOCATOR', 'JAX_PLATFORMS', 'SLURM_JOB_ID')
pc = time.perf_counter


def smi(q='utilization.gpu,memory.used,memory.total,power.draw,clocks.sm,clocks.max.sm,temperature.gpu,clocks_throttle_reasons.active'):
    try: return subprocess.run(['nvidia-smi', '--query-gpu=' + q, '--format=csv,noheader'], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e: return 'ERR ' + str(e)[:80]


def smi_apps():
    try: return subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e: return 'ERR ' + str(e)[:80]


def setup(args):
    import jax, jax.numpy as jnp
    import pp2_lemma as PL
    p = PL.PP2.from_rbmpp_npz(PARAMS)
    z = np.load(CONF); m = z['beta'] == 1.0; w = z['words'][m]
    sel = np.unique(np.linspace(0, len(w) - 1, 8192).astype(np.int64)); w = np.asarray(w[sel], np.uint64)
    X = (((w[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.int8) * 2 - 1)
    return jax, jnp, PL, p, X


def cfg(jax):
    return dict(device=str(jax.devices()[0]), device_kind=getattr(jax.devices()[0], 'device_kind', '?'), jax=jax.__version__, env={k: os.environ.get(k) for k in ENVKEYS},
                jax_default_matmul_precision=str(jax.config.jax_default_matmul_precision), jax_enable_x64=bool(jax.config.jax_enable_x64))


def memstats(jax):
    try:
        s = jax.devices()[0].memory_stats(); return {k: s[k] for k in ('bytes_in_use', 'peak_bytes_in_use', 'bytes_limit') if k in s}
    except Exception as e: return {'err': str(e)[:80]}


def batch(X, n, off=0):
    idx = (np.arange(n) + off) % len(X); return X[idx]


def call(PL, p, Xb, dt):
    lB, r = PL.one_swap_ratios(p, Xb, dt, walker_chunk=len(Xb), return_logB=True); return np.asarray(lB), np.asarray(r)


def cmd_env(a):
    jax, jnp, PL, p, X = setup(a); d = cfg(jax); d['memory'] = memstats(jax); d['smi'] = smi(); d['smi_apps'] = smi_apps(); d['nconf_pool'] = len(X)
    json.dump(d, open(f'{a.out}/env.json', 'w'), indent=1); print(json.dumps(d), flush=True)


def cmd_sweep(a):
    jax, jnp, PL, p, X = setup(a); res = dict(cfg=cfg(jax), dtype=a.dtype, rows=[])
    for n in [int(v) for v in a.ns.split(',')]:
        row = dict(n=n)
        try:
            Xb = batch(X, n); t = pc(); call(PL, p, Xb, a.dtype); row['compile_plus_first_s'] = pc() - t
            ts = []; tk = []
            pd = p.cast(a.dtype); rd = jnp.float64 if a.dtype == 'f64' else jnp.float32; Xd = jnp.asarray(Xb, rd)
            jax.block_until_ready(PL._one_j(pd, Xd))
            for _ in range(a.reps):
                t = pc(); call(PL, p, Xb, a.dtype); ts.append(pc() - t)
                t = pc(); jax.block_until_ready(PL._one_j(pd, Xd)); tk.append(pc() - t)
            row['t_plain_s'] = float(np.median(ts)); row['calls_per_s_plain'] = n / row['t_plain_s']
            row['t_kernel_s'] = float(np.median(tk)); row['calls_per_s_kernel'] = n / row['t_kernel_s']
            ms = memstats(jax); row['mem'] = ms
            if 'peak_bytes_in_use' in ms: row['peak_GiB'] = ms['peak_bytes_in_use'] / 2 ** 30; row['peak_MiB_per_call'] = ms['peak_bytes_in_use'] / 2 ** 20 / n
            del Xd
        except Exception as e:
            row['error'] = str(e)[:240]; res['rows'].append(row); print(json.dumps(row), flush=True); break
        res['rows'].append(row); print(json.dumps(row), flush=True)
        json.dump(res, open(f'{a.out}/sweep_{a.dtype}.json', 'w'), indent=1)
    res['smi_end'] = smi(); json.dump(res, open(f'{a.out}/sweep_{a.dtype}.json', 'w'), indent=1); print('SWEEP_DONE', a.dtype, flush=True)


def cmd_rate(a):
    jax, jnp, PL, p, X = setup(a); res = dict(cfg=cfg(jax), tag=a.tag, dtype=a.dtype, batch=a.batch)
    Xb = batch(X, a.batch); t = pc(); call(PL, p, Xb, a.dtype); call(PL, p, Xb, a.dtype); res['warm_s'] = pc() - t
    res['smi_before'] = smi(); res['apps_before'] = smi_apps()
    if a.wait_until: time.sleep(max(0.0, a.wait_until - time.time()))
    t0e = time.time(); t0 = pc(); wins = []; wstart = t0; wcalls = 0; samples = []; nxt = t0 + a.subwin; off = 0
    while pc() - t0 < a.seconds:
        call(PL, p, batch(X, a.batch, off), a.dtype); off += a.batch; wcalls += a.batch
        now = pc()
        if now >= nxt:
            wins.append(dict(t=now - t0, calls_per_s=wcalls / (now - wstart))); samples.append(smi('utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu,clocks_throttle_reasons.active'))
            wstart = now; wcalls = 0; nxt = now + a.subwin
    tot = pc() - t0; ncalls = off
    rates = np.array([w['calls_per_s'] for w in wins]) if wins else np.array([ncalls / tot])
    res.update(t_start_epoch=t0e, seconds=tot, calls=ncalls, calls_per_s=ncalls / tot, windows=wins, win_min=float(rates.min()), win_max=float(rates.max()), win_median=float(np.median(rates)),
               win_spread_rel=float((rates.max() - rates.min()) / np.mean(rates)), smi_samples=samples[:: max(1, len(samples) // 6)], smi_after=smi(), apps_after=smi_apps(), mem=memstats(jax))
    json.dump(res, open(f'{a.out}/rate_{a.tag}.json', 'w'), indent=1); print('RATE', a.tag, f"{res['calls_per_s']:.1f} calls/s, window spread {res['win_spread_rel']:.3f}", flush=True)


def cmd_setting(a):
    jax, jnp, PL, p, X = setup(a); res = dict(cfg=cfg(jax), tag=a.tag, dtype=a.dtype, batch=a.batch)
    lat = p.lat; BI = np.asarray(lat.BI); BJ = np.asarray(lat.BJ); JB = np.asarray(lat.JB, float); HW = np.asarray(lat.HW, float)
    Xb = batch(X, a.batch); t = pc(); call(PL, p, Xb, a.dtype); call(PL, p, Xb, a.dtype); res['warm_s'] = pc() - t
    t0 = pc(); off = 0
    while pc() - t0 < a.seconds: call(PL, p, batch(X, a.batch, off), a.dtype); off += a.batch
    tot = pc() - t0; res.update(seconds=tot, calls=off, calls_per_s=off / tot, mem=memstats(jax))
    # K-type local energies on nconf evenly spaced configurations (complex E_L of B: diag + sum_b HW_b r_b, host float64)
    idx = np.unique(np.linspace(0, len(X) - 1, a.nconf).astype(np.int64)); Xc = X[idx]
    lB, r = [], []
    for i in range(0, len(Xc), a.batch):
        q = Xc[i:i + a.batch]; m = len(q)
        if m < a.batch: q = np.concatenate([q, np.repeat(q[:1], a.batch - m, 0)])
        l_, r_ = call(PL, p, q, a.dtype); lB.append(l_[:m]); r.append(r_[:m])
    lB = np.concatenate(lB).astype(np.complex128); r = np.concatenate(r).astype(np.complex128)
    diag = 0.25 * np.sum(JB[None, :] * Xc[:, BI].astype(float) * Xc[:, BJ].astype(float), 1); EL = diag + np.sum(HW[None, :] * r, 1)
    np.savez(f'{a.out}/el_{a.tag}.npz', EL=EL, lB=lB, idx=idx, r=r)
    res['nconf'] = int(len(idx)); res['EL_mean_re'] = float(EL.real.mean()); res['EL_absmax'] = float(np.abs(EL).max())
    if a.ref:
        z = np.load(a.ref); E0 = z['EL']; l0 = z['lB']; assert np.array_equal(z['idx'], idx)
        rel = np.abs(EL - E0) / np.abs(E0); res['vs_ref'] = dict(ref=a.ref, EL_rel_max=float(rel.max()), EL_rel_rms=float(np.sqrt(np.mean(rel ** 2))), EL_abs_max=float(np.abs(EL - E0).max()),
                                                           lnB_abs_max=float(np.abs(lB - l0).max()), r_rel_max=float(np.max(np.abs(r - z['r']) / np.maximum(np.abs(z['r']), 1e-300))))
        # known-case guard: the comparison must fail on a deliberately broken version (bond 0 weight +1e-3 relative); it is evaluated on the reference itself
        Eb = diag + np.sum(HW[None, :] * z['r'], 1) + 1e-3 * HW[0] * z['r'][:, 0]; relb = np.abs(Eb - E0) / np.abs(E0)
        res['broken_guard_rel_max'] = float(relb.max()); res['broken_guard_detected_at_1e-8'] = bool(relb.max() > 1e-8)
    else:
        try:   # cross-check of the host formula against P1Guide._el (mode K, f64) when the M1 walker code is importable (GFMC_M1_CODE)
            import grade_hl as H
            g, info = H.build_guide('B0', 256, mode='K'); lb2, el2 = g._el(g.p, jnp.asarray(Xc[:256], jnp.float64)); el2 = np.asarray(el2)
            res['P1Guide_el_crosscheck_rel_max'] = float(np.max(np.abs(el2 - EL[:256]) / np.abs(el2)))
        except Exception as e: res['P1Guide_el_crosscheck'] = 'not run: ' + str(e)[:160]
    json.dump(res, open(f'{a.out}/setting_{a.tag}.json', 'w'), indent=1, default=float); print('SETTING', a.tag, f"{res['calls_per_s']:.1f} calls/s", res.get('vs_ref', {}).get('EL_rel_max'), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('out'); ap.add_argument('--dtype', default='f64'); ap.add_argument('--tag', default='x')
    ap.add_argument('--ns', default='64,128,256,512,768,1024,1536,2048,3072,4096,6144,8192'); ap.add_argument('--reps', type=int, default=3); ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--seconds', type=float, default=120.0); ap.add_argument('--subwin', type=float, default=10.0); ap.add_argument('--nconf', type=int, default=300)
    ap.add_argument('--ref', default=None); ap.add_argument('--wait-until', dest='wait_until', type=float, default=0.0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    {'env': cmd_env, 'sweep': cmd_sweep, 'rate': cmd_rate, 'setting': cmd_setting}[a.mode](a)
