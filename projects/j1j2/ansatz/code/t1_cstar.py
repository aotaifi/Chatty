"""t1_cstar.py: T1 of PLAN_pfaffian.md Proposal OQ. ORACLE s2. usage: python3 t1_cstar.py SEED OUTDIR
E'=E_FN[A_sk]; f_J as l_class.py stage A; line search of E_FN[A e^{c f_J}] as cstar2.py."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as BS
import delta0 as D0M
SEED = int(sys.argv[1]); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True); T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)
RUN = f'/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s{SEED}'
A0 = f'{RUN}/round_1/la_table.npy'; TAX0 = json.load(open(f'{RUN}/cx_c1.json'))['tax_0']
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); s = np.load(BS.S2).astype(np.float64); D = len(n)
assert n.sum() == 9075135300 and set(np.unique(s)) <= {-1.0, 1.0}
lA = np.load(A0).astype(np.float64); assert len(lA) == D
res = dict(label='oracle s2', seed=SEED, host=os.uname().nodename, A0=A0, tax_0=TAX0, pairs=[]); RJ = f'{OUT}/t1_s{SEED}.json'
def dump(): res['sec'] = time.time() - T0; json.dump(res, open(RJ, 'w'), indent=1, default=float)
K, Vm, D0 = BS.build(n, s); log('built')
cache = {}
def solve(la, c):
    c = round(float(c), 6)
    if c in cache: return cache[c]
    t = time.time(); r, _ = D0M.efn_vec(K, Vm, D0, n, la); cache[c] = r['dE_site']
    res['pairs'].append(dict(c=c, dE_site=r['dE_site'], E=r['E'], iters=r['iters'], res=r['res'], sec=time.time() - t)); dump()
    log(f'c={c:.4f} dE/site {r["dE_site"]:.6e} iters {r["iters"]} res {r["res"]:.1e}'); return r['dE_site']
# step 1
e0 = solve(lA, 0.0); EP = res['pairs'][0]['E']
ref = TAX0 + 9.85e-6; rel = (e0 - ref) / ref; res['check_Eprime'] = dict(dE_site=e0, expected=ref, rel=rel, ok=bool(abs(rel) < 1e-5)); dump()
log(f"CHECK E' site {e0:.6e} vs tax_0+9.85e-6 {ref:.6e} rel {rel:.2e}")
if abs(rel) >= 1e-5: res['status'] = 'CHECK FAIL'; dump(); sys.exit(2)
# step 2: f_J exactly as l_class.py (col 12)
t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); HW = BS.HW; JW = BS.JW
fJ = np.empty(D); nbad = 0; RS = 65536
for i0 in range(0, D, RS):
    i1 = min(D, i0 + RS)
    t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); valid = t >= 0; tt = np.where(valid, t, 0)
    ss = s[i0:i1, None] * s[tt]; blk = valid & (ss > 0); kpt = valid & (ss < 0)
    ratio = np.exp(np.clip(lA[tt] - lA[i0:i1, None], -700, 700))
    VA = (blk * HW[None, :] * ratio).sum(1); SK = (kpt * HW[None, :] * ratio).sum(1)
    Hxx = 27.0 - 0.5 * (valid * JW[None, :]).sum(1); den = Hxx + VA - EP
    nbad += int((den <= 0).sum() + (SK <= 0).sum())
    with np.errstate(divide='ignore', invalid='ignore'): fJ[i0:i1] = np.log(SK) - np.log(den)
res['fJ'] = dict(nbad=nbad, nonfinite=int((~np.isfinite(fJ)).sum()), min=float(np.nanmin(fJ)), max=float(np.nanmax(fJ))); dump(); log(f"fJ {res['fJ']}")
if nbad or res['fJ']['nonfinite']: res['status'] = 'FJ NOT POSITIVE'; dump(); sys.exit(3)
np.save(f'{OUT}/fJ_s{SEED}.npy', fJ)
# step 3
for c in (2., 3., 4., 5., 6.): solve(lA + c * fJ, c)
for it in range(10):
    b = min(cache, key=lambda c: cache[c]); cs = sorted(cache); i = cs.index(b)
    if i == len(cs) - 1: res['status'] = 'MIN AT UPPER EDGE'; break
    trio = cs[max(i - 1, 0):max(i - 1, 0) + 3]
    p = np.polyfit(trio, [cache[c] for c in trio], 2)
    if p[0] <= 0: res['status'] = 'NOT CONVEX'; break
    cv = float(np.clip(-p[1] / (2 * p[0]), cs[0], cs[-1])); log(f'iter {it}: trio {trio} vertex {cv:.4f}')
    if min(abs(cv - c) for c in cache) < 0.05: break
    solve(lA + cv * fJ, cv)
cstar = min(cache, key=lambda c: cache[c]); res['cstar'] = cstar; res['dE_cstar_site'] = cache[cstar]
res['status'] = res.get('status', 'DONE'); dump(); log(f"VERDICT seed {SEED} c* {cstar} dE {cache[cstar]:.6e} (oracle s2)")
