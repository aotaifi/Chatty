"""CPU-only algebra checks for ANSWER_mechanism.md; writes only next to itself.

Reuses the supplied, existing 4x4 Hamiltonian helper. No training or sampling.
Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1.
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import eigsh

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / 'review_items46_47_scripts'))
from common import Model, bonds_square

model = Model(16, bonds_square(4, 0.5))
H = model.H
rng = np.random.default_rng(20261211)
norm = np.linalg.norm
unit = lambda x: x / norm(x)
energy = lambda x: float(x @ (H @ x) / (x @ x))
ev, vec = eigsh(H, k=2, which='SA', tol=1e-12, v0=rng.normal(size=H.shape[0]))
idx = np.argsort(ev)
ev, vec = ev[idx], vec[:, idx]
ed_residuals = [float(norm(H @ vec[:, j] - ev[j]*vec[:, j])) for j in range(2)]
assert abs(ev[0] - (-8.457923351395)) < 2e-11
assert max(ed_residuals) < 1e-9

spins = 2*((model.states[:, None] >> np.arange(16)) & 1)-1
sub = [i for i in range(16) if (i//4 + i%4) % 2 == 0]
marshall = (-1.)**np.sum(spins[:, sub] == 1, axis=1)
nncorr = sum(spins[:, i]*spins[:, j] for i,j,J in model.bonds if J == 1.)
b = unit(marshall * np.exp(-0.08*nncorr + 0.03*rng.normal(size=len(spins))))

def step(v):
    e = energy(v)
    g = H @ v - e*v
    Q = np.column_stack((unit(v), unit(g)))
    w, U = np.linalg.eigh(Q.T @ (H @ Q))
    c = U[:, 0]
    if c[0] < 0: c = -c
    alpha = float(c[1]/(norm(g)*c[0]))
    target = v + alpha*g
    return unit(target), alpha, target

p1, a1, t1 = step(b)
V, _ = np.linalg.qr(np.column_stack((b, H @ b)))
proj = lambda x: V @ (V.T @ x)
p2, a2, t2 = step(p1)
copy2 = unit(proj(t2))
if copy2 @ p1 < 0: copy2 = -copy2
f = p1/b
Lb = (H @ b)/b
C = ((H @ (b*f)) - f*(H @ b))/b
L1 = (H @ p1)/p1
comm_error = float(norm(p1*(L1-Lb-C/f)))
missing = (H @ p1) - p1*Lb
g1 = H @ p1 - energy(p1)*p1
outside = lambda x: x-proj(x)

# The same restriction with an added independent H^2 b direction is the broken
# version of the asserted round-2 stall: its copy must retain the exact round.
V3, _ = np.linalg.qr(np.column_stack((b, H @ b, H @ (H @ b))))
expanded_copy2 = unit(V3 @ (V3.T @ t2))
if expanded_copy2 @ p2 < 0: expanded_copy2 = -expanded_copy2
assert norm(copy2-p1) < 1e-11
assert norm(expanded_copy2-p2) < 1e-11
assert energy(p2) < energy(p1)-1e-4
assert comm_error < 1e-11
assert norm(missing) > 1e-2

# Node support and importance-sampling degeneracy: a rare row in a finite lattice.
j = int(np.argmin(abs(b)-np.median(abs(b))))
K = b.copy()
K[j] *= 1e-4
K = unit(K)
S = K.copy()
S[j] += 0.05
q = K*K
r = S/K
mu1, mu2, mu4 = float(q@r), float(q@(r*r)), float(q@(r**4))
L = mu2-mu1**2
L_amplitude = float(norm(S-mu1*K)**2)
rho = mu4/mu2**2
assert abs(L-L_amplitude) < 1e-13
assert np.max(abs(r[np.arange(len(r)) != j]-1.)) == 0.
Kzero = K.copy(); Kzero[j] = 0.
targetzero = Kzero - .1*(H @ Kzero-energy(Kzero)*Kzero)
assert abs(targetzero[j]) > 1e-5

# Fixed-operator error propagation is exact; compare two residual directions.
e_smooth = unit(g1)
e_rough = rng.normal(size=len(b))*p1
e_rough -= p1*(p1@e_rough)
e_rough = unit(e_rough)
prop = {}
for name,e in [('residual',e_smooth),('random_multiplicative',e_rough)]:
    h = H @ e-energy(p1)*e
    m1,m2 = float(e@h),float(h@h)
    direct = float(norm(e+a2*h)**2)
    formula = 1+2*a2*m1+a2*a2*m2
    assert abs(direct-formula) < 1e-11
    prop[name] = dict(m1=m1,m2=m2,norm2_multiplier=direct)

out = dict(
    model=dict(L=4,J2=0.5,sector='Sz=0',dim=len(b),seed=20261211),
    ed=dict(energies=ev.tolist(),residuals=ed_residuals),
    closure=dict(Ebase=energy(b),Eround1=energy(p1),Eexact_round2=energy(p2),
        Ecopy_round2=energy(copy2),alpha1=a1,alpha2=a2,
        round1_copy_residual=float(norm(t1-proj(t1))),
        round2_kept=(energy(p1)-energy(copy2))/(energy(p1)-energy(p2)),
        round2_omitted_gradient_share=float(norm(outside(g1))**2/norm(g1)**2),
        commutator_identity_error=comm_error,omitted_commutator_norm=float(norm(missing)),
        expanded_class_copy_error=float(norm(expanded_copy2-p2))),
    rare_row=dict(row=j,probability=float(q[j]),ratio=float(r[j]),
        population_variance=L,amplitude_error=L_amplitude,
        infidelity=1-mu1*mu1/mu2,rho=rho,
        expected_hits_in_180032=float(180032*q[j]),
        probability_no_hits=float(np.exp(180032*np.log1p(-q[j]))),
        conditional_empirical_variance_if_no_hit=0.,
        exact_zero_target_amplitude=float(targetzero[j])),
    fixed_operator_error_propagation=prop,
    verdict='PASS: identities, exact-space stall, expanded-space control, rare-row support control')

# Independent reconstruction of the held-out ratios from saved term amplitudes.
# Dho contains raw amplitudes, NOT ratios; divide by the signed reference first.
raw = np.load('/scratch/a/A.Otaifi/ppsum_8x8_fitK_data/check/termvals.npz')
kr = np.load('/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sign_r2/inputs/eval_K.npz')
lnK = kr['lnB_K'][raw['held']]
Kheld = np.cos(lnK.imag)*np.exp(lnK.real-np.median(lnK.real))
disk = {}
for T in (1,3):
    terms = raw[f'Dho_T{T}']*raw[f'c_T{T}'][None,:]
    rr = terms.sum(axis=1)/Kheld
    ww = rr**2/np.sum(rr**2)
    order = np.argsort(ww)[::-1]
    ee = (rr/rr.mean()-1)**2
    rec = dict(n=len(rr),infidelity=float(1-rr.mean()**2/np.mean(rr**2)),
        ESS=float(1/np.sum(ww**2)),rho=float(len(rr)*np.sum(ww**2)),
        top1_fourth_share=float(ww[order[0]]**2/np.sum(ww**2)),
        top5_norm_share=float(ww[order[:5]].sum()),
        top100_norm_share=float(ww[order[:100]].sum()),
        top5_residual_share=float(ee[order[:5]].sum()/ee.sum()),
        top100_residual_share=float(ee[order[:100]].sum()/ee.sum()),
        infidelity_omitting_top5_diagnostic=float(1-np.mean(np.delete(rr,order[:5]))**2/np.mean(np.delete(rr,order[:5])**2)),
        residual_share_lnK_below_median_minus8=float(ee[lnK.real < np.median(lnK.real)-8].sum()/ee.sum()))
    published = json.loads(Path(f'/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_8x8_fitK/fit_T{T}.json').read_text())['held']
    assert abs(rec['ESS']/published['ESS']-1) < 1e-10
    assert abs(rec['infidelity']-published['infidelity']) < 1e-10
    disk[f'T{T}'] = rec
out['disk_ratio_reconstruction'] = disk
(HERE/'checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
