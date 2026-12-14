"""CPU exact identities; uses the existing project's Sz=0 Hamiltonian helper.
Only writes alternatives_checks.json beside this script; no project imports write caches.
"""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, expm_multiply

P = Path('/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2')
sys.path.insert(0, str(P / 'docs/theory/review_items46_47_scripts'))
from common import Model, bonds_square

rng = np.random.default_rng(20261211)
m = Model(16, bonds_square(4, .5))
H = m.H
n = H.shape[0]
bits = ((m.states[:, None] >> np.arange(16)) & 1)
spins = 2*bits-1
sub = [i for i in range(16) if (i//4+i%4)%2 == 0]
s = (-1.)**bits[:, sub].sum(axis=1)
corr = sum(spins[:, i]*spins[:, j] for i,j,J in m.bonds if J == 1)
a = np.exp(-.08*corr+.03*rng.normal(size=n))
a /= np.linalg.norm(a)
g = s*a
Hs = sp.diags(s) @ H @ sp.diags(s)
coo = Hs.tocoo()
off = coo.row != coo.col
r,c,h = coo.row[off], coo.col[off], coo.data[off]
bad = h > 0
rb, cb, hb = r[bad], c[bad], h[bad]
K = sp.csr_matrix((h[~bad],(r[~bad],c[~bad])),shape=(n,n))

def fn(a0):
    pot = np.bincount(rb, weights=hb*a0[cb]/a0[rb], minlength=n)
    return K+sp.diags(H.diagonal()+pot)

def ground(A):
    w,v = eigsh(A, k=1, which='SA', tol=2e-12, v0=a)
    vec = v[:,0]
    if vec@a < 0: vec = -vec
    return float(w[0]),vec,float(np.linalg.norm(A@vec-w[0]*vec))

def ev(v):
    return float(v@(Hs@v)/(v@v))

def ritz(V):
    Q,_ = np.linalg.qr(V)
    w,v = np.linalg.eigh(Q.T@(Hs@Q))
    out = Q@v[:,0]
    if out@a < 0: out=-out
    return float(w[0]),out,Q

def step(v):
    return ritz(np.column_stack((v,Hs@v)))[1]

E0,gs,res0 = ground(Hs)
F = fn(a)
D = F-Hs
ef,u,resfn = ground(F)
v = rng.normal(size=n); v /= np.linalg.norm(v)
upper = rb < cb
edge = np.sum(hb[upper]*a[rb[upper]]*a[cb[upper]]*
              (v[rb[upper]]/a[rb[upper]]-v[cb[upper]]/a[cb[upper]])**2)
_,p2,Q = ritz(np.column_stack((a,Hs@a,Hs@(Hs@a))))
dha = D@(Hs@a)
outside = dha-Q@(Q.T@dha)
f2res = F@(F@a)-Hs@(Hs@a)-dha
loop1=step(a); loop2=step(loop1)
proj = expm_multiply(-.05*F,a)

def grad(a0,u0):
    flux=hb*a0[cb]/a0[rb]*u0[rb]**2
    return (np.bincount(cb,weights=flux,minlength=n)-
            np.bincount(rb,weights=flux,minlength=n))

ga=grad(a,u)
direction=rng.normal(size=n); direction-=direction.mean()
eps=1e-5
ep=ground(fn(a*np.exp(eps*direction)))[0]
em=ground(fn(a*np.exp(-eps*direction)))[0]
fd=(ep-em)/(2*eps)
mixed=a*u; mixed/=mixed.sum()
wrong_u=np.sqrt(mixed)
wrong=float(grad(a,wrong_u)@direction)
gradparams=float(np.sum(u[rb]**2*hb*a[cb]/a[rb]*(direction[cb]-direction[rb])))
e_fu,_,resfu=ground(fn(u))
q_u=float(u@(fn(u)@u))
trial=a*np.exp(-10*ga)
e_trial,_,restrial=ground(fn(trial))
q_trial=float(u@(fn(trial)@u))

# Explicit near-reference-node counterexample; all sums are exhaustive.
ref=a.copy(); j=int(np.argmin(a)); ref[j]*=1e-7
copy=ref.copy(); copy[j]+=.05
error=(copy-ref)**2
born=ref**2/(ref@ref)
env=ref**2+copy**2; Zenv=env.sum(); prop=env/Zenv
integrand_born=error/born
integrand_env=error/prop
loss=float(error.sum())
var_born=float(born@(integrand_born-loss)**2)
var_env=float(prop@(integrand_env-loss)**2)
tq=float(np.sum(prop*ref*copy/env))
tt=float(np.sum(prop*ref**2/env)); cc=float(np.sum(prop*copy**2/env))
inf_env=1-tq*tq/(tt*cc)
inf_exact=1-(ref@copy)**2/((ref@ref)*(copy@copy))

# Infinitesimal copy = projected gradient in a fixed linear class.
Q1=np.linalg.qr(np.column_stack((a,Hs@a)))[0]
rr=Hs@a-ev(a)*a
projected=Q1@(Q1.T@rr)
slope=-2*float(projected@projected)
dt=1e-6
copied=Q1@(Q1.T@(a-dt*rr)); copied/=np.linalg.norm(copied)
fd_slope=(ev(copied)-ev(a))/dt
stationary=Hs@loop1-ev(loop1)*loop1

out={
 'model': {'N':16,'J2':.5,'dimension':n,'seed':20261211,'E0':E0,
           'eigen_residual_max':max(res0,resfn,resfu,restrial),
           'nonzero_exchange_degree_mean_uniform':float(np.mean(np.diff(H.indptr)-1))},
 'fixed_node_identities': {
   'Da_norm':float(np.linalg.norm(D@a)),
   'edge_quadratic':float(edge),'matrix_quadratic':float(v@(D@v)),
   'quadratic_difference':float(abs(edge-v@(D@v))),
   'broken_omit_sign_flip_potential_identity_error':float(np.linalg.norm((K+sp.diags(H.diagonal()))@a-Hs@a)),
   'F2_identity_norm':float(np.linalg.norm(f2res)),
   'DHa_norm':float(np.linalg.norm(dha)),
   'outside_K2_norm':float(np.linalg.norm(outside)),
   'outside_fraction_of_DHa':float(np.linalg.norm(outside)/np.linalg.norm(dha)),
   'outside_fraction_of_F2a':float(np.linalg.norm(outside)/np.linalg.norm(F@(F@a))),
   'loop2_K2_projection_residual':float(np.linalg.norm(loop2-Q@(Q.T@loop2))),
   'loop2_Evar':ev(loop2),'Lanczos2_Evar':ev(p2),
   'FN_short_projection_min_amplitude':float(proj.min()),
   'FN_ground_min_amplitude':float(u.min())},
 'FN_derivative': {
   'finite_difference':fd,'analytic':float(ga@direction),
   'parameter_formula':gradparams,'absolute_error':float(abs(fd-ga@direction)),
   'sum_full_log_gradient':float(ga.sum()),
   'broken_mixed_instead_of_pure':wrong,
   'broken_mixed_error':float(abs(wrong-fd))},
 'FN_descent': {
   'old_EFN':ef,'old_Evar':ev(a),'projected_Evar':ev(u),'new_EFN':e_fu,
   'energy_drop_identity_error':float(abs(ev(u)-(ef-u@(D@u)))),
   'Q_at_full_amplitude_refresh':q_u,
   'Q_trial':q_trial,'EFN_trial':e_trial,
   'majorization_gap':q_trial-e_trial},
 'envelope': {
   'index':j,'reference_probability':float(born[j]),
   'envelope_probability':float(prop[j]),'squared_error':loss,
   'Born_single_sample_variance':var_born,'envelope_single_sample_variance':var_env,
   'variance_ratio':var_born/var_env,
   'max_error_over_envelope':float(np.max(error/env)),
   'envelope_infidelity_identity_error':float(abs(inf_env-inf_exact)),
   'expected_hits_180032_Born':180032*float(born[j]),
   'expected_hits_180032_envelope':180032*float(prop[j])},
 'projected_VMC': {'analytic_initial_energy_slope':slope,'finite_difference_slope':fd_slope,
   'tangent_residual_at_Ritz_optimum':float(np.linalg.norm(Q1.T@stationary))},
 'cost_tree_counts': {str(N):{'d_assumed':2*N,'d_bound':4*N,
   'p1_amp':1+2*N,'p1_walker':2*N*(1+2*N),
   'p2_amp':1+2*N+(2*N)**2,'p2_walker':2*N*(1+2*N+(2*N)**2)} for N in [64,100]}
}
assert out['fixed_node_identities']['Da_norm']<1e-11
assert out['fixed_node_identities']['quadratic_difference']<1e-11
assert out['fixed_node_identities']['F2_identity_norm']<1e-10
assert out['fixed_node_identities']['outside_K2_norm']>1e-3
assert out['fixed_node_identities']['loop2_K2_projection_residual']<1e-10
assert ev(p2)<=ev(loop2)+1e-10
assert u.min()>0 and proj.min()>0
assert abs(fd-ga@direction)<2e-8
assert abs(wrong-fd)>1e-6
assert e_fu<=ev(u)+1e-10 and ev(u)<=ef+1e-10
assert e_trial<=q_trial+1e-10 and q_trial<ef
assert abs(inf_env-inf_exact)<1e-12
assert abs(fd_slope-slope)<1e-4
assert np.linalg.norm(Q1.T@stationary)<1e-10
Path(__file__).with_name('alternatives_checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
