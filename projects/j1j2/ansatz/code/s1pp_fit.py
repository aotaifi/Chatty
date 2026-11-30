"""s1pp_fit.py OUT SPEC.json : S1_PP fit = b2_prep.fit (pool_fit arm pp8) with the HELD-OUT row weights = S1's W_ho (stored in the pool as 'W_ho') instead of the decade-balanced rule (lead 2026-11-30: S1 and S1_PP differ
only in the class).  Training weights are pool['w_in'] (= S1's W_train, one group).  Patch: b2_prep.pool_weights_med (called by b2_prep.fit's patch of pool_fit.pool_weights for the held-out sampler) returns w_in = W_ho."""
import os, sys, json, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import b2_prep as B2
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
if __name__ == '__main__':
    OUT, SPF = sys.argv[1], sys.argv[2]; SP = json.load(open(SPF))
    if SP.get('s1pp_fit_sha256') and SP['s1pp_fit_sha256'] != sha(os.path.abspath(__file__)): print('CODE DRIFT s1pp_fit.py'); sys.exit(3)
    z = np.load(SP['pool']); Who = np.asarray(z['W_ho']); assert abs(Who.sum() - 1) < 1e-9 and np.all(Who[~z['ho']] == 0) and np.asarray(z['decs_rel']).tolist() == [0]
    B2.pool_weights_med = lambda lBx, chain, betas, decs_rel, rho, xorb, ho_fn=None, med=None: dict(w_in=Who)
    B2.fit(OUT, SP)
