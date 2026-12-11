"""symk_short.py DIR (symK_8x8 short known-case chains): mean E_mix/site after burn with a block-of-blocks error (bins of 5, short runs: an indication,
not a quotable number) for E_X1t (K, translations), F_full (PK), B_broken (full_permbroken), and each minus E_K = -0.4989409(41) (r8x8_Kbase, 8 chains)."""
import os, sys, glob
import numpy as np
D = sys.argv[1]; EK, dEK = -0.4989409, 4.1e-6
for pat in ('E_X1t*', 'F_full*', 'B_broken*'):
    for d in sorted(glob.glob(os.path.join(D, pat))):
        f = os.path.join(d, 'E_mix.npy')
        if not os.path.isdir(d) or not os.path.exists(f): print(f'SHORT {os.path.basename(d)}: no E_mix.npy'); continue
        e = np.load(f); n = len(e) // 5 * 5
        if n < 10: print(f'SHORT {os.path.basename(d)}: only {len(e)} post-burn blocks'); continue
        b = e[:n].reshape(-1, 5).mean(1); m = e.mean(); s = b.std(ddof=1) / np.sqrt(len(b))
        print(f'SHORT {os.path.basename(d)}: {len(e)} blocks E/site {m:.7f} +- {s:.1e} (bins of 5); minus E_K {m - EK:+.2e} +- {np.hypot(s, dEK):.1e} = {(m - EK) / np.hypot(s, dEK):+.1f} sigma; relative {(m - EK) / abs(EK):+.2e}')
