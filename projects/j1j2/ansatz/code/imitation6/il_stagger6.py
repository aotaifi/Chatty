"""Scores of F = M_s^2 (staggered magnetisation squared) at 6x6, by linearity from piecesB.json (no new pass).
M_s^2 = const + 2 sum_{i<j} eps_i eps_j s_i s_j, eps = (-1)^(x+y); S_E, S_F, S_F_lo, S_E_perp, S_F_perp are linear in F.
Computed twice: from the 9 symmetric classes and from the 630 plain pairs (must agree)."""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fngrad'))
from fs_lib import disp_classes
L = 6; I, J, cls, labels = disp_classes(L); par = lambda i: (i % L + i // L) % 2
epsq = np.array([1 if par(i) == par(j) else -1 for i, j in zip(I, J)])
ce = {c: int(epsq[cls == c][0]) for c in range(len(labels))}
assert all(len(set(epsq[cls == c])) == 1 for c in ce) and len(I) == 630
RUN = '/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/candidate_pieces_6x6'
rows = {r['label']: r for r in json.load(open(f'{RUN}/piecesB.json'))['rows']}
def comb(keys, w):
    return {k: float(sum(wi * rows[x][k] for x, wi in zip(keys, w))) for k in ('S_E', 'S_F', 'S_F_lo', 'S_E_perp', 'S_F_perp')}
out = {'class_sign': {str(labels[c]): ce[c] for c in ce},
       'classes': comb([f'Jsym{c}' for c in ce], [ce[c] for c in ce]),
       'pairs': comb([f'Jp{i}_{j}' for i, j in zip(I, J)], list(epsq))}
for k in ('classes', 'pairs'):
    o = out[k]; o['m'] = (o['S_E'] - o['S_F']) / o['S_E']; o['m_lo'] = (o['S_E'] - o['S_F_lo']) / o['S_E']
    o['m_perp'] = (o['S_E_perp'] - o['S_F_perp']) / o['S_E_perp']; o['SE_perp_over_SE'] = o['S_E_perp'] / o['S_E']
os.makedirs(f'{RUN}/stagger', exist_ok=True); json.dump(out, open(f'{RUN}/stagger/stagger.json', 'w'), indent=1); print(json.dumps(out, indent=1))
