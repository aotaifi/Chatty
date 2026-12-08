#!/usr/bin/env python3
"""Counter-example for 'sign of the exchange absorbed in g_b' (resting_energy item 34a/34b):
a two-exchange path that moves one site twice, (i,j) then (j,l), has m=2 exchanges but net k=1 flip.
psiA(x')/psiA(x) = (-1)^k det M[(B,B),(A,A)] = -minor, whereas a per-exchange sign gives (-1)^m = +1."""
import sys
sys.argv = [sys.argv[0], '4', '7']
exec(open(__file__.replace('geminal_shared_site_sign_example.py', 'geminal_minor_adversarial.py')).read().split('# ---------------- Q1')[0])
done = 0
for b1 in bonds:
    x1 = exch(x, b1)
    if x1 is None: continue
    i, j = (b1 if x[b1[0]] == 1 else b1[::-1])
    for b2 in bonds:
        if b2 == b1 or j not in b2: continue
        l = b2[0] if b2[1] == j else b2[1]
        if x1[l] != 0: continue
        x2 = exch(x1, b2); A, B = netsets(x, x2)
        mn = Mg.ratio(A, B)
        print(f"path ({i},{j}) then ({j},{l}): net A={A} B={B}  psiA ratio {psiA(x2)/px:+.6f}  "
              f"minor {mn:+.6f}  (-1)^k*minor {-mn:+.6f}  (-1)^m*minor {mn:+.6f}")
        done += 1
        if done == 3: sys.exit()
