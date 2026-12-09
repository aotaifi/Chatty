#!/usr/bin/env python3
"""s3t_report.py [--gain_x1 3.41e-4 --gain_x1_err 1.3e-5]: numbers of the T1 grade from the finished chains (grade/T1/final/T1_<j>/E_mix.npy), P0 (grade/P0), K.
E_FN(T1) per site from quotable.check_series on the 8 chains; gain_T = E_P0 - E_T (unpaired, errors in quadrature, as quotable.py diff); kept share = gain_T / gain_X1 with
err^2 = (err_gain_T/gain_X1)^2 + (share err_gain_X1/gain_X1)^2.  Prints a block for the report; writes grade/T1/report.txt."""
import sys, re, numpy as np
sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools'); import quotable
R = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/grade'; K = -0.4989409; Kerr = 4.1e-6
gx = float(sys.argv[sys.argv.index('--gain_x1') + 1]) if '--gain_x1' in sys.argv else 3.41e-4; egx = float(sys.argv[sys.argv.index('--gain_x1_err') + 1]) if '--gain_x1_err' in sys.argv else 1.3e-5
T = [np.load(f'{R}/T1/final/T1_{j}/E_mix.npy') for j in range(8)]; P = [np.load(f'{R}/P0/P0_{j}/E_mix.npy') for j in range(8)]
def val(name, arrs):
    rc, lines = quotable.check_series(name, arrs); m = re.search(r'= (\S+) \+- (\S+) \(', lines[0]); return rc, lines[0], float(m.group(1)), float(m.group(2))
rT, hT, eT, sT = val('E_mix/site T1', T); rP, hP, eP, sP = val('E_mix/site P0', P)
g = eP - eT; sg = (sT ** 2 + sP ** 2) ** 0.5; share = g / gx; ssh = ((sg / gx) ** 2 + (share * egx / gx) ** 2) ** 0.5
XX = [np.load(f'{R}/X1_lmu/X1_2/E_mix.npy' if j == 2 else f'{R}/X1_a40/X1_{j}/E_mix.npy') for j in range(8)]; rX, hX, eX, sX = val('E_mix/site X1 (first finished copy per chain)', XX)
b = eP - eX; a_ = eP - eT; var = (((b - a_) / b ** 2) * sP) ** 2 + (sT / b) ** 2 + ((a_ / b ** 2) * sX) ** 2; ssh_corr = var ** 0.5
out = [hT, hP, f'E_FN(T1) = {eT:.6f} +- {sT:.1e} /site; relative to K = {K} (+-{Kerr:.1e}): E_T - K = {eT - K:+.3e} +- {(sT ** 2 + Kerr ** 2) ** 0.5:.1e}',
       f'gain_T = E_P0 - E_T1 = {g:.3e} +- {sg:.1e} /site (unpaired; E_P0 {eP:.6f}(%.0e))' % sP, f'gain_X1 = {gx:.3e} +- {egx:.1e} /site (given)', f'kept share = gain_T/gain_X1 = {share:.3f} +- {ssh:.3f}  (T+P0 part {sg / gx:.3f}, X1 part {abs(share) * egx / gx:.3f})',
       f'{hX}; gain_X1 recomputed = {b:.3e} +- {(sP ** 2 + sX ** 2) ** 0.5:.1e}', f'kept share, P0 error propagated through BOTH gains (P0 is common): {a_ / b:.3f} +- {ssh_corr:.3f}', f'share of the gap P0 -> K held by T: {g / (eP - K):.3f}; chain means T: ' + ' '.join(f'{x.mean():.6f}' for x in T)]
print('\n'.join(out)); open(f'{R}/T1/report.txt', 'w').write('\n'.join(out) + '\n')
