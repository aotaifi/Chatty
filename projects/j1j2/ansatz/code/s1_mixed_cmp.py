"""s1_mixed_cmp.py MIXED_DIR F64_DIR WEIGHTS_NPZ OUT.json: stage 2 (2): rows with |c1_mixed - c1_f64| > 1e-2, their count and summed Wtr / Who share (weights from the f64 fit weights.npz), plus rms, max, sign (sg, sx-derived) differences and the f64-recomputed rows' bit equality."""
import sys, json, numpy as np
M, F, Wn, out = sys.argv[1:5]
cm = np.load(f'{M}/c1.npy'); cf = np.load(f'{F}/c1.npy'); W = np.load(Wn); Wtr, Who = W['Wtr'], W['Who']; fl = np.load(f'{M}/flagged.npy'); n = len(cf)
assert cm.shape == cf.shape and Wtr.shape == cf.shape
for k in ('pool_row', 'words', 'ho', 'chain', 'src'): assert np.array_equal(np.load(f'{M}/{k}.npy'), np.load(f'{F}/{k}.npy')), k
d = cm - cf; ad = np.abs(d); big = ad > 1e-2
sgd = (np.load(f'{M}/sg.npy', mmap_mode='r') != np.load(f'{F}/sg.npy', mmap_mode='r')).any(1)
r = dict(n=int(n), n_gt_1e2=int(big.sum()), frac_gt_1e2=float(big.mean()), Wtr_share_gt_1e2=float(Wtr[big].sum()), Who_share_gt_1e2=float(Who[big].sum()), n_gt_1e2_unflagged=int((big & ~fl).sum()), Wtr_share_gt_1e2_unflagged=float(Wtr[big & ~fl].sum()), Who_share_gt_1e2_unflagged=float(Who[big & ~fl].sum()),
         rms_plain=float(np.sqrt(np.mean(d ** 2))), rms_Wtr=float(np.sqrt(np.sum(Wtr * d ** 2))), rms_Who=float(np.sqrt(np.sum(Who * d ** 2))), max_abs=float(ad.max()), n_rows_sg_diff=int(sgd.sum()), Wtr_share_sg_diff=float(Wtr[sgd].sum()), Who_share_sg_diff=float(Who[sgd].sum()),
         n_flagged=int(fl.sum()), frac_flagged=float(fl.mean()), Wtr_share_flagged=float(Wtr[fl].sum()), Who_share_flagged=float(Who[fl].sum()), flagged_rows_max_abs_d=float(ad[fl].max()) if fl.any() else 0.0, flagged_rows_n_differing=int((ad[fl] > 0).sum()) if fl.any() else 0)
json.dump(r, open(out, 'w'), indent=1)
print('S1_MIXED_CMP ' + ' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in r.items()))
