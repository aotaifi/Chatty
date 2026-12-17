"""ws8r4tail.py: rare-row variance statistic of the START psi_3 (null reference for the round-4 tail).  Rows = existing Born rows of psi_3 from the same sampler/size as the final_eval own-sample of the two fits (1024 walkers x 16 samples = rnd_r4_pool.npz, 16384 rows; also c0 32768 and sel 49152 rows).
E_L = H psi_3 / psi_3 (1024 images); var(E_L) and the share of sum (E_L - mean)^2 carried by the largest-|E_L - mean| rows (1, 5, 20, 164 = 1%), plus the same on 20 random 16384-row subsets of the 49152 sel rows (spread)."""
import sys, json, numpy as np
import ws8lib as W, ws8be
BE = ws8be.backend(); D = '/scratch/a/A.Otaifi/wsloop_8x8_data'; f1 = np.array(np.load(f'{D}/psi3_ctrl.npz')['f'], float); out = {}
def stat(el):
    d2 = (el - el.mean()) ** 2; o = np.sort(d2)[::-1]; return dict(n=int(len(el)), E_mean=float(el.mean()), var_EL=float(el.var()), share_top1=float(o[:1].sum() / d2.sum()), share_top5=float(o[:5].sum() / d2.sum()), share_top20=float(o[:20].sum() / d2.sum()), share_top1pct=float(o[:len(el) // 100].sum() / d2.sum()), max_abs_dev=float(np.sqrt(o[0])))
els = {}
for tag in ('rnd_r4_pool', 'rnd_r4_c0', 'rnd_r4_sel'):
    w = np.load(f'{D}/r4fit/{tag}.npz')['rows'].astype(np.uint64); P, H = BE.hpsi(f1, 1.0, w); els[tag] = H / P; out[tag] = stat(els[tag]); print(tag, json.dumps(out[tag]), flush=True)
el = els['rnd_r4_sel']; rng = np.random.default_rng(5); sub = [stat(el[rng.choice(len(el), 16384, replace=False)]) for _ in range(20)]; v = np.array([s['var_EL'] for s in sub]); t1 = np.array([s['share_top1'] for s in sub])
out['subsets_16384_of_sel'] = dict(var_EL_mean=float(v.mean()), var_EL_min=float(v.min()), var_EL_max=float(v.max()), share_top1_mean=float(t1.mean()), share_top1_max=float(t1.max())); print(json.dumps(out['subsets_16384_of_sel']))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
