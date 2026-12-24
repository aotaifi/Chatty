"""il_signid.py OUTDIR (env FORM, SEED, SDIR=four_restricted subdir): sign identity of the 4x4 restricted-form states configuration by configuration.
States: (a) th_s1 (trained), (b) th_F = ARM F from s1 final state (regenerated with il_restr.run_F exactly as in S4b if OUTDIR/th_F.npy is missing; checked against the stored E_FN),
(c) th_G (ARM G end); init = the S4b initial state (0.35 N(0,1), SEED).  psi on the full 4x4 sector from the same production code (ctx.psi_raw).  Zeros: |psi| < ZTHR * max|psi| (ZTHR 1e-12) excluded.
Marshall sign: (-1)^(number of up spins on the even sublattice (x+y even)); compared with psi up to a global sign (max of the two agreements)."""
import os, sys, json
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'il_restr.py')).read(); HEAD = src[:src.index('# ----------------------------------------------------------------------- pipeline')]
OUT = sys.argv[1]; sys.argv = [sys.argv[0], OUT + '/tmp_restr']; __file__ = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), 'il_restr.py') if False else '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/imitation6/il_restr.py'
exec(compile(HEAD, 'il_restr_head', 'exec'))
BASE = '/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/four_restricted'; SDIR = os.environ.get('SDIR', FORM); ZTHR = 1e-12; os.makedirs(OUT, exist_ok=True)
th_s1 = np.load(f'{BASE}/{SDIR}/th_s1.npy'); th_G = np.load(f'{BASE}/{SDIR}/th_G.npy'); stored = json.load(open(f'{BASE}/{SDIR}/results_{FORM if FORM != "sub2" else "sub2"}.json'))
fn1 = efn_above(full_state(th_s1)); regen = False
if os.path.exists(f'{OUT}/th_F.npy'): th_F = np.load(f'{OUT}/th_F.npy')
else:
    th_F, Finfo = run_F(th_s1, fn1, 'from_s1'); np.save(f'{OUT}/th_F.npy', th_F); regen = True
    print('regenerated F: rest', Finfo['rest_round'], 'E_FN', Finfo['E_FN_site'], 'stored', stored['F_from_s1']['E_FN_site'], 'rest stored', stored['F_from_s1']['rest_round'], flush=True)
def psi_of(th): raw = raw_of(th); return raw / np.sqrt(np.sum(n * raw * raw))
P = dict(init=psi_of(th_init), a=psi_of(th_s1), b=psi_of(th_F), c=psi_of(th_G)); Rc = np.asarray(sec.R).astype(np.uint64)
maskA = sum(1 << i for i in range(N) if ((i % 4) + (i // 4)) % 2 == 0); pc = np.array([bin(int(x) & maskA).count('1') for x in Rc]); marsh = np.where(pc % 2 == 0, 1.0, -1.0)
amax = np.abs(P['a']).max(); w = n * P['a'] ** 2; w = w / w.sum(); out = dict(form=FORM, sdir=SDIR, regenerated_F=regen, F_E_FN_stored=stored['F_from_s1']['E_FN_site'], F_E_FN_now=efn_above(full_state(th_F)), n_reps=int(sec.D), zero_threshold_rel=ZTHR)
def zero(psi): return np.abs(psi) < ZTHR * np.abs(psi).max()
def cmp(x, y, key):
    ok = ~(zero(P[x]) | zero(P[y])); sx = np.sign(P[x]); sy = np.sign(P[y]); diff = ok & (sx != sy); r = dict(n_compared=int(ok.sum()), n_zero_excluded=int((~ok).sum()), n_diff=int(diff.sum()), frac_diff=float(diff.sum() / max(ok.sum(), 1)), weighted_diff=float(w[diff].sum()), nweighted_count_diff=float(n[diff].sum() / max(n[ok].sum(), 1e-300)),
        weighted_diff_nonzero=float(w[diff].sum() / max(w[ok].sum(), 1e-300)))
    if diff.any():
        pa = np.abs(P['a']); r['diff_abs_psi_a_max_over_max'] = float(pa[diff].max() / amax); r['diff_abs_psi_a_median_over_max'] = float(np.median(pa[diff]) / amax); r['all_abs_psi_a_median_over_max'] = float(np.median(pa[ok]) / amax)
        r['diff_frac_below_1e-3max'] = float((pa[diff] < 1e-3 * amax).mean()); r['diff_frac_below_1e-6max'] = float((pa[diff] < 1e-6 * amax).mean())
    out[key] = r
cmp('a', 'b', 'a_vs_b'); cmp('a', 'c', 'a_vs_c'); cmp('b', 'c', 'b_vs_c'); cmp('init', 'a', 'init_vs_a')
for k in ('init', 'a', 'b', 'c'):
    ok = ~zero(P[k]); agree = float((np.sign(P[k][ok]) == marsh[ok]).mean()); wk = n * P[k] ** 2; wk = wk / wk.sum(); agw = float(wk[ok & (np.sign(P[k]) == marsh)].sum() / wk[ok].sum())
    agn = float(n[ok & (np.sign(P[k]) == marsh)].sum() / n[ok].sum()); out['marshall_' + k] = dict(frac_agree=agree, frac_agree_up_to_global=max(agree, 1 - agree), nweighted_count_agree_up_to_global=max(agn, 1 - agn), weighted_agree_up_to_global=max(agw, 1 - agw), n_zero=int((~ok).sum()))
json.dump(out, open(f'{OUT}/signid_{SDIR}.json', 'w'), indent=1, default=float); print(json.dumps({k: v for k, v in out.items() if k.startswith(('a_vs', 'b_vs', 'init', 'marshall'))}, default=float)[:2500]); print('SIGNID DONE')
