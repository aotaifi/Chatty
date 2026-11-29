#!/usr/bin/env python3
"""r1prime_spec.py: the R1' fit spec = R1's spec_r1.json + exactly the registered changes (PLAN_pfaffian.md "R1' DESIGN FINAL", "R1' FIT PLACEMENT RULE").
Registered changes (everything else must equal R1's value, asserted): pool path + sha, proj 'simple', the warm-start (ii) keys, the code pins (simple/ copies), fit_sec.
usage: r1prime_spec.py build  KIND POOL POOLSHA WARM_THETA8 WARM_NPZ P2_SOURCE CODEDIR OUT [--placeholder]   KIND slice|pdb  (fit_sec 165000 | 25000)
       r1prime_spec.py check  SPEC KIND                 re-assert the diff of an existing spec against R1's (exit 1 if not)
       r1prime_spec.py diff   SPEC                      print the diff
"""
import json, sys, os, hashlib

REF = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/r1/fit/spec_r1.json'                      # R1's spec (Paderborn H100 copy, job 4143668)
REF_SHA = 'd5eda1fd9b605468de2551a2936445defb7fe6d73aaf0d326772cf0750d170ac'
PREP = '/project/theorie/a/A.Otaifi/runs/j1j2/r1prime_prediction/B2_main/spec_r1prime_s307.json'  # s307_prep.py output: the start-(ii) keys (lam by the mean-phasor rule)
PREP_SHA = '60282643ab95bc5dbf0efbaff53fd3c98adcea8d7f08ae4adaa72692cca2e747'
THETA_SRC = '/project/theorie/a/A.Otaifi/runs/j1j2/r1prime_prediction/B2_main/theta_warm_s307.npy'  # P_1 = s306 (f, RBM), P_2 = s307's f (RBM dropped), lam 0.0372
THETA_SHA = '0b262f6eed6641fbc5ec7df5a2bad701039708553956989e54e4cec62ce1c8d3'
S306 = '/scratch/a/A.Otaifi/rbmpp8/rb8_retrain/s306/train/params_final.npz'; S306_SHA = '45fa54e601bcf9c1fc79d24825066e9f58bbabca855b6a0de88ce6e120c36c5d'
S307 = '/scratch/a/A.Otaifi/rbmpp8/rb8_retrain/s307/train/params_final.npz'; S307_SHA = 'b86a0f36728cde17646f9583a45bb43c22f16888fffd272ed1daa94b167fe42b'
# code pins (ansatz/code/simple/, the copies the probes and the s306 labels used)
CODE_PINS = {'pool_fit.py': '6c525714a7e0b282d62c95c1f41d0477bad6fdd9d009249d9dc4ee4097902afa', 'cx_lib.py': 'f320a0954d53c6155cc462d33b91602de7478a5e0cfdc2ee74d5a125cf281a45',
             'rbmpp_lib.py': '97eade567b035835ba6d74d4b5f21a11612cdf264769152ee3d1533f812d82fb'}
B2_PIN = '018cf955b4c406e62a0f6defc9b2954b13bc23068b2d3bd36cab710fdee81ae8'          # simple/b2_prep.py
PP2_PIN = '0eab0a5f102a758af5bb716ecd4ca52b3cb6a2b95997481db523e90e5938b13a'         # simple/pp2_lemma.py (imported; not in the spec pins, as in R1)
FIT_SEC = {'slice': 165000.0, 'pdb': 25000.0}
PLACEHOLDER = 'PENDING_POOL_GATE'
# keys allowed to differ from R1's spec, by registered reason
D_POOL = {'pool', 'pool_sha256'}
D_PROJ = {'proj'}
D_WARM = {'warm_npz', 'warm_theta8', 'p2_source', 'lambda_init_re', 'lambda_init_im', '_p2_sep', 'p2_phase_phi', 'p2_logratio_median', 'p2_logratio_median_se', 'p2_logratio_q', 'p2_logratio_n'}
D_PIN = {'code_sha256', 'b2_code_sha256'}
D_FS = {'fit_sec'}
ALLOWED = D_POOL | D_PROJ | D_WARM | D_PIN | D_FS
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


def _need(path, want, what):
    h = sha(path)
    if h != want: raise SystemExit(f'REFUSED: {what} sha {h[:12]} != pinned {want[:12]} ({path})')


def build(kind, pool, pool_sha, theta8, warm_npz, p2_source, code_dir, placeholder=False):
    assert kind in FIT_SEC, kind
    _need(REF, REF_SHA, "R1's spec_r1.json"); _need(PREP, PREP_SHA, 's307_prep spec')
    ref = json.load(open(REF)); prep = json.load(open(PREP))
    sp = json.loads(json.dumps(ref))
    sp['pool'] = pool; sp['pool_sha256'] = PLACEHOLDER if placeholder else pool_sha
    sp['proj'] = 'simple'
    for k in ('warm_theta8', 'p2_source', 'lambda_init_re', 'lambda_init_im', '_p2_sep', 'p2_phase_phi', 'p2_logratio_median', 'p2_logratio_q', 'p2_logratio_n'): sp[k] = prep[k]
    sp['warm_theta8'] = theta8; sp['warm_npz'] = warm_npz; sp['p2_source'] = p2_source
    sp.pop('p2_logratio_median_se', None)                                  # R1's standard error of the median on R1's pool: not defined for start (ii)
    sp['code_sha256'] = {f: sha(os.path.join(code_dir, f)) for f in CODE_PINS}; sp['b2_code_sha256'] = sha(os.path.join(code_dir, 'b2_prep.py'))
    sp['fit_sec'] = FIT_SEC[kind]
    return sp


def diff(sp):
    ref = json.load(open(REF)); lines = []
    for k in sorted(set(ref) | set(sp)):
        a, b = ref.get(k, '<absent>'), sp.get(k, '<absent>')
        if a != b: lines.append(f'{k}: R1 {json.dumps(a)} -> R1p {json.dumps(b)}')
    return lines


def check(sp, kind, placeholder_ok=False):
    """assert the registered diff: only ALLOWED keys differ; the registered values of the changed keys; every other key equals R1's."""
    _need(REF, REF_SHA, "R1's spec_r1.json")
    ref = json.load(open(REF)); prep = json.load(open(PREP))
    bad = [k for k in set(ref) | set(sp) if ref.get(k, '<absent>') != sp.get(k, '<absent>') and k not in ALLOWED]
    assert not bad, f'keys differ from R1 outside the registered set: {sorted(bad)}'
    assert sp['proj'] == 'simple', sp.get('proj')
    assert sp['fit_sec'] == FIT_SEC[kind], (sp['fit_sec'], kind)
    assert sp['code_sha256'] == CODE_PINS and sp['b2_code_sha256'] == B2_PIN, 'code pins differ from the registered simple/ copies'
    for k in ('lambda_init_re', 'lambda_init_im', '_p2_sep', 'p2_phase_phi', 'p2_logratio_median', 'p2_logratio_q'): assert sp[k] == prep[k], k   # start (ii) values as s307_prep wrote them
    assert abs(sp['lambda_init_re'] - 0.0372230751468) < 1e-12 and sp['lambda_init_im'] == prep['lambda_init_im'] and abs(sp['lambda_init_im']) < 1e-15   # lam real 0.0372
    for k in ('max_steps', 'seed', 'B', 'B_acc', 'B_ho', 'K', 'tau', 'tau_min', 'anneal_steps', 'z_acc', 'ho_every', 'flat_tol', 'lam0', 'lam_cap', 'lam_floor', 'lam_b', 'save_theta_at', 'tail_avg_steps', 'rbm_M', 'arm'):
        assert sp[k] == ref[k], k                                          # R1's fitter, steps, seed, damping schedule, stop rule, tail average
    assert sp['max_steps'] == 1500 and sp['tail_avg_steps'] == [600, 750, 900, 1050, 1200, 1350]
    assert sp['pool_sha256'] == PLACEHOLDER if placeholder_ok and sp['pool_sha256'] == PLACEHOLDER else len(sp['pool_sha256']) == 64
    assert os.path.basename(sp['warm_theta8']) == 'theta_warm_s307.npy'
    return diff(sp)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        kind, pool, psha, th, wn, p2, cd, out = sys.argv[2:10]; ph = '--placeholder' in sys.argv
        sp = build(kind, pool, psha, th, wn, p2, cd, ph); d = check(sp, kind, placeholder_ok=ph)
        json.dump(sp, open(out, 'w'), indent=1); open(os.path.splitext(out)[0] + '_diff_vs_R1.txt', 'w').write('\n'.join(d) + '\n')
        print(f'spec {out}: {len(d)} keys differ from R1 (all registered); written {os.path.splitext(out)[0]}_diff_vs_R1.txt')
    elif cmd == 'check':
        sp = json.load(open(sys.argv[2])); d = check(sp, sys.argv[3], placeholder_ok=sp['pool_sha256'] == PLACEHOLDER); print('\n'.join(d)); print('DIFF OK')
    elif cmd == 'diff': print('\n'.join(diff(json.load(open(sys.argv[2])))))
