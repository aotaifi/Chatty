#!/usr/bin/env python3
"""r1pp_spec.py: the R1'' fit spec = the R1' Paderborn spec (runs/j1j2/r1prime_fit/pdb/spec_r1prime.json, the spec job 4255548 ran) + exactly the registered change
(PLAN_pfaffian.md "R1'' REGISTRATION"; amended by "HINGE OVERSHOOT DIAGNOSIS"): tr_tau 0.5, tr_logbound True, tr_backtrack 2, and the code pins of the trustr/ copy.  Every other key must equal R1''s value (asserted).
usage: r1pp_spec.py build CODEDIR OUT [--probe]  write the spec (+ OUT_diff_vs_R1prime.txt), asserting the diff
       --probe: the SHORT GPU PROBE spec (not R1''): additionally max_steps PROBE_STEPS, save_theta_at [], tail_avg_steps [] (and tr_mu_fac / tr_backtrack if R1PP_MU_FAC / R1PP_BACKTRACK are set)
       r1pp_spec.py check SPEC            re-assert the diff of an existing spec (exit 1 if not)
       r1pp_spec.py diff  SPEC            print the diff
"""
import json, sys, os, hashlib

REF = '/project/theorie/a/A.Otaifi/runs/j1j2/r1prime_fit/pdb/spec_r1prime.json'          # R1''s spec as run (Paderborn H100 4255548)
REF_SHA = 'bf4e9b50adafbec06f5eff2548fde7b43b86bfabab34a8fea4cfb2c53f3728c6'
REF_POOLFIT = '/project/theorie/a/A.Otaifi/runs/j1j2/r1prime_fit/pdb/round_1/pool_fit.json' # its spec as the job read it (must equal REF)
TR_TAU = 0.5; TR_LOGBOUND = True; TR_BACKTRACK = 2
SIMPLE_POOLFIT = '6c525714a7e0b282d62c95c1f41d0477bad6fdd9d009249d9dc4ee4097902afa'          # R1' pool_fit.py (simple/)
UNCHANGED_CODE = {'cx_lib.py': 'f320a0954d53c6155cc462d33b91602de7478a5e0cfdc2ee74d5a125cf281a45', 'rbmpp_lib.py': '97eade567b035835ba6d74d4b5f21a11612cdf264769152ee3d1533f812d82fb'}
B2_PIN = '018cf955b4c406e62a0f6defc9b2954b13bc23068b2d3bd36cab710fdee81ae8'                   # b2_prep.py: unchanged in trustr/
ALLOWED = {'tr_tau', 'tr_logbound', 'tr_backtrack', 'code_sha256'}
PROBE_STEPS = 60
PROBE_ALLOWED = ALLOWED | {'max_steps', 'save_theta_at', 'tail_avg_steps', 'tr_mu_fac'}
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


def ref():
    assert sha(REF) == REF_SHA, "R1' spec file changed"
    r = json.load(open(REF)); pf = json.load(open(REF_POOLFIT))['spec']
    assert r == pf, "R1' spec file differs from the spec in R1''s pool_fit.json"
    return r


def build(code_dir, probe=False):
    sp = json.loads(json.dumps(ref()))
    sp['tr_tau'] = TR_TAU; sp['tr_logbound'] = TR_LOGBOUND; sp['tr_backtrack'] = TR_BACKTRACK
    if probe:
        sp.update(max_steps=PROBE_STEPS, save_theta_at=[], tail_avg_steps=[])
        if os.environ.get('R1PP_MU_FAC'): sp['tr_mu_fac'] = float(os.environ['R1PP_MU_FAC'])
        if os.environ.get('R1PP_BACKTRACK'): sp['tr_backtrack'] = int(os.environ['R1PP_BACKTRACK'])
    sp['code_sha256'] = {f: sha(os.path.join(code_dir, f)) for f in ('pool_fit.py', 'cx_lib.py', 'rbmpp_lib.py')}
    assert sha(os.path.join(code_dir, 'b2_prep.py')) == B2_PIN == sp['b2_code_sha256'], 'b2_prep.py of the trustr copy differs from R1''s'
    return sp


def diff(sp):
    r = ref(); out = []
    for k in sorted(set(r) | set(sp)):
        a, b = r.get(k, '<absent>'), sp.get(k, '<absent>')
        if a != b: out.append(f"{k}: R1' {json.dumps(a)} -> R1'' {json.dumps(b)}")
    return out


def check(sp, probe=False):
    r = ref()
    bad = [k for k in set(r) | set(sp) if r.get(k, '<absent>') != sp.get(k, '<absent>') and k not in (PROBE_ALLOWED if probe else ALLOWED)]
    if probe: assert sp['max_steps'] == PROBE_STEPS
    assert not bad, f"keys differ from R1' outside the registered set: {sorted(bad)}"
    assert sp['tr_tau'] == TR_TAU and 'tr_tau' not in r and sp['tr_logbound'] is True
    if not probe: assert sp['tr_backtrack'] == TR_BACKTRACK
    for f, h in UNCHANGED_CODE.items(): assert sp['code_sha256'][f] == h == r['code_sha256'][f], f
    assert r['code_sha256']['pool_fit.py'] == SIMPLE_POOLFIT and sp['code_sha256']['pool_fit.py'] != SIMPLE_POOLFIT
    assert not any(k.startswith('tr_') and k not in (('tr_tau', 'tr_logbound', 'tr_backtrack', 'tr_mu_fac') if probe else ('tr_tau', 'tr_logbound', 'tr_backtrack')) for k in sp), 'test-only tr_* keys in a production spec'
    return diff(sp)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        cd, out = sys.argv[2:4]; pr = '--probe' in sys.argv; sp = build(cd, pr); d = check(sp, pr)
        json.dump(sp, open(out, 'w'), indent=1); open(os.path.splitext(out)[0] + "_diff_vs_R1prime.txt", 'w').write('\n'.join(d) + '\n')
        print(f"spec {out}: {len(d)} keys differ from R1' (registered: tr_tau, tr_logbound, tr_backtrack, code_sha256)"); print('\n'.join(d))
    elif cmd == 'check':
        sp = json.load(open(sys.argv[2])); d = check(sp, sp['max_steps'] == PROBE_STEPS); print('\n'.join(d)); print('DIFF OK' + (' (PROBE spec)' if sp['max_steps'] == PROBE_STEPS else ''))
    elif cmd == 'diff': print('\n'.join(diff(json.load(open(sys.argv[2])))))
