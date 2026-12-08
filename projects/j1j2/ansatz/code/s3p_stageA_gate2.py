import sys, json, numpy as np
a = json.load(open(sys.argv[1])); ref = json.load(open('/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/consts/B0/out/stage_A.json'))
wa, wr = complex(*a['w']), complex(*ref['w']); dw = min(abs(wa - wr), abs(wa + wr))
print('w(00100)', a['w'], 'ref', ref['w'], '|diff| up to sign', dw, 'Ec', a['Ec'], 'ref Ec', ref.get('Ec'))
print('S3P_STAGEA_KNOWN_GATE', 'PASS' if dw < 1e-3 else 'FAIL (w of params_01000 in stageA/out/stageA_01000.json is then not trusted)')
