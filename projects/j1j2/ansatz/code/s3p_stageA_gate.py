import sys, json, numpy as np
d = sys.argv[1]; a = json.load(open(f'{d}/stageA_00100.json')); b = json.load(open(f'{d}/stageA_01000.json'))
ref = json.load(open('/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/consts/B0/out/stage_A.json'))
dw = abs(complex(*a['w']) - complex(*ref['w'])); ok = dw < 1e-3 and abs(complex(*b['w'])) > 0.999 and np.isfinite(b['Ec'])
print('w(00100)', a['w'], 'ref', ref['w'], '|diff|', dw); print('w(01000)', b['w'], 'b1', b['b1'], 'im_weight', b['im_weight'])
print('S3P_STAGEA_GATE', 'PASS' if ok else 'FAIL')
