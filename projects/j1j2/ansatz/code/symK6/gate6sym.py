"""gate6sym.py RUNDIR: gate of runs/j1j2/symK_6x6.  Known cases (exact GS, P(GS)=GS, broken signs/characters), P psi_simple = psi_full/4,
P psi against the stored tables (rbmpp_6x6/runs/table_*.json).  Prints one verdict line; PASS needs every present check to hold, PARTIAL if a network is missing."""
import sys, os, json
R = sys.argv[1]; TB = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/results/rbmpp_6x6/runs'
fails = []; notes = []
def chk(name, ok, val): (notes if ok else fails).append(f'{name}={val}')
kp = f'{R}/symK_known.json'
if not os.path.exists(kp): print('SYMK6 GATE PARTIAL: known missing'); sys.exit(0)
k = json.load(open(kp))
chk('E_GS', abs(k['E_GS_dE_site']) < 1e-9, k['E_GS_dE_site'])
chk('P_GS_maxdiff', k['P_A1_GS_maxdiff'] < 1e-10, k['P_A1_GS_maxdiff'])
chk('E_PGS_minus_E_GS', abs(k['E_P_A1_GS_minus_E_GS']) < 1e-10, k['E_P_A1_GS_minus_E_GS'])
chk('B1_weight_GS_zero', k['weight_B1_GS'] < 1e-20 and k['weight_A2_GS'] < 1e-20, (k['weight_B1_GS'], k['weight_A2_GS']))
chk('FN_exactGS', abs(k['E_FN_of_exact_GS_dE_site']) < 1e-8, k['E_FN_of_exact_GS_dE_site'])
chk('broken_signs_raise_FN', k['E_FN_broken_signs_dE_site'] > 1e-6, k['E_FN_broken_signs_dE_site'])
missing = []; lines = []
for tag in ('A', 'PP', 'B2'):
    p = f'{R}/symK_{tag}.json'
    if not os.path.exists(p) or 'E_FN_psi_dE_site' not in open(p).read(): missing.append(tag); continue
    d = json.load(open(p)); t = json.load(open(f'{TB}/table_{tag}.json'))
    chk(f'{tag}.Ppsi=full/4', d['known_Ppsi_eq_full_over4']['ratio_relspread'] < 1e-9, d['known_Ppsi_eq_full_over4']['ratio_relspread'])
    chk(f'{tag}.E_Ppsi_vs_table', abs(d['E_var_Ppsi_dE_site'] - t['E_complex']) < 2e-9, (d['E_var_Ppsi_dE_site'], t['E_complex']))
    chk(f'{tag}.B1_B2_weight_zero_by_construction', d['characters']['B1']['weight'] < 1e-20 and d['characters']['B2']['weight'] < 1e-20, (d['characters']['B1']['weight'], d['characters']['B2']['weight']))
    chk(f'{tag}.FN_converged', d['FN_psi_info']['res'] < 1e-6, d['FN_psi_info']['res'])
    if 'E_FN_Ppsi_dE_site_thisspace' in d:
        chk(f'{tag}.FN_Ppsi_vs_table', abs(d['E_FN_Ppsi_dE_site_thisspace'] - t['guide']['dE_FN_site']) < 2e-8, (d['E_FN_Ppsi_dE_site_thisspace'], t['guide']['dE_FN_site']))
    EFNp = d.get('E_FN_Ppsi_dE_site_thisspace', t['guide']['dE_FN_site'])
    vg = d['E_var_psi_dE_site'] - d['E_var_Ppsi_dE_site']; fg = d['E_FN_psi_dE_site'] - EFNp
    lines.append(f"{tag}: Evar psi {d['E_var_psi_dE_site']:.4e} Ppsi {d['E_var_Ppsi_dE_site']:.4e} gain {vg:.3e}; EFN psi {d['E_FN_psi_dE_site']:.4e} Ppsi {EFNp:.4e} gain {fg:.3e}; ratio {fg / vg:.3f}; w_sym {d['w_sym']:.6f}")
v = 'FAIL' if fails else ('PARTIAL' if missing else 'PASS')
print(f"SYMK6 GATE {v}: " + ('failed ' + '; '.join(fails) + ' | ' if fails else '') + (f'missing {missing} | ' if missing else '') + ' || '.join(lines))
