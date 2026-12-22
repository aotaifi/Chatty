# ANALYSIS_BRIEF (IMITATION LOOP 6x6, parts (i) known cases and (ii) one-step check; one CPU job; wake none)
Question (FN-lead via amp lead, docs/designs/2026-12-22_imitation_loop_6x6.md and its REVISION): (i) KNOWN 1 perfect storing psi_(k+1)=phi_k over 5 rounds: E_var(k+1) <= E_FN(k) <= E_var(k); KNOWN 2 refit gradient = Cov(O, phi/psi) (gradient of |t-psi_hat|^2 is -2 c) by central finite difference (rel err < 1e-6) at the stored state s2 = rpT1_pp_17163493;
(ii) ARM F round 1 from s2, target t = s*phi_0 fixed, two Gauss-Newton iterations (ridge 1e-5 of the largest S eigenvalue, S180 main line): record E_var, E_FN, overlap, |Cov| after iteration 1 and 2; key number = E_FN(it2) - E_FN(it1) over the start's FN error (4.7738e-5/site).
Files: results.json (keys start, known1, pass0, known2, it1, it2, gate), il_drive6.stdout, il_pass_*.stdout; scratch /scratch/a/A.Otaifi/imitation6_data (~10 GB: f/psi/phi of it1, it2; merged pass moments 13 MB each).
Code: projects/j1j2/ansatz/code/imitation6 (ilib.py, il_pass.py, il_drive6.py, gate_il6.py); 4x4 control of the library (pass vs finite differences 4e-9) in scratchpad t4.py.
GATE: python3 /project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/imitation6/gate_il6.py /project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6
WALLTIME: 12:00:00
STORAGE: 12 GB, 40 files
RESUME: planned
Size: tables ~7 core-h x 8 (4 FD + 2 steps), FN solves ~2 x 7, 3 lean passes ~25-35 each, known1 5 solves ~10; est 250-330 core-h at 64 cores, ~5 h against 12 h.
NEXT: PASS -> report known cases, FD, it1/it2 numbers, gate; FAIL known1 (violation) -> stop and report; FAIL elsewhere -> resume only for node/time causes. No arm F/H/T/broken loop is run (FN-lead hold).
