# Cleanup manifest B, Low rows on the amp lead's and sign angle's verdicts (2026-12-01). NOT RUN: waiting for the PI's go in the cleanup session.
Verdicts: amp lead (message 2026-12-01, "grep the full path in ansatz/code first; any live hit = KEEP") and sign angle (message 2026-12-01).
Applied by scripts/cleanup_verdict_list.py: files >= 7 d old, no code hit on the file's full path, its own directory or its distinctive basename.
List: docs/cleanup_paths_2026-12-01b.tsv (567 files). Script: docs/cleanup_run_2026-12-01b.sh (same checks as the first script; Chatty/runs added).
Not in the list because a record or code reads it, or the owner said KEEP: all of pfaffian_8x8_r1 and pfaffian_8x8build, stall6, a40slice venv, compress6/runs/refresh_17409419/s2.npy, sign_strong table.npz/g5/s0w/vardec, sign_bad, r1prime_*, sign_scale/r8 and r8iw (except labels), sign_s2/data, consol_6x6 cycle1/cycle2_ssign/signcopy/signdepth/ref2hop NNx x1fit, and consol_6x6 flipcurve*/cycle3_gate smoke (sign angle: deletable from 12-05).
| id | what | files | GB | fs | regeneration (source) |
|---|---|---|---|---|---|
| 1 | scratch pfaffian_* round tables (6x6 and B10 rounds closed; not pfaffian_8x8_*) | 110 | 14.55 | /scratch | refit 1.3 H100-h to 6 A40-h each (PLAN_pfaffian l.768); numbers kept in readout/result json and S24 |
| 2 | scratch c2_t0b_6x6/tables nb_J1, nb_J2 | 5 | 7.34 | /scratch | ED/table rebuild by c2_t0b_6x6.py (hours CPU, 17463609); no theta2 calibration planned (amp lead) |
| 3 | scratch consol_6x6 ref2hop {W,NNd7,NNz,R,R5}, round2/moments bulk | 73 | 10.26 | /scratch | closed locality and moments studies; json kept |
| 5 | project Chatty/runs/archive/chatty_signlearn bulk (>= 20 MB) | 107 | 6.99 | /project | June sign-learning route, closed |
| 7 | project Chatty/runs/compress6 (not s2.npy), signs8, rbmpp6 bulk | 15+78+4 | 1.88+1.55+0.54 | /project | closed old runs |
| 7 | scratch paired_fn, rangelimit_6x6, arch_* bulk | 67 | 7.07 | /scratch | closed tests, json kept |
| S1 | project sign_strong s0/r chunk_*.npz | 80 | 2.92 | /project | label draws of the closed sign-copy route; table.npz stays |
| S4 | scratch sign_scale val6/r8iw labels/m6, sign_deep/data, sign_s2b logits | 28 | 1.67 | /scratch | closed sign tests, json verdicts kept |
Total: about 38.1 GB on /scratch (265 files) and 13.9 GB on /project (284 files).

## Outcome (PI said "go" 2026-12-01; script run 14:02:58-14:03:07)
549 files deleted (18 listed files were already gone: they were deleted by the first script); 0 listed paths remain. Each path is in delta_today.md and docs/cleanup_deleted_2026-12-01b.txt.
| | before | after | freed (quotatool) |
|---|---|---|---|
| /scratch space | 939.7 Gi | 905.6 Gi | 34.1 Gi |
| /project/theorie space | 402.4 Gi | 390.8 Gi | 11.6 Gi |
| /project/theorie files | 474,020 | 473,851 | 169 |
Quotas are user-wide; another session's writes inside the 9 s window can shift the project number by about 1 Gi (expected from the list: 12.9 Gi). /project files are now under the 475,000 soft limit (473,851).
