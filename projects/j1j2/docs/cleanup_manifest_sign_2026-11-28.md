# Sign-angle cleanup manifest, 2026-11-28 (sign lead; input for FN_lead; NOTHING DELETED)

Scope: the sign angle's own dirs only: runs/j1j2/sign_bad/**, runs/j1j2/consol_6x6/{cycle3_gate,xpsi0,cycle5_r1,decade_split,rounds_split,selfcons_b},
/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/{flipcurve24,signcopy,selfcons_b,rounds_split}. Total about 3.3 GB and 1.9k files on /project, plus 0.68 GB and 72 files on /scratch.
No sign-angle job is running or queued (squeue 2026-11-28).

| path | GB | files | age | confidence | rule | regen | citation |
|---|---|---|---|---|---|---|---|
| runs/j1j2/sign_bad/r1/data/chunk_*.npz | 2.51 | 80 | 17 d | Medium | round-1 label draws of a closed route (sign copy closed 11-27); the results (fit/, table.npz, ANALYSIS) are kept | 1.55 A40-h (job 17875220) | PLAN_sign l.1572 cites the run, not the chunks |

Everything else is Low/keep: under 14 days old, cited in PLAN_sign/STORAGE_PROBLEM, or small (<0.2 GB per dir).
Tar candidates (finished, many small files): sign_bad/branched (318 files), sign_bad/tgrow (159), r4cf_soft (119); together ~600 files, 25 MB. Pack them only once their questions are closed in PLAN_sign (all are).
