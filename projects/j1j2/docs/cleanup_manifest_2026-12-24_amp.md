# Cleanup manifest, amp-lead, 2026-12-24 (j1j2 /scratch, quota request)

Nothing is deleted before the FN-lead releases it. Both items are newer than 14 days (the skill's rule), so they go only with the FN-lead's explicit release, given the quota pressure and the regeneration cost below.

| path | GB | confidence | rule | regeneration | citation / job check |
|---|---|---|---|---|---|
| /scratch/a/A.Otaifi/exact_tables_6x6/T_blk_000..081.npy, Y_blk_000..081.npy (164 files) | 166 (154 GiB) | Medium (age 3 d) | intermediate tables; every reader has finished: et6d (item D), et6e (sixd_classes, E_cls), rs_k1b_prep (k1b_prep gate PASS, k1b gate PASS) | T: item-B pass, at most ~320 core-h (bench projection, includes the Gram part not needed); Y: 13 core-h (sixd_bench) | no j1j2 job running; live code (il_cand6*, rs_k1*) reads only G.npz, ids.npz, D_gram.npy, which are kept |
| /scratch/a/A.Otaifi/symK_6x6_data | 44 | Medium | T x flip basis of 6x6; results in runs/j1j2/symK_6x6/*.json | ~1 core-h build + 26 core-h per network (CLEANUP_ACTIONS row 2026-12-10) | read by the live 6x6 imitation code (il_cand6A ran 12-23); goes only if the FN-lead has no 6x6 piece work planned soon |

Kept in exact_tables_6x6 (about 22 GB): E_cls/E_clsB (FN-lead keep, theory item 122), G.npz, ids.npz, D_gram.npy, GB.npy, B_ckpt.npy, rk.npy, B_tangent_overlaps.npz (small; used by live code or needed to redo item-B shares).

## consol_6x6 scratch trees (scan docs/cleanup_scan_2026-12-24_*.tsv; 98 GiB scanned; all >14 d old, no live job)
Citation check = grep of code, launchers and records in projects/j1j2 and runs/j1j2, excluding delta_today, digests and the run's own folder. Cost = sacct CPUTimeRAW of the run's JOB_IDS.

| path (/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/...) | GB | confidence | rule | regeneration | citations |
|---|---|---|---|---|---|
| cycle6c2s2_store | 5.16 | High | finished, ANALYSIS.md saved, no citation | 50 core-h | 0 |
| c6k_m1_s0 | 0.94 | High | same | 7 core-h | 0 |
| c6k_m1_s1 | 0.94 | High | same | 7 core-h | 0 |
| c6k_xn_check | 0.71 | High | same | 1 core-h | 0 |
| c6_sh | 0.82 | High | same; cited only by its own launchers | 6 core-h | self only |
| c6k_all_s0 | 2.00 | Medium | cited only by the launcher of finished sibling c6k_m1_s1 | 27 core-h | 1 (launcher) |
| c6k_all_s1 | 2.94 | Medium | same | 30 core-h | 1 (launcher) |

Total High + Medium: 13.5 GB. Deletion in the next turn (skill: not in the manifest's turn).
Kept (Low): j1j2_runs/consol_6x6/c6_kinkflip 22.5 GB and ansatz_runs c6_kinkflip (cited in STORAGE_PROBLEM.md, TRIED_IDEAS.md, kf_tables.py, marshall_loop6.py); cycle6_store, c6_c2, c6_tol2, c6_tol, cycle6c2_store, gammascan, c6_carry (cited by code or records); c6_trunc, cycle2_samp (regeneration cost unsourced); every folder the scan found cited in PLAN, PLAN_sign or a report.
