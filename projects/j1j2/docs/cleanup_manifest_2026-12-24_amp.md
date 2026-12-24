# Cleanup manifest, amp-lead, 2026-12-24 (j1j2 /scratch, quota request)

Nothing is deleted before the FN-lead releases it. Both items are newer than 14 days (the skill's rule), so they go only with the FN-lead's explicit release, given the quota pressure and the regeneration cost below.

| path | GB | confidence | rule | regeneration | citation / job check |
|---|---|---|---|---|---|
| /scratch/a/A.Otaifi/exact_tables_6x6/T_blk_000..081.npy, Y_blk_000..081.npy (164 files) | 166 (154 GiB) | Medium (age 3 d) | intermediate tables; every reader has finished: et6d (item D), et6e (sixd_classes, E_cls), rs_k1b_prep (k1b_prep gate PASS, k1b gate PASS) | T: item-B pass, at most ~320 core-h (bench projection, includes the Gram part not needed); Y: 13 core-h (sixd_bench) | no j1j2 job running; live code (il_cand6*, rs_k1*) reads only G.npz, ids.npz, D_gram.npy, which are kept |
| /scratch/a/A.Otaifi/symK_6x6_data | 44 | Medium | T x flip basis of 6x6; results in runs/j1j2/symK_6x6/*.json | ~1 core-h build + 26 core-h per network (CLEANUP_ACTIONS row 2026-12-10) | read by the live 6x6 imitation code (il_cand6A ran 12-23); goes only if the FN-lead has no 6x6 piece work planned soon |

Kept in exact_tables_6x6 (about 22 GB): E_cls/E_clsB (FN-lead keep, theory item 122), G.npz, ids.npz, D_gram.npy, GB.npy, B_ckpt.npy, rk.npy, B_tangent_overlaps.npz (small; used by live code or needed to redo item-B shares).
