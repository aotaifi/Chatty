# j1j2 cleanup manifest 2026-12-09 (amp lead, cleanup skill; scan docs/cleanup_scan_2026-12-09.tsv)

Scope: /project/theorie/a/A.Otaifi/runs/j1j2 (29 G). /project at 629 G of 1 T, 540k of 900k files (lfs quota, 12-09 18:xx).
Result: NO High or Medium rows. The rubric never deletes anything with a file younger than 14 days; every j1j2 run dir but one is younger.

| path | GB | newest file (d) | cites (real) | confidence | rule |
|---|---|---|---|---|---|
| consol_6x6 | 9.27 | 1.6 | 4 (PLAN, PLAN_sign) | keep | < 14 d, cited |
| speed | 8.50 | 8.4 | 16 (PLAN, PLAN_pfaffian) | keep | < 14 d, cited; recheck after 12-15 |
| r8x8_stage1 | 4.07 | 7.2 | 3 | keep | < 14 d |
| r8x8_s3_known3 | 2.14 | 1.7 | 0 | keep | < 14 d; candidate after 12-21 if still uncited |
| r8x8_poor, pp8_pure | 1.6, 0.5 | 0 | live | keep | running work |
| r1prime_fit, sign_bad | 0.65, 0.53 | 8.2 | 1, 5 | keep | < 14 d |
| r1prime_prediction | 0.40 | 13.3 | 1 (PLAN_pfaffian) | Low | cited |
| pfaffian_8x8_s306 | 0.63 | 25 | 1 (PLAN_pfaffian) | Low | cited |

PI decides (Low): pfaffian_8x8_s306 (0.63 G) and r1prime_prediction (0.40 G), both cited only by PLAN_pfaffian.md (closed Pfaffian angle); settled if that angle's deciding numbers are already in PLAN.md/TRIED_IDEAS.md. Gain at most 1 G.
No script run: nothing to delete.
