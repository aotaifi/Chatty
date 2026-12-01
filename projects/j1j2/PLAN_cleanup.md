# PLAN_cleanup (angle lead, 2026-12-01): amplitude lead's run data, what can go
Owner: angle session started by the project lead (brief: local_15c8f868). Project PLAN.md is not edited here.

## Spec (PI, verbatim, 2026-12-01)
"look into your 70+ GB in runs are they all needed ? or can we dlete some we ar filling project and scdarathc"
Done-test: a cleanup-skill manifest exists for the amplitude lead's areas; High and Medium rows deleted by this lead through the
script; Low rows sent to the PI as one short list with sizes; every deleted path in delta_today.md; GB freed measured with
quotatool before and after.
Budget: one day, no compute jobs. Areas: /project/theorie/a/A.Otaifi/runs/j1j2, /project/theorie/a/A.Otaifi/Chatty/runs (old chatty_* dirs),
j1j2 trees under /scratch/a/A.Otaifi (ansatz_runs, astra, tmp bits, rbmpp8, rbmppL, r1p_clip, r1pp_tests, sign_flip, r8x8_k_theorie).
Not j1j2 (seen and left): scratch tmp/w and tmp/lowlevel (ruby), runs/, moved_from_project_20261115 (ParaToric), sign_problem*.

## Baseline (quotatool, 2026-12-01 ~12:00)
/scratch 944.8 Gi (soft 972.8, hard 1.0 Ti); /project/theorie 416.9 Gi (soft 475) and 475,615 files (soft 475,000, over).

## Protected (never listed)
Running: s1pp_fit 18330712; Paderborn 4513974 (K rerun), 4519059 (S1_PP fit backup); local r8s1 jobs 18339619/20/21 (workdir r8x8_stage1).
Whole trees: runs/j1j2/r8x8_stage1, runs/j1j2/consol_6x6, runs/j1j2/speed (all under 7 d or live).
Reused pools/targets: pfaffian_8x8_r1/pool_x/prod, S1 and S1_PP pools.

## Method
scripts/cleanup_classify.py: every file >= 20 MB and >= 7 d old under the three roots; protected when a record or script
cites a path covering the file (depth >= 2 below the run root) or its distinctive basename; otherwise 'free', then judged by hand.

## Status
DONE 2026-12-01 12:37: manifest docs/cleanup_manifest_2026-12-01_amp_cleanup.md; script run on the High and Medium rows; freed (quotatool): /scratch 4.9 Gi + 14.9k files, /project 5.0 Gi + 80 files; 14,027 files deleted, listed in docs/cleanup_deleted_2026-12-01.txt and delta_today.md.
Low rows: amp lead and sign angle gave per-row verdicts; PI said 'go' 14:02; second script (docs/cleanup_run_2026-12-01b.sh) deleted 549 files: /scratch -34.1 Gi, /project -11.6 Gi (manifest docs/cleanup_manifest_2026-12-01b_lead_verdicts.md). Remaining KEEP rows are the owners' (pfaffian_8x8_*, stall6, a40slice venv, sign_bad, r1prime_*); consol_6x6 flipcurve*/cycle3_gate smoke deletable from 2026-12-05 (sign angle). Closed rows (dead ends, measured result and path): G1-G9 in the manifest; regeneration costs there.

## Cockpit
- STATUS (done, medium): About 52 GB of closed-route data is deleted on the leads' verdicts (34 Gi on scratch, 17 Gi on project over both rounds); the rest is still read by code.
- NEXT (open, low): After 2026-12-05 delete the sign angle's flipcurve and cycle3_gate smoke arms in consol_6x6.
