# Cleanup manifest, amplitude lead's run data (angle lead, 2026-12-01)
PI request: "look into your 70+ GB in runs are they all needed ? or can we dlete some we ar filling project and scdarathc".
Baseline (quotatool 12:00): /scratch 944.8 Gi (soft 972.8), /project/theorie 416.9 Gi and 475,615 files (soft 475,000).
Method: scripts/cleanup_classify.py (every file >= 20 MB, >= 7 d by `stat`, against the records and launchers); lists in
docs/cleanup_paths_2026-12-01.tsv; deletion by docs/cleanup_run_2026-12-01.sh (rm -f of listed files only).
Result: the 70+ GB is mostly needed or too young. Of ~188 GB of bulk files in these trees, 91 GB is under 7 days old (consol_6x6, speed,
r8x8_stage1) or feeds running jobs; 65 GB is cited by a record or read by a launcher; the rest is the table below plus Low.
Running jobs checked (squeue, scontrol WorkDir): r8s1 18339619/20/21 and s1pp_fit run in runs/j1j2/r8x8_stage1; s1pp_fit 18330712 local; none uses a row below.

## PI decides (Low): bulk that is cited or read, 7 d or older; sizes measured, 2026-12-01
| what | GB | fact that settles it |
|---|---|---|
| scratch ansatz_runs/pfaffian_* round tables (la_table, fJ, pools; 162 files, ~25 dirs) | 21.5 | results are in readout/result json cited by PLAN_pfaffian; a refit costs 1.3 H100-h (R1b, PLAN_pfaffian l.768) to 6 A40-h each. Is the pfaffian line closed? I would keep the json and delete the tables. |
| scratch c2_t0b_6x6/tables (nb_J1, nb_J2) | 6.7 | read by ansatz/code/test_theta2_calib.py and PLAN_ansatz l.442 (Krylov expm); delete if no theta2 calibration is planned |
| scratch consol_6x6 tables older than 7 d (ref2hop, round2) | 18.4 | live campaign, cited in STORAGE_PROBLEM; the amp lead decides |
| project Chatty/runs/stall6/csr | 8.3 | read by r1/r3/lswo launchers; regenerates from ED, hours |
| project Chatty/runs/archive (2.4k files) | 7.0 | 10 citations; pack into one tar (also relieves the file quota) |
| project Chatty/runs/a40slice/venv_jax_0.8.2 | 4.5 | used by A40-slice jobs (cluster/A40_SLICES_HOWTO.md); keep unless slices are retired |
| project runs/j1j2/sign_strong | 3.0 | cited in PLAN_sign; the sign lead decides |
| scratch sign_*/arch_*/paired_fn/rangelimit_6x6 other tables | ~10 | each dir cited in PLAN files at run level; tables regenerate in minutes to hours |
| project Chatty/runs/compress6, signs8, rbmpp6, _packed/ed6x6 tar | 2.3 + 1.6 + 0.8 + 0.7 | cited in READMEs; _packed is the only copy of the ED tables and of ls_env |

## High and Medium rows (deleted by the script; bulk only, every json/log/README/script stays)
| id | path (under /scratch/a/A.Otaifi/ansatz_runs unless marked P: = /project/theorie/a/A.Otaifi/runs/j1j2) | files | GB | conf | rule | regeneration (source) | citation / job check |
|---|---|---|---|---|---|---|---|
| G1 | sign_r0/env/ed6x6/ls_env (python env copy for run r0; r0_result.json kept) | 13,916 | 1.05 | High | duplicate, 58.6 d | untar Chatty/runs/_packed/ed6x6.tar.zst (holds 9,589 ls_env files, verified with tar tf): seconds, 0 core-h | no record cites sign_r0/env; sbatch of closed run r0 only; no job |
| G2 | pfaffian_c/{dry_cplx,dry_real,fake_c,fake_r}/la_table.npy etc. | 5 | 0.51 | High | dry/fake runs of the 10-27 mechanism test, 34.5 d | CPU dry run, 411 s fit (pfaffian_r3c/cpu_check/new.log, same loop code): < 0.2 core-h | none cite these dirs; mech json kept |
| G3 | pfaffian_r1/cpu/dry/round_1/la_table.npy | 1 | 0.13 | High | dry run, 33 d | as G2 | none |
| G4 | sign_b2p1/cache_{sG_B5,sG_B6,sP_B6}.npz | 3 | 0.76 | High | cache rebuilt by the script's prep tag, 25.8 d | b2p1.py l.44-51; job 17762772: 3 min x 4 CPU = 0.2 core-h (sacct) | none; the a*/b* json/log kept |
| G5 | b10_6x6/tests/cache/*.npy (hash-named test caches) | 6 | 0.76 | Medium | cache of closed test, 13.6 d (< 14 d) | rerun test_a: 5445 s wall on th-ws (test_a.log) | none cite tests/cache of b10; test json kept |
| G6 | rangelimit_6x6: features/first_attempt/feat.npy, roundmap_broken/lA_next_broken.npy, moving/failed_attempt1/*, moving/check_broken/* | 6 | 1.14 | Medium | failed/deliberately broken attempt, 12-13.6 d; the fixed run's moving.json, p_*.npy, lA_1.npy stay | 1118-2157 s wall each (log.txt, log--broken.txt) | PLAN names rangelimit_6x6/moving as a side check; only the failed/broken sub-dirs are listed, not the cited ones |
| G7 | pfaffian_r3c/cpu_check/{old,new,old_v1,new_v1}/round_1/la_table.npy; pfaffian_m5pp/cpu_check/out/etable/la_start_sigma*.npy | 8 | 1.00 | Medium | old-vs-new code check and gate, passed, 26-31 d | r3c: 411 s fit; m5pp: jobs 17741260/17742905/17742906 = 16.6+7.7+6.8 min x 8 CPU = 2.7 core-h (sacct) | none; spec_*.json, gate_*.txt kept |
| G8 | P:r1prime_fit/diag_ho/gn/chk1/c_Aex.npy, c_Abd.npy | 2 | 2.70 | Medium | normal-equation arrays of check (i); result c_check1.json, c_gn.json, ANALYSIS.md kept (pass, rel dev 1.54e-10); 15.9 d | job 17998380: 1:27 h x 4 CPU = 5.8 core-h (sacct) | PLAN_pfaffian l.2665 cites the json, not the arrays; no job |
| G9 | P:sign_bad/r1/data/chunk_*.npz (80 label draws of the closed sign-copy route) | 80 | 2.69 | Medium | sign lead's own Medium row (cleanup_manifest_sign_2026-11-28.md): copy route closed 11-27; fit/, table.npz, ANALYSIS kept; 21 d | job 17875220: 1:33 h x 8 CPU = 12.4 core-h (sacct) | PLAN_sign l.1572 cites the run, not the chunks; no job |
Totals before deletion (from the path list): High 2.44 GB, Medium 8.29 GB; /scratch about 5.3 GB and 13.9k files, /project 5.4 GB and 82 files.

## Not touched, and why
- Not j1j2 (seen, left alone): scratch tmp/w and tmp/lowlevel (ruby), runs/ and moved_from_project_20261115 (ParaToric), sign_problem*.
- Chatty/sign_prob python environments (25.7k files, 3.6 GB): FN-lead's 11-28 Medium row, not the amplitude lead's; deleting them is the largest single relief for the /project file quota.
- The 11-28 scan labelled tmp/w and tmp/lowlevel as j1j2; they are ruby data.

## Outcome (script run 2026-12-01 12:35-12:37; 14,027 files deleted, 0 of the listed paths remain)
| | before | after | freed (quotatool) | expected from the list |
|---|---|---|---|---|
| /scratch space | 944.5 Gi | 939.6 Gi | 4.9 Gi | 5.3 GB = 4.96 Gi |
| /scratch files | 1,562,120 | 1,547,259 | 14,861 | 13,945 |
| /project/theorie space | 398.3 Gi | 393.3 Gi | 5.0 Gi | 5.4 GB = 5.02 Gi |
| /project/theorie files | 475,651 | 475,571 | 80 | 82 (plus 2 README_DELETED stubs) |
Readings taken immediately before and after the run; the quotas are user-wide, so other sessions' writes sit inside them. The match with the list (within 0.1 Gi) shows none was large here.
/project files are still above the 475,000 soft limit (475,571). The amplitude lead's trees cannot fix that: the file-heavy rows are Chatty/sign_prob python environments (25.7k files, FN-lead's 11-28 Medium row) and Chatty/runs/a40slice (15k files, in use).
Each emptied group has README_DELETED_20261201.txt in its root (G1 in sign_r0/env/ed6x6/). Per-file list: docs/cleanup_deleted_2026-12-01.txt; delta_today.md has one line per deleted path, and one line for G1's 13.9k files.
