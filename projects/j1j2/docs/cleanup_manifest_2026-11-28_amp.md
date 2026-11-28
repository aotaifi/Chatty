# Cleanup manifest, amplitude lead's consol_6x6 runs (2026-11-28)
Scan: docs/cleanup_scan_2026-11-28_amp.tsv, from tools/cleanup_scan.py with roots /scratch/a/A.Otaifi/ansatz_runs/consol_6x6 and /project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6.
Footprint: about 55 GB and 2,382 files on /scratch; 1,591 files on /project. The largest directory is ref2hop, at 18.2 GB.
High rows: none. Medium rows: none. Every directory's newest file is at most 2.3 days old. Each one is cited in PLAN, PLAN_sign or STORAGE_PROBLEM, feeds arm C2 (cycle6_store, cycle6f_store, c6_c2), or is a single copy of a graded table.
Older than 7 days: ref2hop/{B,known,A,B4,ref_parts,Rs,K,S}, about 2.6 GB together.
  - ref_parts/l_part.npy is a default input path in nn_fit_jax.py, so it is kept.
  - The rest are the exact-round tables of the 11-2x copy studies cited in STORAGE_PROBLEM. They are Low: the PI decides.
Tar packing: no candidate. The file counts are small (about 4k in total) and would not move the /project file quota.
Deleted: nothing.
