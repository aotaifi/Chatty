# j1j2 data: Paderborn (Otus) vs local, 2026-12-26

Read-only audit for the j1j2 lead (worker). Nothing was deleted, moved or copied. No Slurm jobs were run on Paderborn.
On both sides, `squeue` showed no job using these paths (Paderborn squeue for hpcalot was empty; none of the 135 local jobs had a work dir under these paths).

## Method
- File lists (relative path, apparent size) on both sides: `find -printf`. On Paderborn, one listing of
  `/scratch/hpc-prf-ppdmrg/hpcalot` (venvs excluded): 79,766 files. Locally: the named data sets, 41,733 files, 229 GiB.
- A local file was a **candidate** when a Paderborn file had the same size and the same last two path components
  (parent dir + name). Files at a data set's root were a candidate only under the data set's mapped root
  (`reachable_share` -> `rshare/out`, `ansatz_runs/consol_6x6` -> `c6c2/data`).
- Checksums: md5sum of all 4,334 Paderborn candidates (18.96 GiB, under the 20 GiB stop line, run at `nice 19 ionice -c3`
  on login4) and of the 5,156 matching local files (45.6 GiB). **Verified** means the local file has a candidate with the same md5.
  Lists and sums: worker scratchpad `.../scratchpad/pdb/` (`pdb_files.tsv`, `local_files.tsv`, `cand.tsv`, `pdb_md5.txt`, `local_md5.txt`).
- Many same-size matches turned out to be different files (fixed-shape `.npy`/`round_k` arrays). Example: in
  `ansatz_runs/consol_6x6`, 26.9 GiB matched by size but had a different md5. Size and name alone overstate the copies about 6x.
- "GPU-produced": from the data set's own launchers, JOB_IDS and briefs (gres/gpu partition/H100/A40/cuda lines vs `-p cluster|small`).
  For data-only folders, from the launchers in `runs/j1j2` and `projects/j1j2` that name the folder.
- "Read here": the number of files under `projects/j1j2` (code `.py/.sh/.sbatch` and records `.md/.txt/.json`) that contain the path.

## Table (local -> Paderborn)

| data set | local GiB (apparent) | Paderborn copy (by md5) | verified | GPU-produced | read here (code/records files) |
|---|---|---|---|---|---|
| /scratch ansatz_runs/consol_6x6 | 76.0 | partial 5.4% (4.12 GiB in `c6c2/{runs/s2fit0_4481451,runs/fit1_4481425,data}`: cycle6c2*_store, cycle6_store) | y | mostly no / unclear (2 of 141 launcher/record files name a GPU; the c6c2 parts are H100 runs 4481425/4481451) | y (62/14) |
| /scratch j1j2_runs/consol_6x6 | 34.4 | none (0.0%; 9 small files) | y | yes (13 of 30 launcher files GPU, none CPU) | y (1/5) |
| /scratch reachable_share | 27.5 | partial 14.9% (4.10 GiB = `p2`, `p1k4`, `p1k5` in `rshare/out`; 1.24 GiB same size, different content) | y | yes (3/7 GPU, 0 CPU) | y (9/9) |
| /scratch wsloop_8x8_data | 14.9 | none (0.0%) | y | mostly CPU (launchers: 4 CPU, 1 GPU) | y (23/4) |
| /scratch ampstep_6x6_data | 13.2 | none (0/14 files) | y | yes (2 GPU launchers, 0 CPU) | y (3/3) |
| /scratch fnslope_pp_data | 7.8 | none (0/25) | y | mixed (3 GPU, 7 CPU launchers) | y (25/3) |
| /scratch cand6_data | 5.1 | none (0/6) | y | no (1 CPU launcher, il_cand6A.sbatch) | y (5/0) |
| /scratch imitation6_data | 3.1 | none (0/16) | y | mixed (3 GPU, 3 CPU) | y (3/1) |
| /scratch ppsum_6x6_data | 2.9 | none (0/37) | y | no (2 CPU launchers) | y (2/0) |
| /scratch ansatz_runs/pfaffian_* (45 dirs) | 11.0 | partial 9.5% (1.04 GiB; most of it is copies of the 0.118 GiB input tables in `chatty_compress6`. Near-complete only for pfaffian_c 99.9%, r3c 99.6%, r3avg 100%, g 88%, all small) | y | yes for most (GPU launchers in 40 of 45; pfaffian_8x8build mixed 46 GPU/62 CPU; m5pp and fjaudit CPU) | y (192/12) |
|  of which pfaffian_8x8build | 3.4 | none (0.1%) | y | mixed | y |
|  of which pfaffian_l | 1.8 | none | y | yes | y |
|  of which pfaffian_8x8_r1 | 1.8 | none (1.8%) | y | yes (84 GPU / 5 CPU) | y |
| /project runs/j1j2/speed | 14.6 | none (0.0%; 1 MB of small files) | y | yes (74 GPU / 0 CPU) | y (7/4) |
| /project runs/j1j2/consol_6x6 | 9.2 | none (0.0%) | y | mostly yes (245 GPU / 66 CPU) | y (17/11) |
| /project runs/j1j2/r8x8_stage1 | 3.5 | partial 84.4% (2.96 GiB = `S1/targets`, `fit_lin_*` = Paderborn `r8x8_exp1_r2/stage1`) | y | yes (210/1) | y (44/4) |
| /project runs/j1j2/r8x8_s3_known3 | 3.0 | complete 99.8% (`mirror/` = `r8x8_exp1_r2`, the same files as in r8x8_stage1) | y | yes (9/0) | y (1/2) |
| /project runs/j1j2/r8x8_poor | 2.1 | partial 75.2% (1.44 GiB in `r8x8_poor`, 0.09 GiB in `r8x8_eta`) | y | yes (401/2) | y (42/10) |
| /project runs/j1j2/wsloop_8x8 | 1.1 | partial 11.7% (0.12 GiB in `wsloop8_r4/runs`; 0.29 GiB same size, different content) | y | yes (316/1) | y (34/11) |

Overall: 229 GiB local, of which 16.9 GiB has a checksum-verified copy on Paderborn (7.4%; this counts r8x8_exp1_r2 twice, about 3 GiB).
**No large local data set is duplicated on Paderborn.** The copies are the H100 runs pulled back (c6c2, r8x8_exp1_r2, r8x8_poor) and the input tables that were sent there.

## Paderborn j1j2 folders with no local counterpart
Bytes on Paderborn with **no local file of the same name and size** anywhere under /scratch ansatz_runs, j1j2_runs, the named
data folders and their siblings, or /project runs/j1j2. This is a lower bound for Paderborn-only data (name and size only, not checksummed).

| Paderborn folder | total GiB | without local counterpart GiB | content |
|---|---|---|---|
| chatty_compress6/data | 7.26 | 5.15 | inputs sent from here: `csr/up_{indices,codes,inc}.npy` 3.9 GiB, pools, targets, sym tables. The originals (stall6/csr, chatty_ll6) are outside the scanned trees, so they are probably still local; not checked |
| sign_prob/archive | 1.55 | 1.55 | `H_4x6_j2p5.npz` (one file) |
| chatty_compress6/runs | 6.80 | 0.49 | small H100 run outputs |
| ribbon48_gpu/P1v | 0.45 | 0.45 | `v2/L{16,32,48}_{sw,loc}.ser` |
| sign_scale/r8iw | 0.36 | 0.36 | labels/samples, neighbours |
| sign_s2/data | 0.57 | 0.18 | N36 arrays |
| cfgate/data | 0.18 | 0.18 | table_r4_cf.npz, prepared.npz |
| */jaxcache (13 folders) | ~0.5 | ~0.5 | JAX compile caches (rebuildable) |
| all other j1j2 folders | < 0.1 each | | |
| HOME ~/chatty (not in /scratch) | 4.8 | (not compared) | 4.67 GiB is `.venv-j1j2-py311`, 0.22 GiB `j1j2` code |

Not j1j2, so excluded: `tee_otus` 692 GiB and `qmc_chains` 63 GiB. Both are PXP/ruby ALPS QMC (`params.template.ini`: model = PXP).

## Paderborn storage facts
- `/scratch` = PC2PFS. It is **GPFS**, not Lustre (`mount`), so the README's "Lustre, lfs quota" note is wrong. 8.1 PB in total, 6.1 PB free (`df -h`, 2026-12-26).
- Project quota on PC2PFS (`pc2status`, 2026-12-26 10:06): **200 TiB, 38.84 TiB used; 10,000,000 files, 6,469,424 used**.
  It is shared with the other project members (ppdmrg3, ppdmrg7, ...). Our hpcalot tree is ~0.8 TiB, 755 GiB of it tee_otus + qmc_chains.
- HOME `/pc2/users/h/hpcalot`: 50 GiB hard limit, 12 GiB used (`df`). Backed up, with daily snapshots kept 90 days.
- PC2DATA `/pc2/groups/hpc-prf-ppdmrg` exists: permanent, backed up, hard quota from the project application. Its quota was not read.
- Project end: **30.09.2028** (`pc2status`: hpc-prf-ppdmrg, 01.10.2025-30.09.2028, state ComputeProjectRunning).
- Purge policy (PC2 docs, File Systems page, upb-pc2.atlassian.net/wiki/spaces/PC2DOK/pages/1901764): PC2PFS holds "Temporary working data
  (but does **not** get erased periodically)". **No backup and no snapshots**. One quota on Otus; at the limit, writes fail; a warning mail comes at about 80%.
  The page does not say what happens to PC2PFS data after the project ends. The Otus intro slides call PC2PFS "temporary" and HOME/PC2DATA "permanent".
- **Purge risk:** nothing kept only on Paderborn /scratch is purged on a schedule before 2028-09-30. After the project ends the fate of the data is not documented
  (ask pc2-support). The real risk before then is loss without backup: PC2PFS has no backup or snapshots.
  The motd says login nodes may restart on Wednesdays; that does not affect data.

## Checks not done
- PC2DATA quota; whether the chatty_compress6/data originals still exist locally (stall6/csr, chatty_ll6 trees were not scanned).
- No checksums for the Paderborn-only list (name and size only).
- GPU attribution comes from text in launcher files, not from sacct. Files of 0 bytes were ignored.
