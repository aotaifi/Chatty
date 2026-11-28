# j1j2 cleanup manifest, 2026-11-28 (FN-lead). Nothing deleted yet.

Quota (measured): /project/theorie 465,722 of 475,000 files (soft), 325 of 475 GB; /scratch 924 of 973 GB (soft).
The problem on /project is files, not bytes. Scans: `cleanup_scan_2026-11-28.tsv`, `cleanup_scan_2026-11-28_children.tsv`.
Angle manifests: `cleanup_manifest_sign_2026-11-28.md` (one Medium row, 2.5 GB), `cleanup_manifest_2026-11-28_amp.md` (none).

## PI decides (Low)
| path | size | fact that settles it |
|---|---|---|
| /scratch/a/A.Otaifi/ansatz_runs/pfaffian_* (about 25 dirs) | ~20 GB | cited in PLAN.md / PLAN_pfaffian.md; is the pfaffian line closed for the paper? |
| /scratch/a/A.Otaifi/ansatz_runs/c2_t0b_6x6 | 6.8 GB | tables/nb_J2.npy is named as an input in PLAN_ansatz.md l.442; keep tables, drop run dirs? |
| Chatty/runs/archive | 7.6 GB, 2.4k files | 10 citations; pack into one tar (keeps the data)? |

## Medium (delete or pack; file count first)
| path | size | files | rule | regeneration | citation / job check |
|---|---|---|---|---|---|
| Chatty/sign_prob/code/.venv_step11_netket | 0.47 GB | 11,543 | python environment of the June predecessor, 36 d old | pip install, minutes | 0 real citations; no job uses it (squeue) |
| Chatty/sign_prob/code/.venv_step11_netket_gpu | 3.1 GB | 14,182 | same | same | same |

Together 25,725 files: this alone takes /project from 98% to 93% of the soft file quota. sign_prob is its own
project folder (own CLAUDE.md and paper); only the two environments are listed, none of its results.

## Not candidates
- Chatty/runs/a40slice (15.2k files): holds venv_jax_0.8.2, used by current GPU jobs; newest file 2.4 d.
- ansatz_runs/consol_6x6 (52 GB): amp lead's, under 7 days, feeding the running loop.
- /scratch/a/A.Otaifi/tmp/*: session scratch and worktrees of running sessions.
- worktrees wt_cfgate, wt_m1gate, wt_twoswap, wt_cf4grade (about 4k files each): sign lead's; removable only with
  `git worktree remove` once their branches are merged; sign lead decides.

## Foreign (row added to /project/theorie/a/A.Otaifi/CLEANUP_ACTIONS.md)
- Chatty/J1J2_codex (15.9k files: work/vendor/python 7.6k, logs/slurm 6.1k): the ChatGPT-loop agent's folder.
