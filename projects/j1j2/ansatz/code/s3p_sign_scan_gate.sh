#!/bin/bash
# gate of sign_scan: runs the analysis (needs the 48 raw files + stage-A jsons); the last line must be S3P_SIGN_SCAN DONE
source /scratch/a/A.Otaifi/ansatz_runs/pfaffian_v/cpu/env.sh
export OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
D=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/sign_scan
n=$(grep -l "\[pool_x\] done" /scratch/a/A.Otaifi/j1j2_runs/r8x8_poor/sign_scan_raw/out_*.npz.log 2>/dev/null | wc -l); echo "tasks done: $n/48"; [ "$n" = 48 ] || exit 1
$PY /project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/s3p_sign_scan.py $D > $D/sign_scan_stdout.txt 2>&1; rc=$?; tail -4 $D/sign_scan_stdout.txt; exit $rc
