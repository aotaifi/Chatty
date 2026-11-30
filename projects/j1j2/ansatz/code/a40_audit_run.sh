#!/bin/bash
# a40_audit_run.sh OUT  : whole audit on the allocated GPU (called by a40_audit_{full,s24,s16}.sbatch). Stage guards: chain + window C skipped when > 45 min elapsed.
OUT=$1; mkdir -p $OUT; T0=$(date +%s)
CODE=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code
FN=/project/theorie/a/A.Otaifi/runs/j1j2/speed/fn_grade/code            # snapshot used by the fn_grade profile (job 18330236), holds m1/
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
IN=/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/headline_p1/inputs
export GFMC_M1_CODE=/project/theorie/a/A.Otaifi/runs/j1j2/speed/fn_grade/code/m1 OMP_NUM_THREADS=2 OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
unset XLA_FLAGS JAX_DEFAULT_MATMUL_PRECISION NVIDIA_TF32_OVERRIDE XLA_PYTHON_CLIENT_MEM_FRACTION
export XLA_PYTHON_CLIENT_PREALLOCATE=false
el() { echo $(( $(date +%s) - T0 )); }
log() { echo "[audit $(el)s] $*" | tee -a $OUT/audit.log; }
WIN=${AUDIT_WIN:-120}; SETS=${AUDIT_SET:-40}; CONCS=${AUDIT_CONC:-60}; NS=${AUDIT_NS:-64,128,256,512,768,1024,1536,2048,3072,4096,6144,8192}; CHB=${AUDIT_CHB:-2}; MF=${AUDIT_MF:-0.92}; BT=${AUDIT_B:-256}   # smoke overrides
A0="--xla_gpu_autotune_level=0"          # our launchers' flag
run() { local envs=$1; shift; env $envs $PY $CODE/a40_audit.py "$@" >> $OUT/audit.log 2>&1; log "rc=$? : $*  [$envs]"; }
{ echo job=${SLURM_JOB_ID:-none}; hostname; date -Is; nvidia-smi -L; nvidia-smi --query-gpu=name,memory.total,driver_version,vgpu_driver_capability.heterogenous_multivgpu --format=csv 2>&1 | head -3; } > $OUT/run_metadata.txt
nvidia-smi -q > $OUT/nvidia_smi_q.txt 2>&1; nvidia-smi vgpu -q > $OUT/nvidia_smi_vgpu.txt 2>&1; nvidia-smi -q -d PERFORMANCE,CLOCK > $OUT/nvidia_smi_perf.txt 2>&1
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm -l 2 >> $OUT/gpu_util.csv & SM=$!
nvidia-smi pmon -c 1 > $OUT/pmon_start.txt 2>&1
log start
run "XLA_FLAGS=$A0 XLA_PYTHON_CLIENT_MEM_FRACTION=$MF" env $OUT
run "XLA_FLAGS=$A0 XLA_PYTHON_CLIENT_MEM_FRACTION=$MF" rate $OUT --tag A --dtype f64 --batch $BT --seconds $WIN
# 1. batch sweeps (TF32 off for f32)
run "XLA_FLAGS=$A0 XLA_PYTHON_CLIENT_MEM_FRACTION=$MF" sweep $OUT --dtype f64 --ns $NS
run "XLA_FLAGS=$A0 XLA_PYTHON_CLIENT_MEM_FRACTION=$MF JAX_DEFAULT_MATMUL_PRECISION=highest" sweep $OUT --dtype f32 --ns $NS
run "XLA_FLAGS=$A0 XLA_PYTHON_CLIENT_MEM_FRACTION=$MF" rate $OUT --tag B --dtype f64 --batch $BT --seconds $WIN
# 3. settings at the chain batch 256, reference = s0
S="XLA_PYTHON_CLIENT_MEM_FRACTION=$MF"
run "XLA_FLAGS=$A0 $S" setting $OUT --batch $BT --seconds $SETS --tag s0_f64_launcher --dtype f64
REF=$OUT/el_s0_f64_launcher.npz
run "$S" setting $OUT --batch $BT --seconds $SETS --tag s1_f64_autotune_default --dtype f64 --ref $REF
run "XLA_FLAGS=$A0 $S JAX_DEFAULT_MATMUL_PRECISION=highest" setting $OUT --batch $BT --seconds $SETS --tag s2_f64_highest --dtype f64 --ref $REF
run "XLA_FLAGS=$A0 $S" setting $OUT --batch $BT --seconds $SETS --tag s3_f32_tf32_default --dtype f32 --ref $REF
run "XLA_FLAGS=$A0 $S JAX_DEFAULT_MATMUL_PRECISION=highest" setting $OUT --batch $BT --seconds $SETS --tag s4_f32_highest --dtype f32 --ref $REF
run "$S JAX_DEFAULT_MATMUL_PRECISION=highest" setting $OUT --batch $BT --seconds $SETS --tag s5_f32_highest_autotune_default --dtype f32 --ref $REF
run "XLA_FLAGS=$A0 $S NVIDIA_TF32_OVERRIDE=0" setting $OUT --batch $BT --seconds $SETS --tag s6_f32_nv_tf32_override0 --dtype f32 --ref $REF
run "XLA_FLAGS=$A0 $S JAX_DEFAULT_MATMUL_PRECISION=high" setting $OUT --batch $BT --seconds $SETS --tag s7_f32_high --dtype f32 --ref $REF
# 1b. two concurrent processes (aggregate rate; memory fraction 0.4 each)
W=$(( $(date +%s) + 40 )); CP=()
for i in 1 2; do env XLA_FLAGS=$A0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 $PY $CODE/a40_audit.py rate $OUT --tag conc$i --dtype f64 --batch $BT --seconds $CONCS --wait-until $W >> $OUT/audit.log 2>&1 & CP+=($!); done
wait "${CP[@]}"     # NOT a bare wait: it would also wait for the nvidia-smi logger (hung the 18331232-34 jobs after this stage, 2026-11-30)
log "concurrent pair done"
# real K chain block (prof_fn_grade chain, 2 blocks), as prof.sbatch stage k1
if [ $CHB -gt 0 ] && [ $(( $(date +%s) - T0 )) -lt 2700 ]; then
  mkdir -p $OUT/chain/c0
  ( cd $FN; env GFMC_M1_CODE=$FN/m1 XLA_FLAGS=$A0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $PY prof_fn_grade.py chain $OUT/chain/c0 -- $OUT/chain/c0 --net B0 --mode K --M 256 --dtau 0.1 --blocks $CHB --burn 0 --seed 211 --wchunk 256 --maxsec 420 --X0 $IN/X0_B_0.npy > $OUT/chain.log 2>&1 ); log "chain rc=$?"
else log "chain SKIPPED (time)"; fi
if [ $(( $(date +%s) - T0 )) -lt 3000 ]; then run "XLA_FLAGS=$A0 XLA_PYTHON_CLIENT_MEM_FRACTION=$MF" rate $OUT --tag C --dtype f64 --batch $BT --seconds $WIN; else log "window C SKIPPED (time)"; fi
nvidia-smi pmon -c 1 > $OUT/pmon_end.txt 2>&1
kill $SM 2>/dev/null; log "A40_AUDIT_DONE"; echo "A40_AUDIT_DONE $(date -Is)" >> $OUT/run_metadata.txt
