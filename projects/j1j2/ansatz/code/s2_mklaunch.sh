#!/bin/bash
# per-job launcher copies with --time = the job brief's WALLTIME (preflight: launcher --time == brief WALLTIME), local launch/ and remote.  usage: s2_mklaunch.sh
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; L=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_exp1_r2; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_exp1_r2; E="ssh -o BatchMode=yes -o HostName=login4"
for J in probe probe2 probe3 probe4 probe5 recheck consts targets fit; do W=$(grep -m1 '^WALLTIME:' $L/$J/ANALYSIS_BRIEF.md | awk '{print $2}'); [ -n "$W" ] && sed "s/^#SBATCH --time=.*/#SBATCH --time=$W/" $C/s2_job_pdb.sbatch > $L/launch/s2_job_${J}_pdb.sbatch; done
cp $C/s2_grade_pdb.sbatch $L/launch/; rsync -a -e "$E" $L/launch/ paderborn:$R/ && echo launchers synced
