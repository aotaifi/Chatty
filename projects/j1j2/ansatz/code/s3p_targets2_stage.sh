#!/bin/bash
# Stage the Paderborn tree for the round-2 target pass (no submit): rsync code_t2, inputs, pool words, rows.npz; check md5 / sha256 on both sides; print sbatch --test-only lines.  Needs the PC2 VPN (paderborn/README.md).
set -uo pipefail
L=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor; D=paderborn:/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor; RR=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor
SSH="ssh -o BatchMode=yes -o ConnectTimeout=60 -o HostName=login4"; E="ssh -o BatchMode=yes -o ConnectTimeout=60 -o HostName=login4"
W=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code
$SSH paderborn "mkdir -p $RR/targets2/in $RR/targets2/pool $RR/targets2/out $RR/code_t2/m1" || exit 1
rsync -a -e "$E" $L/targets2/code_t2/ $D/code_t2/ || exit 1
rsync -a -e "$E" $W/s3p_targets2_pdb.sbatch $D/targets2/ || exit 1
rsync -a -e "$E" $L/inputs/consts.json $L/inputs/sub450k.npz $L/pool/rows.npz $D/targets2/in/ || exit 1
rsync -a -e "$E" $L/targets2/pool/words.npy $D/targets2/pool/ || exit 1
( cd $L; md5sum inputs/consts.json inputs/sub450k.npz pool/rows.npz targets2/pool/words.npy ) | awk '{print $1}' > /tmp/s3p_t2_local_md5.$$
$SSH paderborn "cd $RR/targets2; md5sum in/consts.json in/sub450k.npz in/rows.npz pool/words.npy | awk '{print \$1}'; ls $RR/inputs/params_00100.npz && sha256sum $RR/inputs/params_00100.npz | cut -c1-12; cd $RR/code_t2 && sha256sum -c CODE_SHA256.txt | grep -vc ': OK'; md5sum $RR/targets2/s3p_targets2_pdb.sbatch" > /tmp/s3p_t2_remote.$$
echo "local md5:"; cat /tmp/s3p_t2_local_md5.$$; echo "remote (md5 x4, params, params sha12, code files not OK, launcher md5):"; cat /tmp/s3p_t2_remote.$$; md5sum $W/s3p_targets2_pdb.sbatch
