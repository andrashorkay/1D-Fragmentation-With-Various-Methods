#!/bin/bash
#SBATCH --job-name=pd_single_crack
#SBATCH --account=master
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --mem=2G
#SBATCH --output=pd_single_crack_%j.out
#SBATCH --error=pd_single_crack_%j.err
set -euo pipefail
cd "$HOME/Fragmentation/project"
EXE="$PWD/build/pd_single_crack_validation/fragmentation_pd_contact_matlab"
CONFIG="$PWD/src/PD_single_crack_validation/configs/fixedleft_free_single_crack.ini"
OUT="$PWD/data/PD/single_crack_validation/${SLURM_JOB_ID}"
[[ -x "$EXE" && -f "$CONFIG" ]] || { echo 'Missing executable or configuration' >&2; exit 1; }
mkdir -p "$OUT"
sed "s|^out.dir *=.*|out.dir = $OUT/simulation|" "$CONFIG" > "$OUT/config_used.ini"
"$EXE" "$OUT/config_used.ini" | tee "$OUT/run.log"
cat "$OUT/simulation/summary.out"
