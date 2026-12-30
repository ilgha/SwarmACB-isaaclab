#!/bin/bash
#SBATCH --job-name=oc4_cyclamen
#SBATCH --array=0-9
#SBATCH --time=5-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --partition=batch
#SBATCH --output=logs/%x_%A_%a_master.out
#SBATCH --error=logs/%x_%A_%a_master.err

set -euo pipefail

# Submit from the project root; Slurm runs a spooled copy of this script.
export PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
SCRIPT_DIR="$PROJECT_DIR/scripts/hpc"
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: sbatch scripts/hpc/train_oc4.slurm HELD_OUT_MISSION [epsilon_soft|ppo]" >&2
    exit 2
fi
HOLDOUT="$1"
case "$HOLDOUT" in
    DirGate|XOR|Homing|Foraging|Sheltering) ;;
    *) echo "Unknown held-out mission: $HOLDOUT" >&2; exit 2 ;;
esac
SELECTOR="${2:-epsilon_soft}"
case "$SELECTOR" in
    epsilon_soft) PREFIX="OC4" ;;
    ppo) PREFIX="OC4_PPO" ;;
    *) echo "Expected selector: epsilon_soft or ppo" >&2; exit 2 ;;
esac
bash "$SCRIPT_DIR/run_training_common.sh" "configs/OC4_cyclamen.yaml" \
    "${PREFIX}_cyclamen_without_${HOLDOUT}" "scripts/train_oc4.py" \
    --exclude "$HOLDOUT" --fast-env --resume-latest --option-selector "$SELECTOR"
