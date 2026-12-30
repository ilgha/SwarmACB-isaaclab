#!/bin/bash
#SBATCH --job-name=oc4_toForaging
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

export PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
SCRIPT_DIR="$PROJECT_DIR/scripts/hpc"
if [[ $# -gt 1 ]]; then
    echo "Usage: sbatch scripts/hpc/transfer_oc4_foraging.slurm [epsilon_soft|ppo|full_ppo]" >&2
    exit 2
fi
SEED="${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}"
# Only full_ppo changes the source library; ppo remains the transfer-only control.
SOURCE_PREFIX="OC4"
RUN_NAME="OC4_cyclamen_to_Foraging"
SELECTOR="${1:-epsilon_soft}"
case "$SELECTOR" in
    epsilon_soft) ;;
    ppo) RUN_NAME="OC4_PPO_cyclamen_to_Foraging" ;;
    full_ppo)
        SOURCE_PREFIX="OC4_PPO"
        RUN_NAME="OC4_FULL_PPO_cyclamen_to_Foraging"
        SELECTOR="ppo"
        ;;
    *) echo "Expected selector: epsilon_soft, ppo or full_ppo" >&2; exit 2 ;;
esac
SOURCE="$PROJECT_DIR/checkpoints/${SOURCE_PREFIX}_cyclamen_without_Foraging_p6_hpc_${SEED}"
LIBRARY="$SOURCE/archive/step_120000000/option_library.pt"
TARGET="$PROJECT_DIR/checkpoints/${RUN_NAME}_p6_hpc_${SEED}"

# Never silently fall back to a partial library or start a fresh training run.
if [[ ! -s "$LIBRARY" || ! -s "$SOURCE/oc4_final.pt" ]]; then
    echo "Missing final OC4 source export for seed $SEED: $LIBRARY" >&2
    exit 2
fi
ARGS=(--transfer "$LIBRARY")
if [[ -s "$TARGET/oc4_latest.pt" ]]; then
    ARGS=(--checkpoint "$TARGET/oc4_latest.pt")
fi
echo "OC4 frozen transfer ($SELECTOR) for seed $SEED from $LIBRARY"
bash "$SCRIPT_DIR/run_training_common.sh" "configs/OC4_cyclamen.yaml" \
    "$RUN_NAME" "scripts/train_oc4.py" --missions Foraging \
    --steps-per-mission 180000000 --fast-env --option-selector "$SELECTOR" "${ARGS[@]}"
