#!/usr/bin/env bash
# FoveaJEPA Staged Experiment Matrix Launcher (Stages 1-5)
#
# Run seed 42 first for fast go/no-go validation, then full 3 seeds (42 43 44):
#   STAGES="1 2 3" ENVS="fourroom pusht" SEEDS="42" bash scripts/run_foveajepa_matrix.sh
#   STAGES="4 5" BEST_LAMBDA=10 ENVS="fourroom pusht cube" SEEDS="42 43 44" bash scripts/run_foveajepa_matrix.sh
#
# Stage 5 runs all three L=2 arms (conv baseline, conv+idm matched control, depatch+idm)
# so Level-2 gains cleanly separate raw Level-1 IDM from DePatch spatial foveation.
#
# Colab / single-GPU friendly overrides:
#   BATCH_SIZE=64 NUM_WORKERS=4 DEVICES=1 STAGES="1" ENVS="fourroom" SEEDS="42" bash scripts/run_foveajepa_matrix.sh
set -euo pipefail

cd "$(dirname "$0")/.."

STAGES=${STAGES:-"1 2 3 4 5"}
ENVS=${ENVS:-"fourroom pusht"}
SEEDS=${SEEDS:-"42"}
LAMBDAS=${LAMBDAS:-"1 10 100"}
BEST_LAMBDA=${BEST_LAMBDA:-"10"}
IDM_INPUT_MODE=${IDM_INPUT_MODE:-"concat"}
DEPATCH_REG_WEIGHT=${DEPATCH_REG_WEIGHT:-"0.0"}
DEPATCH_LR_MULT=${DEPATCH_LR_MULT:-"0.25"}
DEPATCH_ANTI_ALIAS=${DEPATCH_ANTI_ALIAS:-"true"}
EXTRA_ARGS=${EXTRA_ARGS:-""}

COMMON_OVERRIDES=()
if [[ -n "${BATCH_SIZE:-}" ]]; then
  COMMON_OVERRIDES+=("loader.batch_size=${BATCH_SIZE}")
fi
if [[ -n "${NUM_WORKERS:-}" ]]; then
  COMMON_OVERRIDES+=("num_workers=${NUM_WORKERS}")
fi
if [[ -n "${DEVICES:-}" ]]; then
  COMMON_OVERRIDES+=("trainer.devices=${DEVICES}")
fi
if [[ -n "${WANDB_ENABLED:-}" ]]; then
  COMMON_OVERRIDES+=("wandb.enabled=${WANDB_ENABLED}")
fi

run_train() {
  local cfg_name=$1
  shift
  echo ">>> python main_hjepa.py --config-name ${cfg_name} $* ${COMMON_OVERRIDES[*]+"${COMMON_OVERRIDES[*]}"} ${EXTRA_ARGS}"
  # shellcheck disable=SC2086
  python main_hjepa.py --config-name "${cfg_name}" "$@" ${COMMON_OVERRIDES[@]+"${COMMON_OVERRIDES[@]}"} ${EXTRA_ARGS}
}

for stage in $STAGES; do
  for env in $ENVS; do
    if [[ "$env" == "ant" ]]; then
      enc_prefix="level1.encoder.pixel_encoder.encoder"
    else
      enc_prefix="level1.encoder"
    fi
    for seed in $SEEDS; do
      case "$stage" in
        1)
          # Stage 1: Native LeWM baseline (Conv2d, no IDM, L=1)
          run_train "${env}_lewm" \
            seed="${seed}" \
            output_model_name="${env}_lewm_conv" \
            "${enc_prefix}.patch_type=conv" \
            "idm_levels=[]" \
            lambda_idm_l1=0.0
          ;;
        2)
          # Stage 2: Pure DePatch (no IDM, L=1)
          run_train "${env}_lewm" \
            seed="${seed}" \
            output_model_name="${env}_lewm_depatch" \
            "${enc_prefix}.patch_type=depatch" \
            "${enc_prefix}.depatch_offset_lr_mult=${DEPATCH_LR_MULT}" \
            "${enc_prefix}.depatch_reg_weight=${DEPATCH_REG_WEIGHT}" \
            "${enc_prefix}.depatch_anti_alias=${DEPATCH_ANTI_ALIAS}" \
            "idm_levels=[]" \
            lambda_idm_l1=0.0
          ;;
        3)
          # Stage 3: DePatch + IDM sweep (L=1)
          for lam in $LAMBDAS; do
            run_train "${env}_lewm" \
              seed="${seed}" \
              output_model_name="${env}_lewm_depatch_idm_${IDM_INPUT_MODE}_lam${lam}" \
              "${enc_prefix}.patch_type=depatch" \
              "${enc_prefix}.depatch_offset_lr_mult=${DEPATCH_LR_MULT}" \
              "${enc_prefix}.depatch_reg_weight=${DEPATCH_REG_WEIGHT}" \
              "${enc_prefix}.depatch_anti_alias=${DEPATCH_ANTI_ALIAS}" \
              "idm_levels=[1]" \
              lambda_idm_l1="${lam}" \
              idm_input_mode="${IDM_INPUT_MODE}"
          done
          ;;
        4)
          # Stage 4: Matched Control (Conv2d + best IDM, L=1)
          run_train "${env}_lewm" \
            seed="${seed}" \
            output_model_name="${env}_lewm_conv_idm_${IDM_INPUT_MODE}_lam${BEST_LAMBDA}" \
            "${enc_prefix}.patch_type=conv" \
            "idm_levels=[1]" \
            lambda_idm_l1="${BEST_LAMBDA}" \
            idm_input_mode="${IDM_INPUT_MODE}"
          ;;
        5)
          # Stage 5: Full H-JEPA (L=2) with matched Conv2d and Conv2d+IDM controls
          # 5a: Native L=2 H-JEPA baseline (Conv2d, no IDM)
          run_train "${env}_hjepa_l2" \
            seed="${seed}" \
            output_model_name="${env}_hjepa_l2_conv" \
            "${enc_prefix}.patch_type=conv" \
            "idm_levels=[]" \
            lambda_idm_l1=0.0
          # 5b: L=2 Matched Control (Conv2d + best IDM at L1 only; L2 untouched)
          run_train "${env}_hjepa_l2" \
            seed="${seed}" \
            output_model_name="${env}_hjepa_l2_conv_idm_${IDM_INPUT_MODE}_lam${BEST_LAMBDA}" \
            "${enc_prefix}.patch_type=conv" \
            "idm_levels=[1]" \
            lambda_idm_l1="${BEST_LAMBDA}" \
            idm_input_mode="${IDM_INPUT_MODE}"
          # 5c: L=2 FoveaJEPA (DePatch + best IDM at L1 only; L2 untouched)
          run_train "${env}_hjepa_l2" \
            seed="${seed}" \
            output_model_name="${env}_hjepa_l2_depatch_idm_${IDM_INPUT_MODE}_lam${BEST_LAMBDA}" \
            "${enc_prefix}.patch_type=depatch" \
            "${enc_prefix}.depatch_offset_lr_mult=${DEPATCH_LR_MULT}" \
            "${enc_prefix}.depatch_reg_weight=${DEPATCH_REG_WEIGHT}" \
            "${enc_prefix}.depatch_anti_alias=${DEPATCH_ANTI_ALIAS}" \
            "idm_levels=[1]" \
            lambda_idm_l1="${BEST_LAMBDA}" \
            idm_input_mode="${IDM_INPUT_MODE}"
          ;;
        *)
          echo "Unknown stage: ${stage} (expected 1..5)" >&2
          exit 1
          ;;
      esac
    done
  done
done
