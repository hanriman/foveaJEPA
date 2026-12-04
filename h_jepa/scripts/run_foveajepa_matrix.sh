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
IDM_ACTION_AGG=${IDM_ACTION_AGG:-"stack"}
DEPATCH_VERSION=${DEPATCH_VERSION:-"v2"}
DEPATCH_REG_WEIGHT=${DEPATCH_REG_WEIGHT:-"0.0"}
DEPATCH_LR_MULT=${DEPATCH_LR_MULT:-""}
DEPATCH_SCALE_BALANCE_WEIGHT=${DEPATCH_SCALE_BALANCE_WEIGHT:-""}
DEPATCH_FIXED_SCALE=${DEPATCH_FIXED_SCALE:-""}
DEPATCH_ANTI_ALIAS=${DEPATCH_ANTI_ALIAS:-"true"}
PREDICTOR_ACTION_NOISE_STD=${PREDICTOR_ACTION_NOISE_STD:-"0.0"}
SYNC_BATCHNORM=${SYNC_BATCHNORM:-"true"}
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
  if (( DEVICES > 1 )) && [[ "${SYNC_BATCHNORM}" == "true" ]]; then
    COMMON_OVERRIDES+=("+trainer.sync_batchnorm=true")
  fi
fi
if [[ -n "${WANDB_ENABLED:-}" ]]; then
  COMMON_OVERRIDES+=("wandb.enabled=${WANDB_ENABLED}")
fi

agg_tag=""
if [[ "${IDM_ACTION_AGG}" != "stack" ]]; then
  agg_tag="_${IDM_ACTION_AGG}"
fi
ver_tag=""
if [[ "${DEPATCH_VERSION}" != "v1" ]]; then
  ver_tag="_${DEPATCH_VERSION}"
fi
fs_tag=""
if [[ -n "${DEPATCH_FIXED_SCALE}" ]]; then
  fs_tag="_fs${DEPATCH_FIXED_SCALE//./p}"
fi
an_tag=""
if awk "BEGIN{exit !(${PREDICTOR_ACTION_NOISE_STD} > 0)}"; then
  an_tag="_an${PREDICTOR_ACTION_NOISE_STD//./p}"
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
    DEPATCH_OVERRIDES=(
      "${enc_prefix}.patch_type=depatch"
      "${enc_prefix}.depatch_version=${DEPATCH_VERSION}"
      "${enc_prefix}.depatch_reg_weight=${DEPATCH_REG_WEIGHT}"
      "${enc_prefix}.depatch_anti_alias=${DEPATCH_ANTI_ALIAS}"
    )
    if [[ -n "${DEPATCH_LR_MULT}" ]]; then
      DEPATCH_OVERRIDES+=("${enc_prefix}.depatch_offset_lr_mult=${DEPATCH_LR_MULT}")
    fi
    if [[ -n "${DEPATCH_SCALE_BALANCE_WEIGHT}" ]]; then
      DEPATCH_OVERRIDES+=("${enc_prefix}.depatch_scale_balance_weight=${DEPATCH_SCALE_BALANCE_WEIGHT}")
    fi
    if [[ -n "${DEPATCH_FIXED_SCALE}" ]]; then
      DEPATCH_OVERRIDES+=("${enc_prefix}.depatch_fixed_scale=${DEPATCH_FIXED_SCALE}")
    fi
    for seed in $SEEDS; do
      case "$stage" in
        1)
          # Stage 1: Native LeWM baseline (Conv2d, no IDM, L=1)
          run_train "${env}_lewm" \
            seed="${seed}" \
            output_model_name="${env}_lewm_conv${an_tag}" \
            "${enc_prefix}.patch_type=conv" \
            "level1.wm.predictor_action_noise_std=${PREDICTOR_ACTION_NOISE_STD}" \
            "idm_levels=[]" \
            lambda_idm_l1=0.0
          ;;
        2)
          # Stage 2: Pure DePatch (no IDM, L=1)
          run_train "${env}_lewm" \
            seed="${seed}" \
            output_model_name="${env}_lewm_depatch${ver_tag}${fs_tag}${an_tag}" \
            "${DEPATCH_OVERRIDES[@]}" \
            "level1.wm.predictor_action_noise_std=${PREDICTOR_ACTION_NOISE_STD}" \
            "idm_levels=[]" \
            lambda_idm_l1=0.0
          ;;
        3)
          # Stage 3: DePatch + IDM sweep (L=1)
          for lam in $LAMBDAS; do
            run_train "${env}_lewm" \
              seed="${seed}" \
              output_model_name="${env}_lewm_depatch_idm_${IDM_INPUT_MODE}${agg_tag}_lam${lam}${ver_tag}${fs_tag}${an_tag}" \
              "${DEPATCH_OVERRIDES[@]}" \
              "level1.wm.predictor_action_noise_std=${PREDICTOR_ACTION_NOISE_STD}" \
              "idm_levels=[1]" \
              lambda_idm_l1="${lam}" \
              idm_input_mode="${IDM_INPUT_MODE}" \
              idm_action_agg="${IDM_ACTION_AGG}"
          done
          ;;
        4)
          # Stage 4: Matched Control (Conv2d + best IDM, L=1)
          run_train "${env}_lewm" \
            seed="${seed}" \
            output_model_name="${env}_lewm_conv_idm_${IDM_INPUT_MODE}${agg_tag}_lam${BEST_LAMBDA}${an_tag}" \
            "${enc_prefix}.patch_type=conv" \
            "level1.wm.predictor_action_noise_std=${PREDICTOR_ACTION_NOISE_STD}" \
            "idm_levels=[1]" \
            lambda_idm_l1="${BEST_LAMBDA}" \
            idm_input_mode="${IDM_INPUT_MODE}" \
            idm_action_agg="${IDM_ACTION_AGG}"
          ;;
        5)
          # Stage 5: Full H-JEPA (L=2) with matched Conv2d and Conv2d+IDM controls
          # 5a: Native L=2 H-JEPA baseline (Conv2d, no IDM)
          run_train "${env}_hjepa_l2" \
            seed="${seed}" \
            output_model_name="${env}_hjepa_l2_conv${an_tag}" \
            "${enc_prefix}.patch_type=conv" \
            "level1.wm.predictor_action_noise_std=${PREDICTOR_ACTION_NOISE_STD}" \
            "idm_levels=[]" \
            lambda_idm_l1=0.0
          # 5b: L=2 Matched Control (Conv2d + best IDM at L1 only; L2 untouched)
          run_train "${env}_hjepa_l2" \
            seed="${seed}" \
            output_model_name="${env}_hjepa_l2_conv_idm_${IDM_INPUT_MODE}${agg_tag}_lam${BEST_LAMBDA}${an_tag}" \
            "${enc_prefix}.patch_type=conv" \
            "level1.wm.predictor_action_noise_std=${PREDICTOR_ACTION_NOISE_STD}" \
            "idm_levels=[1]" \
            lambda_idm_l1="${BEST_LAMBDA}" \
            idm_input_mode="${IDM_INPUT_MODE}" \
            idm_action_agg="${IDM_ACTION_AGG}"
          # 5c: L=2 FoveaJEPA (DePatch + best IDM at L1 only; L2 untouched)
          run_train "${env}_hjepa_l2" \
            seed="${seed}" \
            output_model_name="${env}_hjepa_l2_depatch_idm_${IDM_INPUT_MODE}${agg_tag}_lam${BEST_LAMBDA}${ver_tag}${fs_tag}${an_tag}" \
            "${DEPATCH_OVERRIDES[@]}" \
            "level1.wm.predictor_action_noise_std=${PREDICTOR_ACTION_NOISE_STD}" \
            "idm_levels=[1]" \
            lambda_idm_l1="${BEST_LAMBDA}" \
            idm_input_mode="${IDM_INPUT_MODE}" \
            idm_action_agg="${IDM_ACTION_AGG}"
          ;;
        *)
          echo "Unknown stage: ${stage} (expected 1..5)" >&2
          exit 1
          ;;
      esac
    done
  done
done
