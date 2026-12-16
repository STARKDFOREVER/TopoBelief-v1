#!/usr/bin/env bash
# 中文说明：TopoBelief_v2 一键单卡/多卡 GPU 全量流水线（数据采集→三阶段训练→5组消融→SOTA基线→13组评测→LaTeX表格）
# ==============================================================================
# TopoBelief_v2 (Topo-UNIQUE v2) One-Click Single-GPU / Multi-GPU Full Pipeline
# ==============================================================================
# Covers:
#   Step 1 (collect)         : Full-scale multi-archetype offline episode collection
#   Step 2 (train_main)      : 3-Stage training (Stage 1 Teacher+Probe -> Stage 2
#                              JEPA+STC-Flow+ActionExpert OT-CFM -> Stage 3 Probe+Calib)
#   Step 3 (train_ablations) : Parallel GPU retraining of all 5 architecture ablations
#                              (Factorized Flow, Uniform Anchor, w/o 1-Lipschitz & L_geo,
#                               w/o JEPA Gauss Reg, Dense 3D Voxel Decoder 32^3)
#   Step 4 (eval)            : Parallel GPU closed-loop evaluation of all 13 Table 1/2/3
#                              variants across all seeds
#   Step 5 (tables)          : Aggregate JSONs -> CSV, Markdown, and CVPR LaTeX tables
#                              (table1_main.tex, table2_scenarios.tex, table3_ablation.tex)
#
# Quick Usage:
#   # Auto-detect all GPUs, full CVPR scale (single seed 42):
#   bash scripts/run_full_gpu_pipeline.sh
#
#   # Specify 4 GPUs + 3 seeds for mean±std paper tables:
#   GPUS="0,1,2,3" SEEDS="42 43 44" bash scripts/run_full_gpu_pipeline.sh
#
#   # Single GPU (e.g. RTX 4090 / A100):
#   GPUS="0" BATCH_SIZE=16 bash scripts/run_full_gpu_pipeline.sh
#
#   # Fast 2-minute end-to-end smoke check (CPU or GPU):
#   MODE=smoke bash scripts/run_full_gpu_pipeline.sh
#
#   # Run only specific steps (comma-separated):
#   STEPS="eval,tables" GPUS="0,1" bash scripts/run_full_gpu_pipeline.sh
# ==============================================================================
set -euo pipefail
unset BASH_ENV

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# ---------- User-configurable environment variables ----------
MODE="${MODE:-full}"                          # full | smoke
PYTHON="${PYTHON:-python3}"
SEEDS="${SEEDS:-42}"                          # e.g. "42" or "42 43 44"
STEPS="${STEPS:-collect,train_main,train_ablations,train_sota,eval,tables}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"           # 1 = resume/skip existing ckpts & eval jsons
RUN_NAME="${RUN_NAME:-topo_unique_v2_${MODE}}"
DATA_DIR="${DATA_DIR:-data/${RUN_NAME}_episodes}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/${RUN_NAME}}"
RESULTS_ROOT="${RESULTS_ROOT:-results/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-logs/${RUN_NAME}}"
EVAL_BENCH="${EVAL_BENCH:-dat_bench}"         # dat_bench | airsim_bifurcation
DEVICE="${DEVICE:-auto}"                      # auto | cuda | cpu

# Scale presets (override any variable via env)
if [[ "${MODE}" == "smoke" ]]; then
  COLLECT_EPISODES="${COLLECT_EPISODES:-12}"
  COLLECT_STEPS="${COLLECT_STEPS:-30}"
  BATCH_SIZE="${BATCH_SIZE:-4}"
  NUM_WORKERS="${NUM_WORKERS:-2}"
  STAGE1_EPOCHS="${STAGE1_EPOCHS:-2}"
  STAGE2_EPOCHS="${STAGE2_EPOCHS:-2}"
  STAGE3_EPOCHS="${STAGE3_EPOCHS:-2}"
  EVAL_EPISODES="${EVAL_EPISODES:-8}"
  EVAL_STEPS="${EVAL_STEPS:-25}"
  ONLINE_SCENARIOS="${ONLINE_SCENARIOS:-8}"
  ONLINE_ODE_STEPS="${ONLINE_ODE_STEPS:-2}"
  SOTA_RL_EPISODES="${SOTA_RL_EPISODES:-8}"
  SOTA_RL_STEPS="${SOTA_RL_STEPS:-25}"
else
  COLLECT_EPISODES="${COLLECT_EPISODES:-240}"
  COLLECT_STEPS="${COLLECT_STEPS:-80}"
  BATCH_SIZE="${BATCH_SIZE:-16}"
  NUM_WORKERS="${NUM_WORKERS:-4}"
  STAGE1_EPOCHS="${STAGE1_EPOCHS:-50}"
  STAGE2_EPOCHS="${STAGE2_EPOCHS:-100}"
  STAGE3_EPOCHS="${STAGE3_EPOCHS:-50}"
  EVAL_EPISODES="${EVAL_EPISODES:-48}"
  EVAL_STEPS="${EVAL_STEPS:-100}"
  ONLINE_SCENARIOS="${ONLINE_SCENARIOS:-16}"
  ONLINE_ODE_STEPS="${ONLINE_ODE_STEPS:-4}"
  SOTA_RL_EPISODES="${SOTA_RL_EPISODES:-120}"
  SOTA_RL_STEPS="${SOTA_RL_STEPS:-80}"
fi

# ---------- GPU discovery & worker pool ----------
if [[ "${DEVICE}" == "cpu" ]]; then
  USE_CUDA=0
  GPU_ARRAY=("cpu")
else
  if [[ -z "${GPUS:-}" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
      GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
      if [[ "${GPU_COUNT}" -gt 0 ]]; then
        GPUS="$(seq -s, 0 $((GPU_COUNT - 1)))"
      fi
    fi
  fi
  if [[ -n "${GPUS:-}" ]]; then
    USE_CUDA=1
    IFS=',' read -r -a GPU_ARRAY <<< "${GPUS}"
  else
    echo "[WARN] No NVIDIA GPU detected; falling back to CPU mode."
    USE_CUDA=0
    GPU_ARRAY=("cpu")
  fi
fi

NUM_WORKERS_GPU="${#GPU_ARRAY[@]}"
mkdir -p "${DATA_DIR}" "${CKPT_ROOT}" "${RESULTS_ROOT}/eval" "${RESULTS_ROOT}/tables" "${LOG_DIR}"

echo "========================================================================"
echo " Topo-UNIQUE v2 Pipeline | MODE=${MODE} | RUN=${RUN_NAME}"
echo " Workers (${NUM_WORKERS_GPU}): ${GPU_ARRAY[*]} | USE_CUDA=${USE_CUDA}"
echo " Seeds: ${SEEDS} | Steps: ${STEPS} | Skip Existing: ${SKIP_EXISTING}"
echo " Data: ${DATA_DIR} | Ckpts: ${CKPT_ROOT} | Results: ${RESULTS_ROOT}"
echo "========================================================================"

has_step() {
  [[ ",${STEPS}," == *",$1,"* ]]
}

# Dynamic GPU worker queue using per-slot PID tracking
declare -a SLOT_PIDS=()
for ((i = 0; i < NUM_WORKERS_GPU; i++)); do
  SLOT_PIDS[i]=""
done

wait_for_free_slot() {
  while true; do
    for ((i = 0; i < NUM_WORKERS_GPU; i++)); do
      local pid="${SLOT_PIDS[i]}"
      if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
        if [[ -n "${pid}" ]]; then
          wait "${pid}" || { echo "[ERROR] Background job PID=${pid} failed! Check ${LOG_DIR}/"; exit 1; }
          SLOT_PIDS[i]=""
        fi
        FREE_SLOT="${i}"
        return 0
      fi
    done
    sleep 1
  done
}

wait_all_slots() {
  for ((i = 0; i < NUM_WORKERS_GPU; i++)); do
    local pid="${SLOT_PIDS[i]}"
    if [[ -n "${pid}" ]]; then
      wait "${pid}" || { echo "[ERROR] Background job PID=${pid} failed! Check ${LOG_DIR}/"; exit 1; }
      SLOT_PIDS[i]=""
    fi
  done
}

dispatch_job() {
  local job_name="$1"
  shift
  wait_for_free_slot
  local slot="${FREE_SLOT}"
  local gpu_id="${GPU_ARRAY[slot]}"
  local log_file="${LOG_DIR}/${job_name}.log"
  local dev_flag="cuda"
  if [[ "${USE_CUDA}" -eq 0 ]]; then
    dev_flag="cpu"
  fi

  echo "[Dispatch] ${job_name} -> worker=${gpu_id} (log: ${log_file})"
  (
    export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
    if [[ "${USE_CUDA}" -eq 1 ]]; then
      export CUDA_VISIBLE_DEVICES="${gpu_id}"
    fi
    "$@" "device=${dev_flag}"
  ) > "${log_file}" 2>&1 &
  SLOT_PIDS[slot]="$!"
}

# ==============================================================================
# STEP 1: Offline Dataset Collection
# ==============================================================================
if has_step "collect"; then
  EXISTING_EPS="$(find "${DATA_DIR}" -maxdepth 1 -name 'episode_*.npz' 2>/dev/null | wc -l | tr -d ' ')"
  if [[ "${SKIP_EXISTING}" -eq 1 && "${EXISTING_EPS}" -ge "${COLLECT_EPISODES}" ]]; then
    echo "[Step 1/5] Found ${EXISTING_EPS} episodes in ${DATA_DIR}, skipping collection."
  else
    echo "[Step 1/5] Collecting ${COLLECT_EPISODES} episodes (${COLLECT_STEPS} steps each) -> ${DATA_DIR}"
    PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}" ${PYTHON} scripts/collect_data.py \
      data.dir="${DATA_DIR}" \
      +num_collect_episodes="${COLLECT_EPISODES}" \
      +collect_steps="${COLLECT_STEPS}" \
      seed=42 \
      device=cpu \
      2>&1 | tee "${LOG_DIR}/step1_collect.log"
  fi
fi

# ==============================================================================
# STEP 2: Main 3-Stage Training (Topo-UNIQUE v2, per seed in parallel)
# ==============================================================================
if has_step "train_main"; then
  echo "[Step 2/5] Main 3-Stage Training (Topo-UNIQUE v2: Stage1 -> Stage2+ActionExpert -> Stage3+Calib)"
  for seed in ${SEEDS}; do
    sdir="${CKPT_ROOT}/seed${seed}"
    mkdir -p "${sdir}"
    c1="${sdir}/stage1_teacher.pt"
    c2="${sdir}/stage2_world_flow.pt"
    c3="${sdir}/stage3_probe.pt"

    dispatch_job "main_seed${seed}" bash --norc -c '
      set -euo pipefail
unset BASH_ENV
      PY="$1"; DATA="$2"; BS="$3"; NW="$4"; E1="$5"; E2="$6"; E3="$7"
      C1="$8"; C2="$9"; C3="${10}"; SEED="${11}"; SKIP="${12}"; DEV="${13}"

      if [[ "${SKIP}" -eq 1 && -f "${C1}" ]]; then
        echo "[Stage 1] Skip existing ${C1}"
      else
        ${PY} scripts/train_stage1.py \
          train=stage1_teacher data.dir="${DATA}" data.batch_size="${BS}" data.num_workers="${NW}" \
          train.epochs="${E1}" checkpoints.stage1="${C1}" seed="${SEED}" "${DEV}"
      fi

      if [[ "${SKIP}" -eq 1 && -f "${C2}" ]]; then
        echo "[Stage 2] Skip existing ${C2}"
      else
        ${PY} scripts/train_stage2.py \
          train=stage2_world_flow model/planner=topo_unique \
          data.dir="${DATA}" data.batch_size="${BS}" data.num_workers="${NW}" \
          train.epochs="${E2}" checkpoints.stage1="${C1}" checkpoints.stage2="${C2}" \
          seed="${SEED}" "${DEV}"
      fi

      if [[ "${SKIP}" -eq 1 && -f "${C3}" ]]; then
        echo "[Stage 3] Skip existing ${C3}"
      else
        ${PY} scripts/train_stage3.py \
          train=stage3_probe model/planner=topo_unique \
          data.dir="${DATA}" data.batch_size="${BS}" data.num_workers="${NW}" \
          train.epochs="${E3}" checkpoints.stage1="${C1}" checkpoints.stage2="${C2}" checkpoints.stage3="${C3}" \
          seed="${SEED}" "${DEV}"
      fi
    ' _ "${PYTHON}" "${DATA_DIR}" "${BATCH_SIZE}" "${NUM_WORKERS}" \
      "${STAGE1_EPOCHS}" "${STAGE2_EPOCHS}" "${STAGE3_EPOCHS}" \
      "${c1}" "${c2}" "${c3}" "${seed}" "${SKIP_EXISTING}"
  done
  wait_all_slots
fi

# ==============================================================================
# STEP 3: Parallel Ablation Retraining (5 Architecture Ablations)
# ==============================================================================
if has_step "train_ablations"; then
  echo "[Step 3/5] Training 5 Architecture Ablations in parallel across ${NUM_WORKERS_GPU} worker(s)"
  for seed in ${SEEDS}; do
    sdir="${CKPT_ROOT}/seed${seed}"
    c1_main="${sdir}/stage1_teacher.pt"
    c2_main="${sdir}/stage2_world_flow.pt"

    # Ablation A: w/o Coupled Flow (Factorized Flow) -> retrain Stage 2 + Stage 3
    dispatch_job "abl_factorized_seed${seed}" bash --norc -c '
      set -euo pipefail
unset BASH_ENV
      PY="$1"; DATA="$2"; BS="$3"; NW="$4"; E2="$5"; E3="$6"; C1="$7"; C2="$8"; C3="$9"; SEED="${10}"; SKIP="${11}"; DEV="${12}"
      if [[ "${SKIP}" -eq 0 || ! -f "${C2}" ]]; then
        ${PY} scripts/train_stage2.py train=stage2_world_flow model/flow=factorized_flow model/planner=topo_unique \
          data.dir="${DATA}" data.batch_size="${BS}" data.num_workers="${NW}" train.epochs="${E2}" \
          checkpoints.stage1="${C1}" checkpoints.stage2="${C2}" seed="${SEED}" "${DEV}"
      fi
      if [[ "${SKIP}" -eq 0 || ! -f "${C3}" ]]; then
        ${PY} scripts/train_stage3.py train=stage3_probe model/flow=factorized_flow model/planner=topo_unique \
          data.dir="${DATA}" data.batch_size="${BS}" data.num_workers="${NW}" train.epochs="${E3}" \
          checkpoints.stage1="${C1}" checkpoints.stage2="${C2}" checkpoints.stage3="${C3}" seed="${SEED}" "${DEV}"
      fi
    ' _ "${PYTHON}" "${DATA_DIR}" "${BATCH_SIZE}" "${NUM_WORKERS}" "${STAGE2_EPOCHS}" "${STAGE3_EPOCHS}" \
      "${c1_main}" "${sdir}/stage2_factorized.pt" "${sdir}/stage3_factorized.pt" "${seed}" "${SKIP_EXISTING}"

    # Ablation B: w/o Learned Anchors (Uniform Anchor) -> retrain Stage 1 + Stage 3
    dispatch_job "abl_uniform_seed${seed}" bash --norc -c '
      set -euo pipefail
unset BASH_ENV
      PY="$1"; DATA="$2"; BS="$3"; NW="$4"; E1="$5"; E3="$6"; C1="$7"; C2="$8"; C3="$9"; SEED="${10}"; SKIP="${11}"; DEV="${12}"
      if [[ "${SKIP}" -eq 0 || ! -f "${C1}" ]]; then
        ${PY} scripts/train_stage1.py train=stage1_teacher model/probe=uniform_anchor \
          data.dir="${DATA}" data.batch_size="${BS}" data.num_workers="${NW}" train.epochs="${E1}" \
          checkpoints.stage1="${C1}" seed="${SEED}" "${DEV}"
      fi
      if [[ "${SKIP}" -eq 0 || ! -f "${C3}" ]]; then
        ${PY} scripts/train_stage3.py train=stage3_probe model/probe=uniform_anchor model/planner=topo_unique \
          data.dir="${DATA}" data.batch_size="${BS}" data.num_workers="${NW}" train.epochs="${E3}" \
          checkpoints.stage1="${C1}" checkpoints.stage2="${C2}" checkpoints.stage3="${C3}" seed="${SEED}" "${DEV}"
      fi
    ' _ "${PYTHON}" "${DATA_DIR}" "${BATCH_SIZE}" "${NUM_WORKERS}" "${STAGE1_EPOCHS}" "${STAGE3_EPOCHS}" \
      "${sdir}/stage1_uniform.pt" "${c2_main}" "${sdir}/stage3_uniform.pt" "${seed}" "${SKIP_EXISTING}"

    # Ablation C: w/o 1-Lipschitz & L_geo -> retrain Stage 1 + Stage 3
    dispatch_job "abl_nolipschitz_seed${seed}" bash --norc -c '
      set -euo pipefail
unset BASH_ENV
      PY="$1"; DATA="$2"; BS="$3"; NW="$4"; E1="$5"; E3="$6"; C1="$7"; C2="$8"; C3="$9"; SEED="${10}"; SKIP="${11}"; DEV="${12}"
      if [[ "${SKIP}" -eq 0 || ! -f "${C1}" ]]; then
        ${PY} scripts/train_stage1.py train=stage1_teacher model.probe.use_spectral_norm=false train.alpha_geo=0.0 \
          data.dir="${DATA}" data.batch_size="${BS}" data.num_workers="${NW}" train.epochs="${E1}" \
          checkpoints.stage1="${C1}" seed="${SEED}" "${DEV}"
      fi
      if [[ "${SKIP}" -eq 0 || ! -f "${C3}" ]]; then
        ${PY} scripts/train_stage3.py train=stage3_probe model.probe.use_spectral_norm=false train.alpha_geo=0.0 model/planner=topo_unique \
          data.dir="${DATA}" data.batch_size="${BS}" data.num_workers="${NW}" train.epochs="${E3}" \
          checkpoints.stage1="${C1}" checkpoints.stage2="${C2}" checkpoints.stage3="${C3}" seed="${SEED}" "${DEV}"
      fi
    ' _ "${PYTHON}" "${DATA_DIR}" "${BATCH_SIZE}" "${NUM_WORKERS}" "${STAGE1_EPOCHS}" "${STAGE3_EPOCHS}" \
      "${sdir}/stage1_nolipschitz.pt" "${c2_main}" "${sdir}/stage3_nolipschitz.pt" "${seed}" "${SKIP_EXISTING}"

    # Ablation D: w/o JEPA Gauss Reg -> retrain Stage 2 + Stage 3
    dispatch_job "abl_nogauss_seed${seed}" bash --norc -c '
      set -euo pipefail
unset BASH_ENV
      PY="$1"; DATA="$2"; BS="$3"; NW="$4"; E2="$5"; E3="$6"; C1="$7"; C2="$8"; C3="$9"; SEED="${10}"; SKIP="${11}"; DEV="${12}"
      if [[ "${SKIP}" -eq 0 || ! -f "${C2}" ]]; then
        ${PY} scripts/train_stage2.py train=stage2_world_flow model/jepa=no_gauss_reg model/planner=topo_unique \
          data.dir="${DATA}" data.batch_size="${BS}" data.num_workers="${NW}" train.epochs="${E2}" \
          checkpoints.stage1="${C1}" checkpoints.stage2="${C2}" seed="${SEED}" "${DEV}"
      fi
      if [[ "${SKIP}" -eq 0 || ! -f "${C3}" ]]; then
        ${PY} scripts/train_stage3.py train=stage3_probe model/jepa=no_gauss_reg model/planner=topo_unique \
          data.dir="${DATA}" data.batch_size="${BS}" data.num_workers="${NW}" train.epochs="${E3}" \
          checkpoints.stage1="${C1}" checkpoints.stage2="${C2}" checkpoints.stage3="${C3}" seed="${SEED}" "${DEV}"
      fi
    ' _ "${PYTHON}" "${DATA_DIR}" "${BATCH_SIZE}" "${NUM_WORKERS}" "${STAGE2_EPOCHS}" "${STAGE3_EPOCHS}" \
      "${c1_main}" "${sdir}/stage2_nogauss.pt" "${sdir}/stage3_nogauss.pt" "${seed}" "${SKIP_EXISTING}"

    # Ablation E: Dense 3D Voxel Decoder (32^3) -> retrain Stage 1 + Stage 3
    dispatch_job "abl_voxel_seed${seed}" bash --norc -c '
      set -euo pipefail
unset BASH_ENV
      PY="$1"; DATA="$2"; BS="$3"; NW="$4"; E1="$5"; E3="$6"; C1="$7"; C2="$8"; C3="$9"; SEED="${10}"; SKIP="${11}"; DEV="${12}"
      if [[ "${SKIP}" -eq 0 || ! -f "${C1}" ]]; then
        ${PY} scripts/train_stage1.py train=stage1_teacher model/probe=dense_voxel_decoder \
          data.dir="${DATA}" data.batch_size="${BS}" data.num_workers="${NW}" train.epochs="${E1}" \
          checkpoints.stage1="${C1}" seed="${SEED}" "${DEV}"
      fi
      if [[ "${SKIP}" -eq 0 || ! -f "${C3}" ]]; then
        ${PY} scripts/train_stage3.py train=stage3_probe model/probe=dense_voxel_decoder model/planner=topo_unique \
          data.dir="${DATA}" data.batch_size="${BS}" data.num_workers="${NW}" train.epochs="${E3}" \
          checkpoints.stage1="${C1}" checkpoints.stage2="${C2}" checkpoints.stage3="${C3}" seed="${SEED}" "${DEV}"
      fi
    ' _ "${PYTHON}" "${DATA_DIR}" "${BATCH_SIZE}" "${NUM_WORKERS}" "${STAGE1_EPOCHS}" "${STAGE3_EPOCHS}" \
      "${sdir}/stage1_voxel.pt" "${c2_main}" "${sdir}/stage3_voxel.pt" "${seed}" "${SKIP_EXISTING}"
  done
  wait_all_slots
fi

# ==============================================================================
# STEP 3b: Parallel SOTA Baseline Training (TD-MPC2 & OA-VAT Recurrent PPO-RL)
# ==============================================================================
if has_step "train_sota"; then
  echo "[Step 3b/5] Training Learned SOTA Baselines (TD-MPC2 & OA-VAT PPO-RL) across ${NUM_WORKERS_GPU} worker(s)"
  for seed in ${SEEDS}; do
    sdir="${CKPT_ROOT}/seed${seed}"
    mkdir -p "${sdir}"
    ckpt_tdmpc="${sdir}/sota_tdmpc2.pt"
    ckpt_ppo="${sdir}/sota_oavat_ppo.pt"
    ckpt_gcvat="${sdir}/sota_gc_vat.pt"
    ckpt_tvla="${sdir}/sota_trackvla_pp.pt"

    if [[ "${SKIP_EXISTING}" -eq 1 && -f "${ckpt_tdmpc}" ]]; then
      echo "[SOTA] Skip existing ${ckpt_tdmpc}"
    else
      dispatch_job "sota_tdmpc2_seed${seed}" bash --norc -c '
        set -euo pipefail
        PY="$1"; OUT="$2"; EPS="$3"; ST="$4"; SEED="$5"; DEV_ARG="$6"
        DEV="${DEV_ARG#device=}"
        ${PY} scripts/train_sota_baselines.py --algo tdmpc2 --out "${OUT}"           --episodes "${EPS}" --episode-steps "${ST}" --seed "${SEED}" --device "${DEV}"
      ' _ "${PYTHON}" "${ckpt_tdmpc}" "${SOTA_RL_EPISODES}" "${SOTA_RL_STEPS}" "${seed}"
    fi

    if [[ "${SKIP_EXISTING}" -eq 1 && -f "${ckpt_ppo}" ]]; then
      echo "[SOTA] Skip existing ${ckpt_ppo}"
    else
      dispatch_job "sota_ppo_seed${seed}" bash --norc -c '
        set -euo pipefail
        PY="$1"; OUT="$2"; EPS="$3"; ST="$4"; SEED="$5"; DEV_ARG="$6"
        DEV="${DEV_ARG#device=}"
        ${PY} scripts/train_sota_baselines.py --algo ppo_rl --out "${OUT}"           --episodes "${EPS}" --episode-steps "${ST}" --seed "${SEED}" --device "${DEV}"
      ' _ "${PYTHON}" "${ckpt_ppo}" "${SOTA_RL_EPISODES}" "${SOTA_RL_STEPS}" "${seed}"
    fi

    if [[ "${SKIP_EXISTING}" -eq 1 && -f "${ckpt_gcvat}" ]]; then
      echo "[SOTA] Skip existing ${ckpt_gcvat}"
    else
      dispatch_job "sota_gcvat_seed${seed}" bash --norc -c '
        set -euo pipefail
        PY="$1"; OUT="$2"; EPS="$3"; ST="$4"; SEED="$5"; DEV_ARG="$6"
        DEV="${DEV_ARG#device=}"
        ${PY} scripts/train_sota_baselines.py --algo gc_vat --out "${OUT}" \
          --episodes "${EPS}" --episode-steps "${ST}" --seed "${SEED}" --device "${DEV}"
      ' _ "${PYTHON}" "${ckpt_gcvat}" "${SOTA_RL_EPISODES}" "${SOTA_RL_STEPS}" "${seed}"
    fi

    if [[ "${SKIP_EXISTING}" -eq 1 && -f "${ckpt_tvla}" ]]; then
      echo "[SOTA] Skip existing ${ckpt_tvla}"
    else
      dispatch_job "sota_trackvla_seed${seed}" bash --norc -c '
        set -euo pipefail
        PY="$1"; OUT="$2"; EPS="$3"; ST="$4"; SEED="$5"; DEV_ARG="$6"
        DEV="${DEV_ARG#device=}"
        ${PY} scripts/train_sota_baselines.py --algo trackvla_pp --out "${OUT}" \
          --episodes "${EPS}" --episode-steps "${ST}" --seed "${SEED}" --device "${DEV}"
      ' _ "${PYTHON}" "${ckpt_tvla}" "${SOTA_RL_EPISODES}" "${SOTA_RL_STEPS}" "${seed}"
    fi
  done
  wait_all_slots
fi

# ==============================================================================
# STEP 4: Parallel Closed-Loop Evaluation (All Table 1 / Table 2 / Table 3 Variants)
# ==============================================================================
run_eval_variant() {
  local variant="$1"
  local seed="$2"
  local ckpt2="$3"
  local ckpt3="$4"
  shift 4
  local out_json="${RESULTS_ROOT}/eval/${variant}__seed${seed}.json"
  if [[ "${SKIP_EXISTING}" -eq 1 && -f "${out_json}" ]]; then
    echo "[Eval] Skip existing ${out_json}"
    return 0
  fi
  dispatch_job "eval_${variant}_seed${seed}" \
    ${PYTHON} scripts/eval_closed_loop.py \
      eval="${EVAL_BENCH}" \
      eval.num_episodes="${EVAL_EPISODES}" \
      eval.episode_steps="${EVAL_STEPS}" \
      online.num_scenarios="${ONLINE_SCENARIOS}" \
      online.ode_steps="${ONLINE_ODE_STEPS}" \
      checkpoints.stage2="${ckpt2}" \
      checkpoints.stage3="${ckpt3}" \
      eval.output_json="${out_json}" \
      seed="${seed}" \
      "$@"
}

if has_step "eval"; then
  echo "[Step 4/5] Evaluating all 13 Table 1/2/3 variants in parallel across ${NUM_WORKERS_GPU} worker(s)"
  for seed in ${SEEDS}; do
    sdir="${CKPT_ROOT}/seed${seed}"
    c2_main="${sdir}/stage2_world_flow.pt"
    c3_main="${sdir}/stage3_probe.pt"

    # --- Table 1 & Main Variants ---
    run_eval_variant "topo_unique_v2_full" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=topo_unique
    run_eval_variant "topobelief_v1_decoupled" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=non_anticipative
    run_eval_variant "baseline_myopic_pursuit" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=myopic_pursuit
    run_eval_variant "baseline_visibility_greedy" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=visibility_greedy

    # --- Strong SOTA Baselines (Elastic-Tracker, TD-MPC2, OA-VAT PPO-RL) ---
    run_eval_variant "sota_elastic_tracker" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=elastic_tracker
    run_eval_variant "sota_tdmpc2_world_model" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=tdmpc2_world_model "model.planner.checkpoint_path=${sdir}/sota_tdmpc2.pt"
    run_eval_variant "sota_oavat_ppo_rl" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=occlusion_aware_rl "model.planner.checkpoint_path=${sdir}/sota_oavat_ppo.pt"
    run_eval_variant "sota_eva_tracker" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=eva_tracker
    run_eval_variant "sota_belta_belief_mpc" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=belta_belief_mpc
    run_eval_variant "sota_gc_vat" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=gc_vat "model.planner.checkpoint_path=${sdir}/sota_gc_vat.pt"
    run_eval_variant "sota_trackvla_pp" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=trackvla_pp "model.planner.checkpoint_path=${sdir}/sota_trackvla_pp.pt"
    run_eval_variant "sota_peekaboo_wm" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=peekaboo_wm

    # --- Planner / Execution Ablations (share main checkpoints) ---
    run_eval_variant "ablation_cascaded_wo_topo_tail" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=topo_unique model.planner.executor.embed_topo_tail=false
    run_eval_variant "ablation_pure_action_expert" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=pure_action_expert
    run_eval_variant "ablation_wo_non_anticipative_open_loop" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=open_loop
    run_eval_variant "ablation_wo_non_anticipative_clairvoyant" "${seed}" "${c2_main}" "${c3_main}" \
      model/planner=clairvoyant

    # --- Retrained Architecture Ablations ---
    run_eval_variant "ablation_wo_coupled_flow" "${seed}" "${sdir}/stage2_factorized.pt" "${sdir}/stage3_factorized.pt" \
      model/flow=factorized_flow model/planner=topo_unique
    run_eval_variant "ablation_wo_learned_anchors" "${seed}" "${c2_main}" "${sdir}/stage3_uniform.pt" \
      model/probe=uniform_anchor model/planner=topo_unique
    run_eval_variant "ablation_wo_lipschitz_geo" "${seed}" "${c2_main}" "${sdir}/stage3_nolipschitz.pt" \
      model.probe.use_spectral_norm=false train.alpha_geo=0.0 model/planner=topo_unique
    run_eval_variant "ablation_wo_jepa_gauss_reg" "${seed}" "${sdir}/stage2_nogauss.pt" "${sdir}/stage3_nogauss.pt" \
      model/jepa=no_gauss_reg model/planner=topo_unique
    run_eval_variant "ablation_dense_voxel_decoder" "${seed}" "${c2_main}" "${sdir}/stage3_voxel.pt" \
      model/probe=dense_voxel_decoder model/planner=topo_unique
  done
  wait_all_slots
fi

# ==============================================================================
# STEP 5: Aggregate Multi-Seed Results & Export Paper Tables (CSV / MD / LaTeX)
# ==============================================================================
if has_step "tables"; then
  echo "[Step 5/5] Exporting Paper Table 1 / Table 2 / Table 3 -> ${RESULTS_ROOT}/tables"
  STD_FLAG=""
  if [[ $(wc -w <<< "${SEEDS}") -gt 1 ]]; then
    STD_FLAG="--show-std"
  fi
  PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}" ${PYTHON} scripts/export_paper_tables.py \
    --eval-dir "${RESULTS_ROOT}/eval" \
    --out-dir "${RESULTS_ROOT}/tables" \
    ${STD_FLAG}
fi

echo "========================================================================"
echo " Pipeline Finished Successfully!"
echo " Tables : ${RESULTS_ROOT}/tables/{summary.csv,summary.md,table1_main.tex,table2_scenarios.tex,table3_ablation.tex}"
echo " Logs   : ${LOG_DIR}/"
echo "========================================================================"
