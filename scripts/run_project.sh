#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/aiaa3201_project2}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venv/bin/python}"
CODE_ROOT="${CODE_ROOT:-$PROJECT_ROOT/code/AnomalyDINO}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data/VisA_pytorch/1cls}"
RUN_ROOT="${RUN_ROOT:-/tmp/aiaa3201_runs}"
SHOTS="${SHOTS:-1 2 4 8}"
SEEDS="${SEEDS:-3}"
FAISS_MODE="${FAISS_MODE:-auto}"  # auto | cpu | gpu
GPU_SHOT_THRESHOLD="${GPU_SHOT_THRESHOLD:-8}"
RUN_BGMASK_MULTILAYER="${RUN_BGMASK_MULTILAYER:-0}"

case "$FAISS_MODE" in
  auto|cpu|gpu) ;;
  *) echo "FAISS_MODE must be auto, cpu, or gpu" >&2; exit 2 ;;
esac

mkdir -p "$RUN_ROOT"
cd "$RUN_ROOT"

export PYTHONPATH="$CODE_ROOT"
export TORCH_HOME="${TORCH_HOME:-/tmp/aiaa_torch}"
export DINOV2_HUB_DIR="${DINOV2_HUB_DIR:-$TORCH_HOME/hub/facebookresearch_dinov2_main}"

faiss_gpu_available=0
if "$PYTHON" -c 'import faiss; raise SystemExit(0 if hasattr(faiss, "GpuIndexFlatL2") and hasattr(faiss, "get_num_gpus") and faiss.get_num_gpus() > 0 else 1)' >/dev/null 2>&1; then
  faiss_gpu_available=1
fi
if [[ "$FAISS_MODE" == "gpu" && "$faiss_gpu_available" -eq 0 ]]; then
  echo "FAISS_MODE=gpu was requested, but this Python environment has no FAISS GPU index." >&2
  echo "Install requirements-cuda.txt or use FAISS_MODE=auto." >&2
  exit 2
fi

"$PYTHON" "$PROJECT_ROOT/scripts/run_template_baseline.py" \
  --data-root "$DATA_ROOT" \
  --output "$RUN_ROOT/template_results" \
  --shots $SHOTS \
  --seeds 0 1 2

run_variant() {
  local tag="$1"
  local shot="$2"
  shift 2
  local faiss_args=()

  # Match the report: CPU index for low-shot conditions and GPU index for the
  # largest memory bank when the GPU build is available.
  if [[ "$FAISS_MODE" == "cpu" ]]; then
    faiss_args+=(--faiss_on_cpu)
  elif [[ "$FAISS_MODE" == "auto" ]]; then
    if [[ "$faiss_gpu_available" -eq 0 || "$shot" -lt "$GPU_SHOT_THRESHOLD" ]]; then
      faiss_args+=(--faiss_on_cpu)
    fi
  fi

  echo "Running $tag at ${shot}-shot with FAISS ${faiss_args[*]:-cuda}"
  "$PYTHON" "$CODE_ROOT/run_anomalydino.py" \
    --dataset VisA \
    --model_name dinov2_vits14 \
    --data_root "$DATA_ROOT" \
    --shots "$shot" \
    --num_seeds "$SEEDS" \
    --preprocess agnostic \
    --resolution 448 \
    --eval_segm \
    --tag "$tag" \
    "${faiss_args[@]}" \
    "$@"
}

for shot in $SHOTS; do
  run_variant baseline "$shot"
  run_variant multilayer9-11 "$shot" --layer 9 11
  run_variant bgmask "$shot" --mask_ref_images
  if [[ "$RUN_BGMASK_MULTILAYER" == "1" ]]; then
    run_variant bgmask-multilayer "$shot" --mask_ref_images --layer 9 11
  fi
done

for method_dir in "$RUN_ROOT"/results_VisA/*/; do
  [[ -d "$method_dir" ]] || continue
  for run_dir in "$method_dir"*; do
    [[ -d "$run_dir" ]] || continue
    [[ "$run_dir" == *smoke* ]] && continue
    for seed in 0 1 2; do
      "$PYTHON" "$PROJECT_ROOT/scripts/rescore_anomalydino_448.py" \
        --run-dir "$run_dir" \
        --seed "$seed" \
        --data-root "$DATA_ROOT"
    done
  done
done

"$PYTHON" "$PROJECT_ROOT/scripts/aggregate_results.py" \
  --official-root "$RUN_ROOT" \
  --template-root "$RUN_ROOT/template_results" \
  --output "$PROJECT_ROOT/results/aggregate_12class"

"$PYTHON" "$PROJECT_ROOT/scripts/audit_results.py" \
  --raw-root "$PROJECT_ROOT/results/raw_12class" \
  --summary "$PROJECT_ROOT/results/aggregate_12class/summary.json" \
  --output "$PROJECT_ROOT/results/audit_12class.json"
