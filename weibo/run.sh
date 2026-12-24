#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Relative paths are resolved from the repository root.
data="${DATA_DIR:-data/weibo}"
models="${MODEL_DIR:-models}"
out="${OUTPUT_DIR:-outputs/weibo}"
clip="$data/retrieval/clip"
bge="$data/retrieval/bge"

usage() {
  echo "Usage: bash run.sh [--check | --dry-run | --retry | --help]"
  echo "No arguments starts training. The other commands never train."
}

run_logged() {
  local dir="$out/logs/$(date +%Y%m%d-%H%M%S)-$$"
  mkdir -p -- "$out/logs"
  mkdir -- "$dir"
  export RAMM_LOG_DIR="$dir" PYTHONUNBUFFERED=1
  printf '日志目录 %s\n' "$dir"
  # Capture both streams, including tqdm and tracebacks. pipefail propagates errors.
  "$@" 2>&1 | tee -- "$dir/console.log"
}

if (( $# > 1 )); then usage >&2; exit 2; fi
case "${1:-}" in
  --check)
    python evaluation.py --data_dir "$data" --output_dir "$out"
    exec python scripts/check.py "$data" "$models"
    ;;
  --retry)
    run_logged python evaluation.py --data_dir "$data" --output_dir "$out" --retry
    exit 0
    ;;
  --help|-h) usage; exit 0 ;;
  --dry-run|"") ;;
  *) usage >&2; exit 2 ;;
esac

inputs=(
  --train_data_path "$data/annotated/train.json"
  --val_data_path   "$data/annotated/val.json"
  --test_data_path  "$data/annotated/test.json"
  --sra_train_retrieval_path "$clip/train.jsonl"
  --sra_val_retrieval_path   "$clip/val.jsonl"
  --sra_test_retrieval_path  "$clip/test.jsonl"
  --ana_train_retrieval_path "$bge/train.json"
  --ana_val_retrieval_path   "$bge/val.json"
  --ana_test_retrieval_path  "$bge/test.json"
  --image_base_dir "$data/images"
  --text_model_name "$models/Qwen2-1.5B-Instruct"
  --vision_model_name "$models/blip2-opt-2.7b"
  --narrative_encoder_name "$models/bge-base-zh-v1.5"
)
training=(
  --torch_dtype bfloat16
  --freeze_vision_encoder
  --train_batch_size 4
  --eval_batch_size 4
  --gradient_accumulation_steps 4
  --epochs 3
  --learning_rate 1e-4
  --lora_r 32
  --lora_alpha 32
  --lora_dropout 0.1
  --latent_dim 1536
  --lambda_align 1.0
  --lambda_recon 1.0
  --lambda_compress 1.0
  --kin 2
  --kout 1
  --num_workers 4
  --monitor_metric f1
  --output_dir "$out"
)
cmd=(python train.py "${inputs[@]}" "${training[@]}")
if [[ "${1:-}" == "--dry-run" ]]; then
  printf 'TOKENIZERS_PARALLELISM=false'
  printf ' %q' "${cmd[@]}"
  printf '\n'
  exit 0
fi
export TOKENIZERS_PARALLELISM=false
run_logged "${cmd[@]}"
