#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

data="${DATA_DIR:-data/weibo21}"
models="${MODEL_DIR:-models}"
out="${OUTPUT_DIR:-outputs/weibo21}"
epochs=3

usage() {
  printf '%s\n' 'bash run.sh' 'bash run.sh --prepare [--dry-run] [--root DIR] [--assets DIR] [--test-xlsx FILE]' \
    'bash run.sh --check' 'bash run.sh --dry-run' 'bash run.sh --retry PREDICTIONS.jsonl'
}

case "${1:-}" in
  --prepare)
    shift
    exec python scripts/prepare.py --data-dir "$data" --model-dir "$models" "$@"
    ;;
  --check)
    [[ $# == 1 ]] || { usage; exit 2; }
    python evaluation.py --data-dir "$data" --output-dir "$out"
    exec python scripts/prepare.py --data-dir "$data" --model-dir "$models" --check
    ;;
  --retry)
    [[ $# == 2 ]] || { usage; exit 2; }
    exec python evaluation.py --data-dir "$data" --output-dir "$out" --predictions "$2" --expected-epoch "$epochs"
    ;;
  --help|-h) usage; exit 0 ;;
  --dry-run|"") [[ $# -le 1 ]] || { usage; exit 2; } ;;
  *) usage; exit 2 ;;
esac

cmd=(
  python -u train.py
  --train_data_path "$data/annotated/train.json"
  --test_data_path "$data/annotated/test.json"
  --sra_train_retrieval_path "$data/retrieval/clip/train.jsonl"
  --sra_test_retrieval_path "$data/retrieval/clip/test.jsonl"
  --ana_train_retrieval_path "$data/retrieval/bge/train.json"
  --ana_test_retrieval_path "$data/retrieval/bge/test.json"
  --image_base_dir "$data/images"
  --text_model_name "$models/Qwen2-1.5B-Instruct"
  --vision_model_name "$models/blip2-opt-2.7b"
  --narrative_encoder_name "$models/bge-base-zh-v1.5"
  --freeze_vision_encoder
  --torch_dtype bfloat16
  --train_batch_size 4
  --eval_batch_size 4
  --lambda_align 1
  --lambda_recon 1
  --lambda_compress 1
  --gradient_accumulation_steps 4
  --epochs "$epochs"
  --learning_rate 1e-4
  --lora_r 32
  --lora_alpha 32
  --lora_dropout 0.1
  --latent_dim 1536
  --kin 3
  --kout 2
  --seed 3407
  --output_dir "$out"
)
if [[ "${1:-}" == "--dry-run" ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

export RAMM_LOG_DIR="$out/logs/$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p -- "$out/logs"
mkdir -- "$RAMM_LOG_DIR"
printf '本次日志目录 %s\n' "$RAMM_LOG_DIR"
"${cmd[@]}" 2>&1 | tee -- "$RAMM_LOG_DIR/console.log"
