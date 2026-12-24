set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

data="${DATA_DIR:-data/finefake}"
models="${MODEL_DIR:-models}"
out="${OUTPUT_DIR:-outputs/finefake}"
python_bin="${PYTHON_BIN:-python}"
epochs=3
kin=3
kout=1
fake_label=0
simcse="$data/retrieval/simcse"

usage() {
  printf '%s\n' 'bash run.sh' 'bash run.sh --prepare [--dry-run] [--root DIR] [--assets DIR]' \
    'bash run.sh --check' 'bash run.sh --dry-run' 'bash run.sh --retry PREDICTIONS.jsonl'
}

case "${1:-}" in
  --prepare)
    shift
    exec "$python_bin" scripts/prepare.py --data-dir "$data" --model-dir "$models" "$@"
    ;;
  --check)
    [[ $# == 1 ]] || { usage; exit 2; }
    "$python_bin" evaluation.py --check-all --data-dir "$data" --output-dir "$out" --fake-label "$fake_label"
    exec "$python_bin" scripts/prepare.py --data-dir "$data" --model-dir "$models" --check --kin "$kin" --kout "$kout"
    ;;
  --retry)
    [[ $# == 2 ]] || { usage; exit 2; }
    exec "$python_bin" evaluation.py --data-dir "$data" --output-dir "$out" --predictions "$2" \
      --expected-epoch "$epochs" --fake-label "$fake_label"
    ;;
  --help|-h) usage; exit 0 ;;
  --dry-run|"") [[ $# -le 1 ]] || { usage; exit 2; } ;;
  *) usage; exit 2 ;;
esac

cmd=(
  "$python_bin" -u train.py
  --train_data_path "$data/annotated/train.json"
  --val_data_path "$data/annotated/val.json"
  --test_data_path "$data/annotated/test.json"
  --sra_train_retrieval_path "$data/retrieval/clip/train.json"
  --sra_val_retrieval_path "$data/retrieval/clip/val.json"
  --sra_test_retrieval_path "$data/retrieval/clip/test.json"
  --ana_train_retrieval_path "$simcse/train.json"
  --ana_val_retrieval_path "$simcse/val.json"
  --ana_test_retrieval_path "$simcse/test.json"
  --narrative_embedding_dir "$simcse"
  --image_base_dir "$data"
  --text_model_name "$models/Llama-3.2-1B"
  --vision_model_name "$models/blip2-opt-2.7b"
  --torch_dtype bfloat16
  --freeze_vision_encoder
  --lora_r 128
  --lora_alpha 128
  --lora_dropout 0.1
  --latent_dim 2048
  --max_text_length 256
  --max_sequence_length 1024
  --max_single_text_length 256
  --train_batch_size 4
  --eval_batch_size 4
  --gradient_accumulation_steps 4
  --epochs "$epochs"
  --learning_rate 1e-4
  --seed 3407
  --monitor_metric f1
  --language en
  --fake_label "$fake_label"
  --kin "$kin"
  --kout "$kout"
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
