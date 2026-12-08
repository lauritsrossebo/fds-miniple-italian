#!/usr/bin/env bash
# Track F continued pretraining: weights only from INIT_CHECKPOINT, fresh optimizer and schedule,
# exact Italian/English-replay mixture. Pass --resume PATH to continue THIS script's own run.
# Usage: GPU_ID=0 OUT_DIR=runs/adapt_r20 REPLAY_SHARE=0.2 ADAPT_TOKENS=400097280 bash scripts/train_adapt.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
out_dir="${OUT_DIR:?Set OUT_DIR to a fresh runs/<name> directory}"
replay_share="${REPLAY_SHARE:?Set REPLAY_SHARE (0.0 for R0, 0.2 for R20)}"
adapt_tokens="${ADAPT_TOKENS:?Set ADAPT_TOKENS (e.g. 400097280 = 2,442 updates)}"
lr_mult="${LR_MULT:-1.0}"
warmup_fraction="${WARMUP_FRACTION:-0.02}"
it_data_dir="${IT_DATA_DIR:-data/italian_fw2}"
replay_data_dir="${REPLAY_DATA_DIR:-data/ultrafineweb_3b}"
init_checkpoint="${INIT_CHECKPOINT:-baselines/50b/final_l3_mix.pt}"
gpu_id="${GPU_ID:-0}"
eval_interval="${EVAL_INTERVAL:-250}"
save_interval="${SAVE_INTERVAL:-1000}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export PYTHONUNBUFFERED=1

mkdir -p "$out_dir"
exec 9>"$out_dir/job.lock"
flock -n 9 || { echo "A job already owns $out_dir" >&2; exit 1; }
start_args=(--init-from "$init_checkpoint")
if (( $# > 0 )); then
  if (( $# == 2 )) && [[ "$1" == --resume ]]; then
    [[ -f "$2" ]] || { echo "Checkpoint not found: $2" >&2; exit 1; }
    start_args=(--resume "$2")
  elif (( $# == 1 )) && [[ "$1" == --resume=* ]]; then
    [[ -f "${1#--resume=}" ]] || { echo "Checkpoint not found: ${1#--resume=}" >&2; exit 1; }
    start_args=(--resume "${1#--resume=}")
  else
    echo "Usage: GPU_ID=0 OUT_DIR=runs/my_run REPLAY_SHARE=0.2 ADAPT_TOKENS=N bash scripts/train_adapt.sh [--resume CHECKPOINT]" >&2
    exit 2
  fi
fi
if [[ "${start_args[0]}" == --init-from ]]; then
  if [[ -e "$out_dir/metrics.jsonl" || -e "$out_dir/latest.pt" || -e "$out_dir/final.pt" ]]; then
    echo "Output directory already contains training. Use OUT_DIR for a fresh run or --resume PATH." >&2
    exit 1
  fi
  [[ -f "$init_checkpoint" ]] || { echo "Missing init checkpoint: $init_checkpoint (scripts/download_checkpoints.py --checkpoint 50b)" >&2; exit 1; }
fi
trap 'code=$?; if (( code != 0 )); then printf "failed (exit %s)\n" "$code" >"$out_dir/status"; fi' EXIT

for reference in baselines/validation/val_l2.bin baselines/validation/tokenizer.json "$it_data_dir/metadata.json"; do
  [[ -f "$reference" ]] || { echo "Missing required input: $reference" >&2; exit 1; }
done
common_args=(--out-dir "$out_dir" --it-data-dir "$it_data_dir" --replay-data-dir "$replay_data_dir"
  --replay-share "$replay_share" --adapt-tokens "$adapt_tokens"
  --lr-mult "$lr_mult" --warmup-fraction "$warmup_fraction"
  --micro-batch 20 --grad-accum 4 --seq-len 2048
  --eval-interval "$eval_interval" --it-dev-rows 128 --en-val-sequences 128
  --save-interval "$save_interval" --log-interval 10 --seed 1337)
printf '%s\n' validating_data >"$out_dir/status"
CUDA_VISIBLE_DEVICES="" "$python_bin" -u adapt.py "${common_args[@]}" "${start_args[@]}" \
  --preflight-only --device cpu 2>&1 | tee -a "$out_dir/prepare.log"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu_id" --query-gpu=uuid --format=csv,noheader)"
printf '%s\n' waiting_for_gpu >"$out_dir/status"
while [[ -n "$(nvidia-smi -i "$gpu_id" --query-compute-apps=pid --format=csv,noheader)" ]]; do
  echo "$(date -Is) Waiting for GPU $gpu_id" >>"$out_dir/job.log"
  sleep 60
done
printf '%s\n' training >"$out_dir/status"
"$python_bin" -u adapt.py "${common_args[@]}" "${start_args[@]}" \
  --attn flash --loss-backend liger --dtype bf16 \
  --compile --compile-mode max-autotune-no-cudagraphs \
  2>&1 | tee -a "$out_dir/console.log"
printf '%s\n' complete >"$out_dir/status"
