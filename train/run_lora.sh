#!/usr/bin/env bash
# 予選時のランナーを公開用に整理。今回の作業では未実行。変更点は provenance.md。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$PWD"

STEPS="${STEPS:-2000}"
BATCH="${BATCH:-1}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-16}"
RUN_NAME="${RUN_NAME:-v6_lora_s${STEPS}_b${BATCH}}"
OUT="$ROOT/train/outputs/$RUN_NAME"
LOG_DIR="$ROOT/train/logs"
mkdir -p "$LOG_DIR"

SCRATCH_EPISODES="$ROOT/configs/episode_selection.json"
test -f "$SCRATCH_EPISODES"

# 学習条件（レポート必須項目のログ。v2 と同じ 200 episodes を再利用）
EPISODES_JSON="$(python3 -c "
import json
d = json.load(open('$SCRATCH_EPISODES'))
print(json.dumps(d['episode_indices'], separators=(',', ':')))
")"
cp "$SCRATCH_EPISODES" "$LOG_DIR/${RUN_NAME}_episodes.json"

# 公式の利用条件に同意して取得したトークナイザを、利用環境の正規キャッシュに準備する。
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export ACCELERATE_MIXED_PRECISION=bf16
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
export TQDM_DISABLE=1

test ! -e "$OUT" || { echo "Output already exists; choose a new RUN_NAME"; exit 1; }

ARGS=(
    --policy.path="$ROOT/model_weights/pi05_libero"
    --policy.push_to_hub=false
    --policy.repo_id=null
    --policy.input_features=null
    --policy.output_features=null
    --policy.empty_cameras=0
    --policy.freeze_vision_encoder=true
    --policy.train_expert_only=true
    --policy.gradient_checkpointing=true
    --policy.compile_model=false
    --policy.optimizer_lr=3e-4
    --policy.scheduler_decay_lr=3e-5
    --policy.scheduler_warmup_steps=100
    --policy.scheduler_decay_steps="$STEPS"
    --dataset.repo_id=lerobot/libero_plus
    --dataset.revision=f3f49f426d75030177b18778374005bc12ccd588
    --dataset.episodes="$EPISODES_JSON"
    --dataset.use_imagenet_stats=false
    --dataset.video_backend=torchcodec
    --dataset.image_transforms.enable=false
    --output_dir="$OUT"
    --job_name="$RUN_NAME"
    --steps="$STEPS"
    --batch_size="$BATCH"
    --num_workers="$NUM_WORKERS"
    --env_eval_freq=0
    --eval_steps=0
    --seed=42
    --save_checkpoint=true
    --save_freq="$STEPS"
    --save_checkpoint_to_hub=false
    --log_freq=25
    --wandb.enable=false
    --wandb.project=parc2026
    --peft.method_type=LORA
    --peft.r="$LORA_R"
    --peft.lora_alpha="$LORA_ALPHA"
)

exec "$ROOT/venv_train/bin/lerobot-train" "${ARGS[@]}"
