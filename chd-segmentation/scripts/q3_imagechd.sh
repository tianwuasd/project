#!/usr/bin/env bash
# 2026-12-04｜GPT-6｜代码助手2｜ImageCHD Q3-A/L1正式顺序，复用原r2基座。
# 2026-12-05｜模型未提供｜实验审核助手E1｜CHT前端解释器必须满足项目Python版本。
set -euo pipefail

ACTION="${1:-help}"
if [[ "$ACTION" == help ]]; then
  printf '%s\n' 'configure | check | prepare | localizer | resume-localizer | local | resume-local | predict | predict-D | evaluate | pipeline | background'
  exit 0
fi
ROOT="${CHD_SERVER_ROOT:-/data4/zhangruichen}"
CODE="${Q3_FIXED_CODE:-$ROOT/code/chd-segmentation}"
COURSE="$ROOT/course/chd-segmentation"
PY="$ROOT/env/chd-segmentation/bin/python"
SELF="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/$(basename -- "${BASH_SOURCE[0]}")"
TOOL="$(dirname -- "$SELF")/q3_imagechd_config.py"
GPU_IDS="${Q3_GPU_IDS:-4,5}"
RUN_NAME="${Q3_RUN_NAME:-ImageCHD-Q3-A-L1_fold0}"
NUMERICAL=(--run-name "$RUN_NAME" --tf32 "${Q3_TF32:-inherit}" --cudnn-benchmark "${Q3_CUDNN_BENCHMARK:-inherit}")
: "${Q3_DEPLOYED_SHA:?先由实验助手填入已部署且通过审核的真实CHT完整SHA；本地C87不等于已发布}"
test -x "$PY"
"$PY" -B -c 'import sys; assert sys.version_info >= (3,11), "CHT前端要求Python>=3.11，不能使用Vox模型Python3.10"'
test -s "$CODE/run.py"
test -s "$TOOL"
export CHD_RUNTIME_DIR="$COURSE"
CODE="$("$PY" -B "$TOOL" pin --root "$ROOT" --code "$CODE" --expected-sha "$Q3_DEPLOYED_SHA" --gpu-ids "$GPU_IDS" "${NUMERICAL[@]}")"
export Q3_FIXED_CODE="$CODE"
TAG="$("$PY" -B -c 'import hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:12])' "$GPU_IDS")"
CFG="$COURSE/configs/$RUN_NAME/formal-$TAG/l1.json"
PREPARED="$COURSE/configs/ImageCHD-Q-R2_fold0/prepared.json"
RUN="$COURSE/runs/$RUN_NAME"
PRED="$ROOT/result/chd-segmentation/imagechd/q3-a-l1/fold_0/$RUN_NAME/predictions-D"
IFS=',' read -r -a IDS <<< "$GPU_IDS"
WORLD="${#IDS[@]}"
HELPER=("$PY" -u -B "$TOOL")
COMMON=(--root "$ROOT" --code "$CODE" --expected-sha "$Q3_DEPLOYED_SHA" --gpu-ids "$GPU_IDS" "${NUMERICAL[@]}")
TRAIN=("$PY" -u -B "$CODE/run.py" models train --config "$CFG" --prepared "$PREPARED" --device cuda --gpus "$WORLD" --gpu-ids "$GPU_IDS" --no-share-gpu --wait-seconds forever)

train_stage() {
  local stage="$1"
  if [[ "$stage" == local ]]; then
    "${HELPER[@]}" check-parents "${COMMON[@]}"
  else
    "${HELPER[@]}" check-base "${COMMON[@]}"
  fi
  local resume=()
  if [[ -s "$RUN/$stage/latest.pt" ]]; then resume=(--resume); fi
  "${TRAIN[@]}" --stage "$stage" "${resume[@]}"
}

case "$ACTION" in
  configure) "${HELPER[@]}" configure "${COMMON[@]}" ;;
  check) "${HELPER[@]}" check-base "${COMMON[@]}" ;;
  prepare)
    "${HELPER[@]}" check-base "${COMMON[@]}"
    "$PY" -u -B "$CODE/run.py" models prepare-q3 --config "$CFG" --prepared "$PREPARED" --stage all
    ;;
  localizer|local) train_stage "$ACTION" ;;
  resume-localizer|resume-local)
    STAGE="${ACTION#resume-}"
    test -s "$RUN/$STAGE/latest.pt"
    train_stage "$STAGE"
    ;;
  predict|predict-D)
    "${HELPER[@]}" check "${COMMON[@]}"
    test -s "$RUN/local/best.pt"
    "$PY" -u -B "$CODE/run.py" models predict --config "$CFG" --prepared "$PREPARED" --checkpoint "$RUN/local/best.pt" --output "$PRED" --test-set internal --device cuda --gpus "$WORLD" --gpu-ids "$GPU_IDS" --no-share-gpu --wait-seconds forever
    ;;
  evaluate) "${HELPER[@]}" evaluate "${COMMON[@]}" ;;
  pipeline)
    mkdir -p "$RUN"
    exec 9>"$RUN/formal.pipeline.lock"
    flock -n 9
    printf '%s\n' "$$" >"$RUN/formal-launcher.pid"
    bash "$SELF" configure
    bash "$SELF" prepare
    if [[ ! -s "$RUN/local/latest.pt" ]]; then bash "$SELF" localizer; fi
    bash "$SELF" local
    bash "$SELF" predict
    bash "$SELF" evaluate
    ;;
  background)
    mkdir -p "$RUN"
    nohup bash "$SELF" pipeline >>"$RUN/formal-launcher.log" 2>&1 </dev/null &
    printf '提交PID=%s\nLOG=%s\n实际成功取得锁的PID文件=%s\n' "$!" "$RUN/formal-launcher.log" "$RUN/formal-launcher.pid"
    ;;
  *) printf '未知阶段：%s\n' "$ACTION" >&2; exit 2 ;;
esac
