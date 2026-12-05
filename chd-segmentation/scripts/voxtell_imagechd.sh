#!/usr/bin/env bash
# 2026-12-05｜模型未提供｜实验审核助手E1｜ImageCHD作者基线与完整decoder实验。
set -euo pipefail
ACTION="${1:-help}"
if [[ "$ACTION" == help ]]; then
  printf '%s\n' 'install-native | configure | check | author | capacity | capacity-resume | train | resume | finetuned | status | background-author | background-train | background-resume'
  exit 0
fi
case "$ACTION" in
  install-native|configure|check|author|capacity|capacity-resume|train|resume|finetuned|status|background-author|background-train|background-resume) ;;
  *) printf '未知动作：%s\n' "$ACTION" >&2; exit 64 ;;
esac
VOX_SERVER_ROOT="${VOX_SERVER_ROOT:-/data4/zhangruichen}"
VOX_EXPERIMENT="$VOX_SERVER_ROOT/course/chd-segmentation/experiments/voxtell-imagechd-fold0"
VOX_TRAIN="$VOX_EXPERIMENT/train"
if [[ "$ACTION" == status ]]; then
  VOX_CHT_PY="${VOX_CHT_PY:-$VOX_SERVER_ROOT/env/chd-segmentation/bin/python}"
  test -s "$VOX_TRAIN/checkpoints.json"
  "$VOX_CHT_PY" -B -m json.tool "$VOX_TRAIN/checkpoints.json"
  exit 0
fi
VOX_CODE="${VOX_FIXED_CODE:-$VOX_SERVER_ROOT/code/chd-segmentation}"
VOX_COURSE="$VOX_SERVER_ROOT/course/chd-segmentation"
VOX_CHT_PY="${VOX_CHT_PY:-$VOX_SERVER_ROOT/env/chd-segmentation/bin/python}"
: "${VOX_CHT_DEPLOYED_SHA:?尚无包含Q3及新Vox接口的真实部署回执；填审核后的完整部署SHA}"
[[ "$VOX_CHT_DEPLOYED_SHA" =~ ^[0-9a-f]{40}$ ]]
# 2026-12-05｜模型未提供｜实验审核助手E1｜原生目录独立检出同一公开版本。
verify_native_release() {
  local VOX_REPO VOX_REL VOX_EXPECTED
  VOX_REPO="$(git -C "$VOX_BACKEND_ROOT" rev-parse --show-toplevel)"
  test "$(realpath "$VOX_BACKEND_ROOT")" = "$VOX_REPO/VoxTell"
  test "$(git -C "$VOX_REPO" rev-parse HEAD)" = "$VOX_CHT_DEPLOYED_SHA"
  test -s "$VOX_BACKEND_ROOT/hc06/native.py"
  test -z "$(git -C "$VOX_REPO" status --porcelain=v1 --untracked-files=no -- VoxTell)"
  git -C "$VOX_REPO" ls-tree -r -z --name-only "$VOX_CHT_DEPLOYED_SHA" -- VoxTell |
    while IFS= read -r -d '' VOX_REL; do
      test -f "$VOX_REPO/$VOX_REL"
      test ! -L "$VOX_REPO/$VOX_REL"
      VOX_EXPECTED="$(git -C "$VOX_REPO" rev-parse "$VOX_CHT_DEPLOYED_SHA:$VOX_REL")"
      test "$(git -C "$VOX_REPO" hash-object --no-filters -- "$VOX_REPO/$VOX_REL")" = "$VOX_EXPECTED"
    done
}
if [[ "$ACTION" == install-native ]]; then
  VOX_RELEASE_ROOT="$VOX_SERVER_ROOT/code-releases/cht-voxtell-$VOX_CHT_DEPLOYED_SHA"
  test ! -e "$VOX_RELEASE_ROOT"
  test ! -L "$VOX_RELEASE_ROOT"
  mkdir -p "$(dirname "$VOX_RELEASE_ROOT")"
  git init -q "$VOX_RELEASE_ROOT"
  git -C "$VOX_RELEASE_ROOT" config core.autocrlf false
  git -C "$VOX_RELEASE_ROOT" remote add origin https://github.com/tianwuasd/project.git
  git -C "$VOX_RELEASE_ROOT" config remote.origin.promisor true
  git -C "$VOX_RELEASE_ROOT" config remote.origin.partialclonefilter blob:none
  git -C "$VOX_RELEASE_ROOT" sparse-checkout set --cone VoxTell
  git -C "$VOX_RELEASE_ROOT" fetch --depth=1 --filter=blob:none origin "$VOX_CHT_DEPLOYED_SHA"
  git -C "$VOX_RELEASE_ROOT" checkout --detach FETCH_HEAD
  VOX_BACKEND_ROOT="$VOX_RELEASE_ROOT/VoxTell"
  verify_native_release
  VOX_REMOTE_MAIN="$(git -C "$VOX_RELEASE_ROOT" ls-remote --exit-code origin refs/heads/main)"
  printf 'installed=%s\nremote=%s\nexport VOX_BACKEND_ROOT=%q\n' "$VOX_CHT_DEPLOYED_SHA" "$VOX_REMOTE_MAIN" "$VOX_BACKEND_ROOT"
  test "$VOX_REMOTE_MAIN" = "$(printf '%s\trefs/heads/main' "$VOX_CHT_DEPLOYED_SHA")"
  exit 0
fi
: "${VOX_BACKEND_ROOT:?填写目标机实际固定VoxTell工程根，须含hc06和voxtell}"
: "${VOX_NATIVE_PY:?填写目标机实际VoxTell环境解释器}"
: "${VOX_MODEL:?填写已有作者权重目录，独立源码目录不包含权重}"
: "${VOX_BANK:?填写已有作者text_embeddings.npz路径}"
VOX_GPU_ID="${VOX_GPU_ID:-2}"
VOX_EXPERIMENT="$VOX_COURSE/experiments/voxtell-imagechd-fold0"
VOX_CONFIG="$VOX_EXPERIMENT/config/voxtell_imagechd.yaml"
VOX_TRAIN="$VOX_EXPERIMENT/train"
SELF="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/$(basename -- "${BASH_SOURCE[0]}")"
[[ "$VOX_CHT_DEPLOYED_SHA" =~ ^[0-9a-f]{40}$ ]]
[[ "$VOX_GPU_ID" =~ ^[0-9]+$|^GPU-[A-Za-z0-9-]+$ ]]
test -x "$VOX_CHT_PY"
"$VOX_CHT_PY" -B -c 'import sys; assert sys.version_info >= (3,11), "CHT前端要求Python>=3.11，不能使用Vox模型Python3.10"'
test -x "$VOX_NATIVE_PY"
test -s "$VOX_MODEL/plans.json"
test -s "$VOX_MODEL/fold_0/checkpoint_final.pth"
test -s "$VOX_BANK"
verify_native_release
export CHD_RUNTIME_DIR="$VOX_EXPERIMENT/runtime" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="$VOX_GPU_ID"
VOX_CODE="$("$VOX_CHT_PY" -B "$VOX_CODE/run.py" --code-info | "$VOX_CHT_PY" -B -c 'import json,sys; d=json.load(sys.stdin); assert d["sha"]==sys.argv[1] and not d["modified"] and d.get("digest"), "需要完整、未修改的已审核代码快照"; print(d["code"])' "$VOX_CHT_DEPLOYED_SHA")"
export VOX_FIXED_CODE="$VOX_CODE"
CMD=("$VOX_CHT_PY" -u -B "$VOX_CODE/run.py" models voxtell)
if [[ "$ACTION" == background-* ]]; then
  STAGE="${ACTION#background-}"
  mkdir -p "$VOX_EXPERIMENT/logs"
  nohup bash "$SELF" "$STAGE" >>"$VOX_EXPERIMENT/logs/$STAGE.log" 2>&1 </dev/null &
  printf 'launcher PID=%s\nlog=%s\n' "$!" "$VOX_EXPERIMENT/logs/$STAGE.log"
  exit 0
fi
mkdir -p "$VOX_EXPERIMENT/logs"
exec 9>"$VOX_EXPERIMENT/logs/experiment.lock"
flock -n 9
printf '%s\n' "$$" >"$VOX_EXPERIMENT/logs/active-launcher.pid"
trap 'VOX_EXIT=$?; printf "EXIT %s rc=%s %s\n" "$ACTION" "$VOX_EXIT" "$(date -Is)"' EXIT
printf 'START %s %s\n' "$ACTION" "$(date -Is)"
case "$ACTION" in
  configure)
    "${CMD[@]}" prepare-imagechd --root "$VOX_SERVER_ROOT" --backend-root "$VOX_BACKEND_ROOT" --model-dir "$VOX_MODEL" --embedding-bank "$VOX_BANK" --python "$VOX_NATIVE_PY" --manifest "$VOX_COURSE/inputs/imagechd_manifest.json" --cohort "$VOX_COURSE/inputs/imagechd_splits.json" --fold 0 --output "$VOX_EXPERIMENT/config" --updates 1000 --learning-rate 0.001 --ram-bytes 34359738368 --vram-bytes 21474836480 --cpu-threads 8
    ;;
  check) "${CMD[@]}" check --config "$VOX_CONFIG" ;;
  author)
    for ROLE in validation test; do
      OUT="$VOX_EXPERIMENT/author-$ROLE"
      "${CMD[@]}" predict --config "$VOX_CONFIG" --role "$ROLE" --output "$OUT" --execute
      "${CMD[@]}" evaluate --config "$VOX_CONFIG" --role "$ROLE" --prediction-dir "$OUT" --output "$VOX_EXPERIMENT/evaluation/author-$ROLE.json"
    done
    ;;
  capacity) "${CMD[@]}" train --config "$VOX_CONFIG" --output "$VOX_TRAIN" --stop-after 1 --execute ;;
  capacity-resume) "${CMD[@]}" train --config "$VOX_CONFIG" --output "$VOX_TRAIN" --resume --stop-after 2 --execute ;;
  train) "${CMD[@]}" train --config "$VOX_CONFIG" --output "$VOX_TRAIN" --execute ;;
  resume) "${CMD[@]}" train --config "$VOX_CONFIG" --output "$VOX_TRAIN" --resume --execute ;;
  finetuned)
    "$VOX_CHT_PY" -B -c 'import json,sys,yaml; c=yaml.safe_load(open(sys.argv[1])); r=json.load(open(sys.argv[2])); assert r["action"]=="train" and not r["technical_stop"] and r["updates"]==c["experiment"]["updates"] and r["sampling_state"]["completed_validation"]==r["updates"] and r["best_score"] is not None, "正式训练与末次完整验证尚未完成"' "$VOX_CONFIG" "$VOX_TRAIN/result.json"
    for ROLE in validation test; do
      OUT="$VOX_EXPERIMENT/finetuned-$ROLE"
      "${CMD[@]}" predict --config "$VOX_CONFIG" --role "$ROLE" --checkpoint "$VOX_TRAIN/checkpoints.json" --output "$OUT" --execute
      "${CMD[@]}" evaluate --config "$VOX_CONFIG" --role "$ROLE" --prediction-dir "$OUT" --output "$VOX_EXPERIMENT/evaluation/finetuned-$ROLE.json"
    done
    ;;
esac
printf 'DONE %s %s\n' "$ACTION" "$(date -Is)"
