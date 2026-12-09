#!/usr/bin/env bash
# 2026-12-06｜模型未提供｜代码助手3｜ImageCHD固定源码安装、双环境检查与可复用预测。
set -euo pipefail
ACTION="${1:-help}"
if [[ "$ACTION" == help ]]; then
  printf '%s\n' 'install-native | configure | repair-config | check | author | capacity | capacity-resume | train | resume | finetuned | status | background-author | background-train | background-resume'
  exit 0
fi
case "$ACTION" in
  install-native|configure|repair-config|check|author|capacity|capacity-resume|train|resume|finetuned|status|background-author|background-train|background-resume) ;;
  *) printf '未知动作：%s\n' "$ACTION" >&2; exit 64 ;;
esac
VOX_SERVER_ROOT="${VOX_SERVER_ROOT:-/data4/zhangruichen}"
VOX_WORLD_SIZE="${VOX_WORLD_SIZE:-1}"
[[ "$VOX_WORLD_SIZE" == 1 || "$VOX_WORLD_SIZE" == 2 ]]
VOX_RECIPE_DIR=voxtell-imagechd-fold0-bf16-ampere-v1
if [[ "$VOX_WORLD_SIZE" == 2 ]]; then
  VOX_RECIPE_DIR=voxtell-imagechd-fold0-bf16-ddp2-v1
fi
VOX_EXPERIMENT="$(realpath -m -- "${VOX_EXPERIMENT:-$VOX_SERVER_ROOT/course/chd-segmentation/experiments/$VOX_RECIPE_DIR}")"
[[ "$VOX_EXPERIMENT" == "$(realpath -m -- "$VOX_SERVER_ROOT/course/chd-segmentation/experiments")/"* ]]
export VOX_EXPERIMENT
export VOX_WORLD_SIZE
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
: "${VOX_CHT_DEPLOYED_SHA:?填写已审核部署的完整提交SHA}"
[[ "$VOX_CHT_DEPLOYED_SHA" =~ ^[0-9a-f]{40}$ ]]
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
  VOX_RELEASE_PARENT="$VOX_SERVER_ROOT/code-releases"
  VOX_RELEASE_ROOT="$VOX_RELEASE_PARENT/cht-voxtell-$VOX_CHT_DEPLOYED_SHA"
  test ! -e "$VOX_RELEASE_ROOT"
  test ! -L "$VOX_RELEASE_ROOT"
  mkdir -p "$VOX_RELEASE_PARENT"
  VOX_OWN_RELEASE=false
  cleanup_install() {
    local rc=$?
    if [[ "$rc" -ne 0 && "$VOX_OWN_RELEASE" == true ]]; then
      test ! -L "$VOX_RELEASE_ROOT"
      test "$(realpath "$VOX_RELEASE_ROOT")" = "$(realpath "$VOX_RELEASE_PARENT")/cht-voxtell-$VOX_CHT_DEPLOYED_SHA"
      rm -rf -- "$VOX_RELEASE_ROOT"
    fi
    exit "$rc"
  }
  trap cleanup_install EXIT
  mkdir "$VOX_RELEASE_ROOT"
  VOX_OWN_RELEASE=true
  git init -q "$VOX_RELEASE_ROOT"
  git -C "$VOX_RELEASE_ROOT" config core.autocrlf false
  git -C "$VOX_RELEASE_ROOT" sparse-checkout set --cone VoxTell
  VOX_LOCAL_REPO="$VOX_SERVER_ROOT/code"
  if [[ -d "$VOX_LOCAL_REPO" ]] &&
      GIT_NO_LAZY_FETCH=1 git -C "$VOX_LOCAL_REPO" cat-file -e "$VOX_CHT_DEPLOYED_SHA^{commit}" &&
      GIT_NO_LAZY_FETCH=1 git -C "$VOX_LOCAL_REPO" archive --format=tar "$VOX_CHT_DEPLOYED_SHA" VoxTell >/dev/null; then
    git -C "$VOX_RELEASE_ROOT" remote add origin "$VOX_LOCAL_REPO"
    # 仅本次只读upload-pack启用filter；不改源仓库配置，不索取其他项目blob。
    git -C "$VOX_RELEASE_ROOT" config remote.origin.uploadpack 'git -c uploadpack.allowFilter=true -c uploadpack.allowAnySHA1InWant=true upload-pack'
    git -C "$VOX_RELEASE_ROOT" config remote.origin.promisor true
    git -C "$VOX_RELEASE_ROOT" config remote.origin.partialclonefilter blob:none
    git -C "$VOX_RELEASE_ROOT" fetch --depth=1 --filter=blob:none origin "$VOX_CHT_DEPLOYED_SHA"
    VOX_INSTALL_SOURCE=local-complete-objects
  else
    VOX_GIT_URL="${VOX_GIT_URL:-https://github.com/tianwuasd/project.git}"
    [[ "$VOX_GIT_URL" == https://* && "$VOX_GIT_URL" != *$'\n'* && "$VOX_GIT_URL" != *$'\r'* ]]
    git -C "$VOX_RELEASE_ROOT" remote add origin "$VOX_GIT_URL"
    git -C "$VOX_RELEASE_ROOT" config remote.origin.promisor true
    git -C "$VOX_RELEASE_ROOT" config remote.origin.partialclonefilter blob:none
    git -C "$VOX_RELEASE_ROOT" fetch --depth=1 --filter=blob:none origin "$VOX_CHT_DEPLOYED_SHA"
    VOX_INSTALL_SOURCE=remote-fixed-commit
  fi
  test "$(git -C "$VOX_RELEASE_ROOT" rev-parse FETCH_HEAD)" = "$VOX_CHT_DEPLOYED_SHA"
  git -C "$VOX_RELEASE_ROOT" checkout --detach "$VOX_CHT_DEPLOYED_SHA"
  VOX_BACKEND_ROOT="$VOX_RELEASE_ROOT/VoxTell"
  verify_native_release
  printf 'installed=%s\nsource=%s\nexport VOX_BACKEND_ROOT=%q\n' "$VOX_CHT_DEPLOYED_SHA" "$VOX_INSTALL_SOURCE" "$VOX_BACKEND_ROOT"
  trap - EXIT
  exit 0
fi
: "${VOX_BACKEND_ROOT:?填写含hc06和voxtell的固定原生源码根}"
: "${VOX_NATIVE_PY:?填写VoxTell模型环境解释器}"
: "${VOX_MODEL:?填写已有作者权重目录}"
: "${VOX_BANK:?填写已有作者text_embeddings.npz}"
VOX_GPU_ID="${VOX_GPU_ID:-2}"
if [[ "$VOX_WORLD_SIZE" == 2 ]]; then
  VOX_GPU_IDS="${VOX_GPU_IDS:-auto}"
  if [[ "$VOX_GPU_IDS" != auto ]]; then
    IFS=',' read -r -a VOX_DEVICES <<< "$VOX_GPU_IDS"
    [[ "${#VOX_DEVICES[@]}" == 2 && "${VOX_DEVICES[0]}" != "${VOX_DEVICES[1]}" ]]
    for DEVICE in "${VOX_DEVICES[@]}"; do
      [[ "$DEVICE" =~ ^[0-9]+$|^GPU-[A-Za-z0-9-]+$ ]]
    done
  fi
  export VOX_GPU_IDS
else
  [[ "$VOX_GPU_ID" =~ ^[0-9]+$|^GPU-[A-Za-z0-9-]+$ ]]
  VOX_GPU_IDS="$VOX_GPU_ID"
fi
VOX_CONFIG="$VOX_EXPERIMENT/config/voxtell_imagechd.yaml"
SELF="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/$(basename -- "${BASH_SOURCE[0]}")"
test -x "$VOX_CHT_PY"
"$VOX_CHT_PY" -B -c 'import sys; assert sys.version_info >= (3,11), "CHT前端及评价要求Python>=3.11"'
test -x "$VOX_NATIVE_PY"
test -s "$VOX_MODEL/plans.json"
test -s "$VOX_MODEL/fold_0/checkpoint_final.pth"
test -s "$VOX_BANK"
verify_native_release
export CHD_RUNTIME_DIR="$VOX_EXPERIMENT/runtime" PYTHONDONTWRITEBYTECODE=1
if [[ "$VOX_GPU_IDS" == auto ]]; then
  unset CUDA_VISIBLE_DEVICES
else
  export CUDA_VISIBLE_DEVICES="$VOX_GPU_IDS"
fi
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
# check会在实际VOX_NATIVE_PY子进程中核Python/Torch、全部依赖和设备，不加载模型。
if [[ "$ACTION" != configure ]]; then
  "$VOX_CHT_PY" -B -c 'import sys,yaml; c=yaml.safe_load(open(sys.argv[1])); assert c.get("experiment",{}).get("distributed",{}).get("world_size",1)==int(sys.argv[2]), "脚本world与原配置不同；使用独立实验目录，不能跨world恢复"' "$VOX_CONFIG" "$VOX_WORLD_SIZE"
fi
if [[ "$ACTION" != configure && "$ACTION" != check && "$ACTION" != repair-config ]]; then
  "${CMD[@]}" check --config "$VOX_CONFIG"
fi
case "$ACTION" in
  repair-config)
    # 当前shell已持有experiment.lock，Python仍核验生产运行锁和已有训练产物。
    "${CMD[@]}" repair-config --config "$VOX_CONFIG" --python "$VOX_NATIVE_PY" --backend-root "$VOX_BACKEND_ROOT" --launcher-lock-fd 9
    "${CMD[@]}" check --config "$VOX_CONFIG"
    ;;
  configure)
    "${CMD[@]}" prepare-imagechd --root "$VOX_SERVER_ROOT" --backend-root "$VOX_BACKEND_ROOT" --model-dir "$VOX_MODEL" --embedding-bank "$VOX_BANK" --python "$VOX_NATIVE_PY" --manifest "$VOX_COURSE/inputs/imagechd_manifest.json" --cohort "$VOX_COURSE/inputs/imagechd_splits.json" --fold 0 --output "$VOX_EXPERIMENT/config" --updates 1000 --learning-rate 0.001 --precision bf16 --world-size "$VOX_WORLD_SIZE" --ram-bytes "$((51539607552 * VOX_WORLD_SIZE))" --vram-bytes 17179869184 --cpu-threads "$((16 * VOX_WORLD_SIZE))"
    "${CMD[@]}" check --config "$VOX_CONFIG"
    ;;
  check) "${CMD[@]}" check --config "$VOX_CONFIG" ;;
  author)
    for ROLE in validation test; do
      OUT="$VOX_EXPERIMENT/author-$ROLE"
      if [[ -f "$OUT/summary.json" ]]; then
        "${CMD[@]}" verify-predictions --config "$VOX_CONFIG" --role "$ROLE" --prediction-dir "$OUT"
      else
        "${CMD[@]}" predict --config "$VOX_CONFIG" --role "$ROLE" --output "$OUT" --execute
      fi
      "${CMD[@]}" evaluate --config "$VOX_CONFIG" --role "$ROLE" --prediction-dir "$OUT" --output "$VOX_EXPERIMENT/evaluation/author-$ROLE.json"
    done
    ;;
  capacity) exec "${CMD[@]}" train --config "$VOX_CONFIG" --output "$VOX_TRAIN" --stop-after 1 --execute ;;
  capacity-resume) exec "${CMD[@]}" train --config "$VOX_CONFIG" --output "$VOX_TRAIN" --resume --stop-after 2 --execute ;;
  train) exec "${CMD[@]}" train --config "$VOX_CONFIG" --output "$VOX_TRAIN" --execute ;;
  resume) exec "${CMD[@]}" train --config "$VOX_CONFIG" --output "$VOX_TRAIN" --resume --execute ;;
  finetuned)
    "$VOX_CHT_PY" -B -c 'import json,sys,yaml; c=yaml.safe_load(open(sys.argv[1])); r=json.load(open(sys.argv[2])); assert r["action"]=="train" and not r["technical_stop"] and r["updates"]==c["experiment"]["updates"] and r["sampling_state"]["completed_validation"]==r["updates"] and r["best_score"] is not None, "正式训练与末次完整验证尚未完成"' "$VOX_CONFIG" "$VOX_TRAIN/result.json"
    for ROLE in validation test; do
      OUT="$VOX_EXPERIMENT/finetuned-$ROLE"
      if [[ -f "$OUT/summary.json" ]]; then
        "${CMD[@]}" verify-predictions --config "$VOX_CONFIG" --role "$ROLE" --prediction-dir "$OUT" --checkpoint "$VOX_TRAIN/checkpoints.json"
      else
        "${CMD[@]}" predict --config "$VOX_CONFIG" --role "$ROLE" --checkpoint "$VOX_TRAIN/checkpoints.json" --output "$OUT" --execute
      fi
      "${CMD[@]}" evaluate --config "$VOX_CONFIG" --role "$ROLE" --prediction-dir "$OUT" --output "$VOX_EXPERIMENT/evaluation/finetuned-$ROLE.json"
    done
    ;;
esac
printf 'DONE %s %s\n' "$ACTION" "$(date -Is)"
