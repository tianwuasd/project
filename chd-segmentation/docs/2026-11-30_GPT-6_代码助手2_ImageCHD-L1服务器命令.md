# 2026-11-30_GPT-6_代码助手2_ImageCHD-L1服务器命令

日期：2026-11-30，Asia/Shanghai。模型：GPT-6；身份：代码助手2。目标：沿用ImageCHD r2基座及原分组、原离线输入，训练独立Q3-A L1定位器与局部模型。以下由用户在服务器执行；本轮未登录服务器。

## 更新与环境

```bash
set -euo pipefail
: "${CHD_SERVER_ROOT:?请设置服务器项目根目录}"
REPO="$CHD_SERVER_ROOT/code"
CODE="$REPO/chd-segmentation"
COURSE="$CHD_SERVER_ROOT/course/chd-segmentation"
PY="$CHD_SERVER_ROOT/env/chd-segmentation/bin/python"
R2CFG="$COURSE/configs/ImageCHD-Q-R2_fold0"
R2RUN="$COURSE/runs/ImageCHD-Q-R2_fold0"
CFG="$COURSE/configs/ImageCHD-Q3-A-L1_fold0/l1.json"
RUN="$COURSE/runs/ImageCHD-Q3-A-L1_fold0"
PREPARED="$R2CFG/prepared.json"
TARGET=$(git -C "$REPO" ls-remote https://github.com/tianwuasd/project.git refs/heads/main | cut -f1)
test -n "$TARGET"
"$PY" -B "$CODE/update.py" --repo "$REPO" --runtime "$COURSE" --sha "$TARGET"
test "$(git -C "$REPO" ls-remote https://github.com/tianwuasd/project.git refs/heads/main | cut -f1)" = "$TARGET"
env -u CHD_CODE_SNAPSHOT CHD_RUNTIME_DIR="$COURSE" "$PY" -B "$CODE/run.py" --code-info
"$PY" -m pip install -e "$CODE[q3]"
```

复核code-info显示的SHA为本次TARGET。若官方main在更新中变化，已安装目标保留有效，先核实新提交再更新。已有任务继续使用其冻结代码；此处仅为新L1任务准备入口。环境安装仅补项目声明依赖，不复制本机环境。

## 配置与训练

下面首次生成一份独立配置；再次运行时直接引用现有配置，生成器拒绝覆盖它。`local.json` 为r2既有配置，`base/best.pt` 为该任务已经选好的完整基座检查点。接入要求正式ImageCHD、相同A/B/C/D、离线配方及来源，局部阶段再次核对基座实际检查点；不能把普通r2定位器传给新L1。

```bash
test -s "$R2CFG/local.json"
test -s "$PREPARED"
test -s "$R2RUN/base/best.pt"
env -u CHD_CODE_SNAPSHOT CHD_RUNTIME_DIR="$COURSE" "$PY" -B "$CODE/run.py" models configure-q3-l1 \
  --r2-config "$R2CFG/local.json" --prepared "$PREPARED" \
  --base-checkpoint "$R2RUN/base/best.pt" --run-dir "$RUN" --output "$CFG"
```

建议在tmux会话内按顺序执行下面两条前台命令；第一条正常结束并有 `localizer/best.pt` 后执行第二条。基座直接冻结引用，不运行base阶段。GPU数量继承r2配置及允许设备范围；下列命令保持不共享他人正在使用的卡。

```bash
env -u CHD_CODE_SNAPSHOT CHD_RUNTIME_DIR="$COURSE" "$PY" -u -B "$CODE/run.py" models train \
  --config "$CFG" --prepared "$PREPARED" --stage localizer \
  --epochs 5 --updates-per-epoch 250 --no-share-gpu --wait-seconds forever
test -s "$RUN/localizer/best.pt"
env -u CHD_CODE_SNAPSHOT CHD_RUNTIME_DIR="$COURSE" "$PY" -u -B "$CODE/run.py" models train \
  --config "$CFG" --prepared "$PREPARED" --stage local \
  --epochs 20 --updates-per-epoch 250 --no-share-gpu --wait-seconds forever
```

续训在对应阶段命令后加 `--resume`，保留原配置和预算。定位器1250次、局部5000次更新；epoch表示每250次全局更新。运行目录中的latest/best检查点及日志由各阶段管理。

局部训练完成后，可对一个明确病例执行预测：

```bash
CASE=填写需要预测的病例编号
env -u CHD_CODE_SNAPSHOT CHD_RUNTIME_DIR="$COURSE" "$PY" -u -B "$CODE/run.py" models predict \
  --config "$CFG" --prepared "$PREPARED" --checkpoint "$RUN/local/best.pt" \
  --case "$CASE" --output "$COURSE/predictions/ImageCHD-Q3-A-L1_fold0/$CASE" --no-share-gpu
```

## 手动迁移与科学边界

新增手动迁移文件为零。源码及模板走Git；配置在服务器由既有r2配置生成；原prepared描述、数组、q_groups及r2基座直接引用服务器现有路径。新定位器和局部权重在服务器训练产生。本机短测权重、缓存和快照均已删除，不迁移。独立人工地标/血管参考默认不启用，因此不要求迁移；以后使用人工参考时须按新实验登记。

ImageCHD原生8类映射到统一11通道；缺少PV/SVC/IVC及逐例未知MYO只进入允许类别集合，不伪装成阴性。默认地标任务0/1/4；未训练任务2/3/5无候选名额。推理依据冻结配置，不读取当前病例GT决定通道。内部11通道的缺标类别概率按普通Q约定投影至原生背景，分块导出8类。沿用r2原病例分组；病例单位输入不声称独立患者身份。CHD1282保留原1174患者、393/197/128/456四组及原配方。

2026-11-30局部验收：两例真实32³区域，CPU两次更新及新进程模型/优化器/Torch RNG恢复通过；候选JSON、未知监督、8类投影、具名CHD1282转换、编码往返、局部上下文投影和概率头通过。35.428秒，更新2.037/0.859秒，进程峰值约832/830MiB；清理380份29431594字节，测试根不存在。未加载服务器r2基座；配置生成器的服务器文件组合、完整生产CLI训练/预测、完整局部128³前向、CT、CUDA/NCCL、多卡和正式效果未验收。后续两行生产预测资源会话接入为源码调用修复，未追加模型测试。

## 助手1-2问题核对

| 项目 | Q3实际路径与结论 |
|---|---|
| int64写JSON | 普通Q故障来自SlabWriter，Q3未调用该入口；main的该项修复保持。L1候选转Python float/int，已用两例真实候选执行标准json.dumps通过。 |
| CPU误用显存预算 | Q3的CPU池化通过公共preparation登记主存，独立wait_device仅CUDA查询显存；保留设备类型分支。两例CPU通过，CUDA未测。 |
| 资源恢复 | 共享workflow已有resource_mode存取，Q3独立字段随机重放及pending验证继续保留；本轮组件仅实测Torch RNG/模型/优化器，未冒充完整CLI恢复。 |
| 滑窗与磁盘 | Q3继续采用既有window_batch=1和受控工作区；ImageCHD最终11→8投影按工作区块处理，避免整例投影副本。小组件通过，完整磁盘吞吐未测。 |
| Q3预测资源会话 | 生产预测只设置training_guard，Q3工作区却使用guard；现同时传入guard，避免首次预测访问资源会话失败。 |
| 每更新收集检查点状态 | 父main已有的行为，本轮未修改；完整网络性能未测，不给出提速承诺。 |
