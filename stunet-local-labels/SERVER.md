# ImageCHD 服务器预测

2026-12-19 · 先心代码助手1-2 · 单卡预取

在服务器单卡命令中加 `--prefetch 2`。默认 0 表示顺序准备，1 表示预取一例，2 最多并行准备两例。主进程按清单顺序使用同一个模型，预处理按实际线程与内存额度缩减并发，逐块申请原会话内存。每例占用独立的 prefetch-序号 子目录，写出核验后释放。磁盘按当前病例加最多两例准备的峰值核算。已有有效收据的病例直接核验，不进入队列。preprocessing_seconds 包含后台准备时间，prefetch_wait_seconds 表示前台等待时间，重叠时段不能相加。

2026-12-19 · 先心代码助手1-2 · 单卡预测

在原服务器命令中使用 `--device cuda`，保留共享 `--registry`、原图、线程和主存参数。沙盒外层加 `--gpu --cuda-proc`。原调度等待一张空闲卡并按 UUID 登记，预测进程仅使用该卡，FP32、关闭 TF32、每次一个窗口。CPU 与 GPU 结果可能有浮点差异。新批次使用独立工作及输出目录，--case 仅列经原收据和标签核验后仍缺少的病例，跨目录不会自动去重。

2026-12-17 · 先心代码助手1-2 · 服务器并发和逐体素核验

服务器按实际形状计算累加、计数和原图标签数组的空间。原资源会话的可用额度须同时容纳这些数组、整幅 FP32 输入和额外工作空间（1 GiB、四个分块、三份原图标签三者取最大值）。数组预留成功后使用内存，否则在预测开始前选择原磁盘分块。固定 FP32、分块大小、滑窗顺序、权重和插值方法。predictions.json 的 windows_working_set 记录 storage、array_bytes、各阶段完成数和耗时。

并行时每个进程使用独立的 --work、--output 和不同的 --case 名单，统一指向同一 --registry。每个进程只加载一次模型，连续处理分给它的病例。按实获容量与每小时完成例数调整进程数。禁止两个进程共用输出目录。单例验收在全新目录加 --reference-label 指向原 CPU 同名标签，保存前逐体素核对还原结果和原图几何。--compare-image 同时检查输入变换。两项均通过后才记录对照文件摘要。

2026-12-17 · 先心代码助手1-2 · Linux CPU 入口

使用经过核定的 CHT 环境和已核验的 3272 源码归档，导出字节须与 predict.py 固定摘要一致。将模型目录、归档、原图和经核定的私有清单作为只读输入。清单摘要从独立审核记录取得。原图根下文件名应与清单中的文件名一致。

只读预检命令仅读取清单、输入头、资源信息和检查点属性。--prepared 指向已有描述，仅用于寻找原图，也可换成 --image-root 指定原图根。预检中的磁盘可用量属于原图所在卷。

```bash
python -B predict.py --inspect --vendor "$VENDOR" --assets "$MODEL" --inputs "$INPUTS" \
  --inputs-sha256 "$INPUT_SHA" --prepared "$PREPARED" --case "$CASE"
```

```bash
python -B predict.py --device cpu --vendor "$VENDOR" --assets "$MODEL" \
  --inputs "$INPUTS" --inputs-sha256 "$INPUT_SHA" --image-root "$IMAGES" \
  --registry "$COURSE/resources" --work "$WORK" --output "$LABELS10" \
  --threads "$CPUS" --ram-bytes "$RAM_BYTES" --case "$CASE" \
  --trusted-server-checkpoint --compare-image
```

单例验收时比较整图和分块结果，要求图像、几何一致。正式预测去掉 --compare-image，逐个重复 --case 指定已批准病例。只向固定的受信任模型传递检查点信任选项。仅做图像预处理，按非零外接框裁剪，保留原强度域、作者间距、FP32、原窗和恢复方法。模型只加载一次，逐例关闭工作映射。输出为原始网格的十类标签和 predictions.json，保留收据供后续校验及跳过已完成病例。异常残留需核实归属后处理。

--threads 是请求上限。原 ResourceSession 在共享登记目录申请 CPU 和内存，按实获线程运行，主机和控制组保留余量。--ram-bytes 是调度申请量，硬限制由启动环境提供。临时空间需按最大单例核定，概率及计数映射至少每个工作体素 48 字节，另计原图解压、工作图像、插值系数及原网格输出。工作目录和标签目录必须独立。
