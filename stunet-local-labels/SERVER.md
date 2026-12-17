# ImageCHD 服务器 CPU 预测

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
