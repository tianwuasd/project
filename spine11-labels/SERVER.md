# 服务器椎骨合并

2026-12-17 · 先心代码助手1-2 · 原图空间十一类输出

仅在已批准的 CPU 环境与资源配额下逐例执行。先核同例原图与十类标签收据、间距、方向、强度域及 SHA256。原类别 1–10 顺序为 LV、RV、LA、RA、AO、PA、Myo、SVC、IVC、PV。仅背景可改为 11，冲突保留心脏类别，标准输出记录冲突数量和结果摘要。

```bash
python -B spine11.py --image "$CT" --heart "$HEART" --output "$NEW_LABEL" \
  --image-sha256 "$IMAGE_SHA" --heart-sha256 "$HEART_SHA" \
  --geometry "$GEOMETRY" --spacing-xyz "$SX" "$SY" "$SZ" --reader-domain "$DOMAIN" --threads "$CPUS"
```

ImageCHD 用 imagechd-author-lps，按核定作者 XYZ 间距和 LPS 方向，模型使用零原点 diag(-sx,-sy,+sz,1)。强度域为 hu-plus-1024。CHD1282 用 chd1282-native，仅接受已复核的真实毫米头及匹配间距。预测返回后先核工作几何，再按相同数组下标合并并写回原图头，全程不重采样心脏标签。

有已核同一原图的原网格椎骨二值掩膜时，追加 --binary-spine "$MASK" 跳过模型。否则先核定 TotalSegmentator 2.10.0 的许可、模型权重、离线环境和临时目录；该库可能下载权重或创建缓存，未获准前不得运行。使用 CPU 的 total 任务，选择 C1–7、T1–12、L1–5、S1，独立 sacrum 类不并入。hu-plus-1024 输入仅在椎骨模型使用时减去 1024，hu 输入保持。输出目标必须为新的 .nii.gz 文件，另存十类原件。线程和主存需由外层作业限制，当前入口不申请独立的 CHT 调度额度。
