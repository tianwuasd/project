# 服务器椎骨合并

## 简化入口

普通模式核对十类标签摘要、收据、原图大小、灰度缩放和空间网格。原图摘要取自清单。需要排除同大小、同网格的原图替换时，加 `--verify` 重新计算 CT 摘要。可与 `--check` 合用。复用已有十一类输出、调用 `check_pairing` 或使用原批次命令时仍执行完整配对检查。

```bash
python spine11.py --input "$HEART" --output "$SPINE"
```

输入为含 `predictions.json` 的十类输出目录。默认读取脚本旁的 `spine11.yaml`，可用 `--config 文件路径` 更换。配置内相对路径以 YAML 所在目录为准，输出目录与原图和十类目录分开。加 `--check` 只核配对、摘要和头部，不创建目录或申请资源。

新收据直接使用内嵌清单，旧 XY 收据按摘要在 `manifest_root` 直属的同队列两位编号分片中匹配。原图来自 `image_root` 下对应队列，纯 CT 从收据记录的原路径读取。本地可直接调用 `check_pairing(heart_root, image_root, manifest_root)` 进行只读验收。

## 2026-12-24 科研助手1-2 · 原网格的 TAPVC、AAOCA 分片

使用 `--geometry native-lps-xy --reader-domain hu --manifest MANIFEST --manifest-sha256 SHA --image-root CT_ROOT --heart-root LABEL10_ROOT --output-root LABEL11_ROOT`，并提供独立工作目录、共享资源登记、设备、线程、主存预算、固定归档和离线权重。使用十类预测时的同一份私有清单。仅在对应分片结束，且收据包含完整清单的全部十类结果时运行。

程序检查原图和结果身份、模型、翻转记录、网格与文件摘要。脊柱模型读取原始 LPS 的 HU 体积。十类结果已翻回原网格。椎骨仅在零值背景填入 11，删除新增的 11 后须逐体素还原十类标签。空检出与完全重叠分别登记，供复核。每张标签配一份收据。再运行时使用新的工作目录，只复用合同与读回结果均通过的标签。

2026-12-17 · 先心代码助手1-2 · 原图空间十一类输出

先核同例原图与十类标签收据、间距、方向、强度域及 SHA256。原类别 1–10 顺序为 LV、RV、LA、RA、AO、PA、Myo、SVC、IVC、PV。仅背景可改为 11，冲突保留心脏类别，标准输出记录冲突数量和结果摘要。

## 2026-12-19 先心代码助手1-2 · 单卡和批次

默认保留单例 CPU 入口。服务器批次将单例路径、间距和两项摘要换为 `--manifest "$MANIFEST"`。JSON 数组每行仅含 image、heart、output 三个绝对路径，image_sha256、heart_sha256 和 spacing_xyz。输出父目录须已存在。全批共用 geometry、reader-domain、threads 和下文的服务器资源参数。每次使用新的 work，复用原输出目录。

`--device cuda --prefetch 2` 通过原登记目录等待一张空闲显卡，后台最多两例并行校验、解压及校正 HU。预取使用原资源票据，无法预留时不再提前读取。模型按输入顺序逐例调用 TotalSegmentator，库内重采样和模型加载仍由库处理。预取设 0 可作串行对照。每份 .nii.gz 另有 .nii.receipt.json，复用时逐项核对输入与模型来源、原网格、输出摘要和原十类体素。冲突或不完整时停止。收据含私有路径，仅在受控目录保存。

```bash
python -B spine11.py --image "$CT" --heart "$HEART" --output "$NEW_LABEL" \
  --image-sha256 "$IMAGE_SHA" --heart-sha256 "$HEART_SHA" \
  --geometry "$GEOMETRY" --spacing-xyz "$SX" "$SY" "$SZ" --reader-domain "$DOMAIN" --threads "$CPUS"
```

ImageCHD 用 imagechd-author-lps，按核定作者 XYZ 间距和 LPS 方向，模型使用零原点 diag(-sx,-sy,+sz,1)。强度域为 hu-plus-1024。CHD1282 用 chd1282-native，仅接受已复核的真实毫米头及匹配间距。预测返回后先核工作几何，再按相同数组下标合并并写回原图头，全程不重采样心脏标签。

有已核同一原图的原网格椎骨二值掩膜时，追加 --binary-spine "$MASK" 跳过模型。否则先核定 TotalSegmentator 2.10.0 的许可、模型权重、离线环境和临时目录。使用 CPU 的 total 任务，选择 C1–7、T1–12、L1–5、S1，独立 sacrum 类不并入。hu-plus-1024 输入仅在椎骨模型使用时减去 1024，hu 输入保持。输出目标必须为新的 .nii.gz 文件，另存十类原件。

## 2026-12-17 先心代码助手1-2 · 服务器并行预测

每个病例单独提交原入口，追加以下参数。使用同一份已核定的 3272 cht-src.zip、同一 resources 登记目录、只读权重及独立服务临时目录。WEIGHTS 只含官方版本的 Dataset291 至 295 和 298 六个已核目录。WORK 必须是本任务尚未存在的子目录。禁止共用模型配置、输出文件或临时目录。

```bash
--registry "$COURSE/resources" --vendor "$VENDOR" --work "$WORK" \
--weights "$WEIGHTS" --ram-bytes "$RAM_BYTES" --cpu-offset "$OFFSET"
```

每项申请完整线程和主存额度，保留主机余量，准入后绑定当前进程可用 CPU 列表中的连续位置。例如两项各 16 线程时可选偏移 0 和 16，须先确认允许列表相同且有足够核心。亲和性限制进程和后续子进程的运行范围，不代表独占物理核心。主存申请由原 CHT 管理，第三方模型调用内部没有逐块暂停或强制内存上限。保留原分辨率和模型调用参数。并行前后均使用同一解释器、依赖版本、权重和输入摘要。

单例对照可追加 --reference-label "$SERIAL_LABEL" --reference-spine-sha256 "$SERIAL_MASK_SHA"。批次对照先用 --prefetch 0，再用 --prefetch 2。两份清单仅改变输出路径，两个任务使用独立工作目录，串行提交。逐例核对收据的输入、权重、工作几何、spine_sha256（原网格、F 顺序）、椎骨体素数和 output_sha256。相同输出摘要可确认压缩文件内容一致。摘要不同则暂停，另行核对原图空间体素，不自动重试。记录各批墙钟时间、CPU 秒数和可用的服务峰值，未通过不转全量。
