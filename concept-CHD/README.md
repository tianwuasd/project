# concept-CHD

2026-12-18 · 先心代码助手1-2（设计、集成与评审）、3（数据）、4（模型与损失）

研究用途。E1 只用 CT。E3 在概念预测之前加入分割测量及其有效标记。两组共享冻结图文编码、提示词、患者划分和两阶段监督。目标是测量显式分割信息在同一概念瓶颈下的增益。输出是未校准研究分数。

## 入口与准备

Python 3.11，核心依赖见 requirements.txt。编码另需与本地权重匹配的 [CT-CLIP 官方仓库](https://github.com/ibrahimethemhamamci/CT-CLIP) 中的 ct_clip、transformer_maskgit、transformers 及其相应依赖。按 [官方零样本配置](https://github.com/ibrahimethemhamamci/CT-CLIP/blob/main/scripts/run_zero_shot.py) 使用 CTViT 与 CXR-BERT-specialized，保留原权重的 512 维共同空间。显式提供本地 BERT 目录及原始 CTCLIP state_dict。官方构造器还会按 microsoft/BiomedVLP-CXR-BERT-specialized 查找分词器，须预先准备相同版本的离线缓存。未随项目提供权重、影像、患者表或具体疾病覆盖结论。

以下 Bash 命令从本目录执行，路径变量指向使用者审核过的本地输入。写入目录由使用者指定。编码、训练和评价需分别安排算力与产物空间。

```bash
base=(--labels "$LABELS" --run "$SPLIT_RUN")
python -B run.py audit "${base[@]}"
python -B run.py audit "${base[@]}" --experiment E3 --features volumes.csv
python -B check.py "${base[@]}"
python -B run.py encode "${base[@]}" --images "$IMAGES" --weights "$WEIGHTS" --bert "$BERT" --encoder-version "$CTCLIP_REV" --cache "$CACHE" --auto --threads 16 --gpus 2 --prefetch 2
e1=("${base[@]}" --experiment E1 --cache "$CACHE" --output "$OUT1")
e3=("${base[@]}" --experiment E3 --features volumes.csv --cache "$CACHE" --output "$OUT3")
python -B run.py train "${e1[@]}" --phase concept
python -B run.py train "${e3[@]}" --phase concept
python -B run.py train "${e1[@]}" --phase disease --coverage "$COVERAGE"
python -B run.py train "${e3[@]}" --phase disease --coverage "$COVERAGE"
python -B run.py evaluate "${e1[@]}" --coverage "$COVERAGE" --report "$REPORT1"
python -B run.py evaluate "${e3[@]}" --coverage "$COVERAGE" --automatic "$AUTOMATIC" --report "$REPORT3"
```

## 输入合同

- LABELS 指向 cases.csv、imaging_concepts.csv、mathematical_concepts.csv、disease_labels.csv、feature_dictionary.xlsx、Q3_agent_02_CC.csv、Q3_agent_02_CY.csv、Q3_agent_02_YY.csv 所在目录。E3 另需 auxiliary_features.csv。列名和顺序以 data.py 为准。SPLIT_RUN 是含 prepared.manifest.cases 的冻结划分 JSON。训练 688 扫描、684 组，验证 128，测试 456。保留原验证、测试角色，新增扫描排除同组留出者及层数冲突。subject_group 是现有分组索引，跨来源同一性仍需审核。
- IMAGES 的 CSV 表头为 `scan_id,path,sx,sy,sz,offset,orientation_checked,sha256`，扫描集合须与入组索引一致。逐行填写已核定为相同轴向和左右约定的三维 NIfTI 路径、XYZ 毫米间距、读取缩放后的强度偏移、人工核定标记 yes 和原文件 SHA-256。原 CHD1282 偏移填 1024，已经是 HU 才填 0。程序不猜测方向，不重复扣除偏移。参照[官方影像预处理](https://github.com/ibrahimethemhamamci/CT-CLIP/blob/main/scripts/data_inference_nii.py)，裁剪至 ±1000 HU、按 ZXY 重采样至 1.5/0.75/0.75 mm、除以 1000 后中心裁剪或填充到 240×480×480。需人工确认心脏覆盖。
- 影像和文本各编码一次，冻结温度取训练尺度的倒数。缓存包含每扫描一个向量、text.pt 和最终 index.json，使用扫描顺序、提示词、文件摘要和编码来源校验。中断未完成的缓存不进入训练。两组必须复用同一份完整缓存。
- COVERAGE 表头 `scan_id,disease_id`，每行表示该扫描的诊断记录经审核确实覆盖该病种。仅在可靠匹配且有目标病种的候选记录中采用明确阳性 1、审核覆盖的未提及病种 0.2 权重。其余权重为零。训练中缺任一类的病种关闭；没有合格疾病列时拒绝疾病训练。579 次扫描仅是候选，弱阳性独立取样。
- E3 的 volumes.csv 选取五个解剖总体积，作为可核对的候选配置。扩展时需按公式审核整组特征，禁止能复原 M 答案的阈值、分子分母或等价组合。程序核对白名单、Auxiliary 数值类型、训练有效率至少 90% 和非常量。训练患者等权估计均值和标准差，缺失填标准化零并附有效标记。
- AUTOMATIC 表头为 `scan_id,source,checkpoint_sha256,geometry_checked,held_out,status` 后追加与特征名单顺序相同的 F 编号。每条测试扫描恰好一行。来源 automatic，成功状态 ok、空间核验 yes，失败状态 failed。held_out=yes 表示已审核分割模型训练和选模均未使用测试患者，定位不使用测试真值。代码核验声明格式，不能独立证明来源。训练及开发验证使用人工测量，正式 E3 输入只取自动测量。全缺失和失败扫描单列，禁止用人工数据替换。比较时在 E1 中按相同成功扫描及可评价列配对，同时单报总体覆盖率。

## 两阶段训练与解释

1. 影像投影单位阵初始化，E3 数值和有效标记两块从零开始，等价于拼接后线性投影。每个概念的肯定、否定提示相似度差除以温度得到 s。概念传播后 r = s + 0.25 sigmoid(s) CC，p = sigmoid(r)。CC 及 YY 对角线关闭，只有允许边有可训练增量。默认允许通过质量审核且训练正负各至少五患者组的 M 传出，医学弱阳性目标可接收。原 CC、CY 先验可能全部被屏蔽，开放零边仍能学习。需要独立审核医学概念来源后才能扩大传播范围。
2. 第一阶段仅优化投影和 CC。M 按列对患者加权掩码 BCE 求平均，English_GT 全部 277 条阳性在 r 上独立归一化，系数 0.1。未知不补阴性。打印验证医学概念平均分以监测整体抬高。可用 --keep 0.01 在 CC 前约束语义偏移。--groups 指向已审核的 disease_id,concept_id,low,high,evidence CSV，按训练病组完整计算区间外平方损失，系数 0.1，与逐批方案分开计时。此模式需提供覆盖审核，按全批每轮一次更新。涉及诊断分组的结果仅作探索，未实现折外拟合，不据此宣称独立概念识别能力。
3. 第二阶段恢复验证集 M 宏平均 AP 最优的概念参数并冻结。仅学习 CY、YY 增量和疾病偏置。u = detach(p) CY + b，q = u + 0.25 sigmoid(u) YY。按病种对 q 计算加权 BCEWithLogits，以验证损失选择最佳状态。两个阶段分别在开放的非零先验边上施加 0.001 均方偏移惩罚。使用独立 AdamW、余弦学习率，默认每阶段最多 100 轮、批量 32、早停 15。计划参数尚未实测优化。
4. 输出目录须分组独立，单写者。每轮完成后替换本任务 latest，保存优化器、调度器、打乱生成器和更新计数，同配置加 --resume 从上轮完成处继续。验证只用于选模。保持相同源码、训练设置、输入与缓存，评价时重复所用非默认参数。两阶段可单独调用，也可直接使用 --phase both。
5. 评价 JSON 保存 s0、s、r、p、关系矩阵、疾病偏置、初始 logits 和启用病种分数。每个概念对初始疾病分数的贡献为 p_i CY_ij，后续疾病贡献为 0.25 sigmoid(u_i) YY_ij。该分解不代表因果。数学概念以规则为参考，疾病指标只表示与诊断记录的一致性。涉及患者的输出不得公开。

## 运行边界与验收

2026-12-19 · 先心代码助手1-2 · 编码流水线和缓存复用

- GPU 编码启用调度时默认每卡预取 2 例，`--prefetch 0` 关闭，1 至 4 指定上限。每卡只加载一个编码器。CPU 校验文件并并行预处理，GPU 按该卡原分片顺序逐例编码。预处理和前台计算共享分配到的线程数，线程不足时减少并发。主机或可见 cgroup 余量紧张时先消费已准备的病例，队列空后等待。内存估算用于控制预取，不能保证所有进程同时申请时仍有足够内存。
- 再次运行 encode 时，先核验扫描顺序、提示、影像清单摘要、权重与 BERT 摘要、编码版本和整套缓存文件。兼容 362a118d 的编码格式。匹配时不加载编码模型、不申请显卡、不重读 CT 体素。影像清单应对应不可变原图，替换影像须先更新清单。目录不完整或来源不一致会停止，原件保留。E1 与 E3 训练直接使用同一份完整缓存。
- 移除 acceleration 时同时省略预取和调度参数，仍能顺序编码和复用缓存。

- 默认 CPU。用 `--threads 16` 申请整项任务的 16 个 CPU 计算线程，四个入口均支持。该参数自动启用 acceleration。单进程训练与评价使用全部申请量。编码按扫描分片，每个进程至少一个线程，余数从首个进程开始分配，例如 `--threads 17 --gpus 2` 分配 9 和 8。线程数控制 PyTorch 和已加载的 BLAS 线程池，辅助线程另计。
- 调度检查 CPU 亲和性、近期空闲量和可见 cgroup v2 配额。Linux 写入任务为手动申请的 CPU 和已选 GPU 持有文件锁。默认锁目录为 `~/.local/state/concept-CHD`。沙盒的各次运行请传相同的 `--lock-dir`，选用 course 下可写的共享路径。只读 audit 仅检查余量，不建锁。其他项目不受这些锁约束。
- `--gpus 1` 至 `--gpus 4` 选择卡数，`--devices 0 2` 指定两张可见逻辑卡。Linux 调度通过驱动 UUID 和 NVML 检查空闲卡。不指定线程时可用 `--auto` 自动计算线程数。CPU、内存或空闲卡不足时释放本轮临时申请，每 30 秒重查，默认持续等待。`--wait 20` 限制单次等待，外层服务超时独立生效。准入、每例编码和每轮训练前要求主机及可见 cgroup 至少 5% 可用内存。
- 移除 acceleration 后省略 `--auto`、`--threads`、`--wait` 和 `--lock-dir`，使用常规 PyTorch。轻量头采用 DataParallel 在主设备合并损失。
- audit 仅核验元数据。check.py 用两条真实监督记录检查 BCE 解析零点梯度、未知位置、关系资格和 F 读取，不构造虚假图文向量。实际训练前还需在获准环境核对编码版本、两阶段保存恢复、自动分割来源、病例级预测及多卡吞吐。
