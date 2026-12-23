# concept-CHD

## 两轮 E3 主线

2026-12-23 · 科研助手1-2、先心代码助手1-2 · A4、B2 主线和 D 系列首批消融

新实验代码默认维护在本目录。使用 `python -B run.py e3 --help` 查看研究入口。两条主线共用冻结 CT 编码、肯定和否定文本原型、323 项分割测量及有效标记。输入先转成概念，再由概念预测疾病。训练、验证输入人工分割测量，预测输入同列的自动测量。图像和文字编码器保持冻结。

| 设置 | 第一轮 A4 | 第二轮 B2 |
|---|---|---|
| 概念训练 | 先按 32 份一批预训练，再用疾病损失微调 | 每轮 8 批联合更新，批内替换本轮开始时全训练集的概念和疾病分数 |
| 疾病层输入 | 标准化概念概率 | CC 后标准化的连续概念对数几率 |
| 分割特征遮蔽 | 预训练 50%，微调关闭 | 联合训练 50% |
| 学习率 | 预训练 0.001，微调概念 0.00001、疾病 0.003 | 概念和疾病均为 0.01 |
| 疾病训练 | 686 份，同组多阳性保留 | 686 份，同组多阳性保留 |
| 阳性和亚型 | 沿用原 648 份有效扫描的统计，组和亚型指数均为 0.25 | 按 686 份统计，组指数 0.5，按训练发生率初始化偏置 |
| 验证选轮 | 预训练按概念损失，微调按有资格的 123 份疾病损失，屏蔽验证中组内多阳性的位置 | 按 128 份的概念、证据和疾病联合损失 |

两组疾病阴性权重均为 0.4，疾病损失回传到概念的系数为 0.1。未记录的医学概念保留未知。预训练或联合训练时，用训练集符合术语限定的患者平均预测约束群体频率。B2 与历史 B1 共用概念监督和三态诊断。医学方向取自冻结响应和学习响应，数学概念的不确定性由训练患者三折 CT 岭回归和误差分箱得到。它估计探针错误率，不能直接当作患者的诊断可信度。

新 CC、CY、YY 三表分别使用 274、84、88 个非零初值，允许在开放位置训练增量。疾病层使用 128 个医学概念和 31 个数学概念。沿用原实验的两项正则，每张表在非零初值位置取 `0.001 × mean(Δ²)`，在所有开放位置另取 `0.01 × mean(Δ² / (1 + 9S))`。支持度 S 越高，第二项惩罚越小。直接父子关系的监督来自标签目录里的层级表，与 CC 的传播参数分开。

### 运行与数据

从本目录执行，Python 3.11，依赖见 `requirements.txt`。下列 Bash 变量由使用者指定，项目只发布代码。每次正式调用只运行所选的一组，CPU 上训练，最佳权重留在内存中，结束时只创建一个新的 JSON 汇总。父目录须已存在。

| 变量 | 要求 |
|---|---|
| `LABELS` | 撤销疾病互斥后的 v2.4 标签目录，含划分、病例索引、医学与数学概念、疾病标注与资格、辅助测量、特征字典和父子表 |
| `CACHE` | 与划分和提示词一致的 512 维冻结编码目录，含 `index.json`、`text.pt` 和按索引编号的张量 |
| `PLAN` | 新三表的 JSON，根对象或 `plan` 内提供 `concepts/diseases/seen/active/support` 及各表的 `prior/allowed/strength` |
| `EVIDENCE` | 群体频率 JSON，`tables.populations.candidates` 含与字典顺序一致的 84 条候选、适用人群、区间及训练支持数 |
| `AUTOMATIC` | 456 份预测扫描的自动分割测量工作簿，工作表为“逐例质控”和“辅助特征”，第 4 行为列名 |
| `OUT` | 仅供本地保存汇总的目录 |

```bash
args=(--labels "$LABELS" --cache "$CACHE" --plan "$PLAN" --evidence "$EVIDENCE")
python -B run.py e3 --arm A4 "${args[@]}" --smoke
python -B run.py e3 --arm B2 "${args[@]}" --smoke
python -B run.py e3 --arm A4 "${args[@]}" --automatic "$AUTOMATIC" --output "$OUT/A4.json" --threads 4
python -B run.py e3 --arm B2 "${args[@]}" --automatic "$AUTOMATIC" --output "$OUT/B2.json" --threads 4
```

短测仅取训练偏移 2、1，按这两份重新统计输入并在每个阶段更新一步，随后丢弃。短测跳过完整三折校准、完整群体相容性损失和留出集评价，不生成文件。正式运行默认种子 42，每阶段最多 200 轮，验证损失连续 50 轮没有下降即停止。

结果在 `groups.<编号>.test` 下。主口径 `full_any` 是 456 份，历史子集 `old_any` 是 435 份。Xu＋3 按 12 组评价，组存在分数达到 0.5 后，G3、G4 各取前两个亚型，其余取一个。同组多个真实诊断命中任意一个即得分，每组只计一次。AUC 衡量组是否存在，命中还要求选对亚型。查看整体与宏平均的敏感性、特异度、准确率、AUC、F1，以及 `xu_per_label`、`concepts`、`math_detail`、`medical_ranking` 和 `thresholds`。医学排序比较记录阳性与未记录位置，不能据此推断特异度。B1、B2 另有三态、未知方向和数学概念覆盖率统计。预测集曾用于开发选型，结果不能当作独立外部验证。

历史 B1 沿用三态输入。A4、B2、B1 均可单独使用。已有 12 组对照（含已纳入主线的 B2）见 [消融目录](ablations/README.md)。保留该目录时可用 `--arm ALL --smoke` 检查原 14 个接口。D 系列使用独立的[首批 17 组入口](ablations_d/README.md)，可整体移除该子目录。

另有 86 组较早的 E1、E3 对照，独立放在 [历史消融目录](ablations_legacy/README.md)。用 `python -B -m ablations_legacy --list` 查询原编号和参数。移除该目录不会影响 A4、B2、B1 或原有对照。

## 原有冻结编码与分阶段实验

2026-12-18 · 先心代码助手1-2（设计、集成与评审）、3（数据）、4（模型与损失）

研究用途。E1 只用 CT。E2 在训练概念时额外回归分割测量，预测仅需 CT，用于检验测量监督能否改善共享影像表示和概念识别。E3 在概念预测之前加入分割测量及其有效标记，用于检验推理时提供几何信息的增益。三组共享冻结图文编码、提示词、患者划分和两阶段监督。输出是未校准研究分数。

2026-12-19 · 先心代码助手1-2（实验二集成）、3（说明）、4（辅助损失）

## 入口与准备

Python 3.11，核心依赖见 requirements.txt。编码另需与本地权重匹配的 [CT-CLIP 官方仓库](https://github.com/ibrahimethemhamamci/CT-CLIP) 中的 ct_clip、transformer_maskgit、transformers 及其相应依赖。按 [官方零样本配置](https://github.com/ibrahimethemhamamci/CT-CLIP/blob/main/scripts/run_zero_shot.py) 使用 CTViT 与 CXR-BERT-specialized，保留原权重的 512 维共同空间。显式提供本地 BERT 目录及原始 CTCLIP state_dict。官方构造器还会按 microsoft/BiomedVLP-CXR-BERT-specialized 查找分词器，须预先准备相同版本的离线缓存。未随项目提供权重、影像、患者表或具体疾病覆盖结论。

以下 Bash 命令从本目录执行，路径变量指向使用者审核过的本地输入。写入目录由使用者指定。编码、训练和评价需分别安排算力与产物空间。

```bash
base=(--labels "$LABELS" --run "$SPLIT_RUN" --coverage "$COVERAGE")
python -B run.py audit "${base[@]}"
python -B run.py audit "${base[@]}" --experiment E2 --features volumes.csv
python -B run.py audit "${base[@]}" --experiment E3 --features volumes.csv
python -B check.py "${base[@]}"
python -B run.py encode "${base[@]}" --images "$IMAGES" --weights "$WEIGHTS" --bert "$BERT" --encoder-version "$CTCLIP_REV" --cache "$CACHE" --auto --threads 16 --gpus 2 --prefetch 2
e1=("${base[@]}" --experiment E1 --cache "$CACHE" --output "$OUT1")
e2=("${base[@]}" --experiment E2 --features volumes.csv --cache "$CACHE" --output "$OUT2")
e3=("${base[@]}" --experiment E3 --features volumes.csv --cache "$CACHE" --output "$OUT3")
python -B run.py train "${e1[@]}" --phase concept
python -B run.py train "${e2[@]}" --phase concept --aux-weight 0.1
python -B run.py train "${e3[@]}" --phase concept
python -B run.py train "${e1[@]}" --phase disease
python -B run.py train "${e2[@]}" --phase disease
python -B run.py train "${e3[@]}" --phase disease
python -B run.py evaluate "${e1[@]}" --report "$REPORT1"
python -B run.py evaluate "${base[@]}" --experiment E2 --cache "$CACHE" --output "$OUT2" --report "$REPORT2"
python -B run.py evaluate "${e3[@]}" --automatic "$AUTOMATIC" --report "$REPORT3"
```

E2 的 audit 和 train 传入 `--features volumes.csv`。编码共用上面的 CT 缓存命令；显式选择 `encode --experiment E2` 时也不传 `--features` 或 `--automatic`。E2 的 evaluate 默认沿用项目 volumes.csv，可显式传训练时同一 `--features` 名单，禁止传 `--automatic`。训练和评价的 `--aux-weight` 必须一致，默认 0.1，可设置有限正数，控制第一阶段辅助回归损失的权重。

v2.2 设定 `SPLIT_RUN="$LABELS/split.json"` 和 `COVERAGE="$LABELS/concept_CHD_assumed_coverage.csv"`。E2 分阶段训练和续训均需使用相同名单与辅助系数，训练及评价均核查训练和验证回归目标的来源。仅训练组计算标准化统计量，训练阶段屏蔽测试目标。评价使用概念最佳检查点的回归头计算测试回归误差，测量值不会进入 E2 预测输入。

## 输入合同

- LABELS 指向 cases.csv、imaging_concepts.csv、mathematical_concepts.csv、disease_labels.csv、feature_dictionary.xlsx、Q3_agent_02_CC.csv、Q3_agent_02_CY.csv、Q3_agent_02_YY.csv 所在目录。E2 的 audit、train、evaluate 和 E3 另需 auxiliary_features.csv。列名和顺序以 data.py 为准。SPLIT_RUN 是含 prepared.manifest.cases 的冻结划分 JSON。v2.2 训练 686 扫描、683 组，验证 128，测试 456。保留原验证、测试角色，新增扫描排除同组留出者及层数冲突。subject_group 是现有分组索引，跨来源同一性仍需审核。
- IMAGES 的 CSV 表头为 `scan_id,path,sx,sy,sz,offset,orientation_checked,sha256`，扫描集合须与入组索引一致。逐行填写已核定为相同轴向和左右约定的三维 NIfTI 路径、XYZ 毫米间距、读取缩放后的强度偏移、人工核定标记 yes 和原文件 SHA-256。原 CHD1282 偏移填 1024，已经是 HU 才填 0。程序不猜测方向，不重复扣除偏移。参照[官方影像预处理](https://github.com/ibrahimethemhamamci/CT-CLIP/blob/main/scripts/data_inference_nii.py)，裁剪至 ±1000 HU、按 ZXY 重采样至 1.5/0.75/0.75 mm、除以 1000 后中心裁剪或填充到 240×480×480。需人工确认心脏覆盖。
- 影像和文本各编码一次，冻结温度取训练尺度的倒数。缓存包含每扫描一个向量、text.pt 和最终 index.json，使用扫描顺序、提示词、文件摘要和编码来源校验。中断未完成的缓存不进入训练。三组必须复用同一份完整缓存。
- v2.2 的 COVERAGE 记录研究假设覆盖范围。最终权重按同目录 disease_labels_weak_negative.csv 逐项核验。训练组 648 次扫描有疾病监督，明确阳性权重 1，普通未提及权重 0.2，三对互斥规则阴性权重 1，未知权重 0。规则阴性单独统计，不能当作临床确证。训练组缺少任一类的病种关闭。
- E2、E3 的 volumes.csv 共用五个解剖总体积，作为可核对的候选配置。扩展时需按公式审核整组特征，禁止能复原 M 答案的阈值、分子分母或等价组合。程序核对白名单、Auxiliary 数值类型、训练有效率至少 90% 和非常量。仅用训练患者等权估计均值和标准差，缺失填标准化零并附有效标记。E2 将标准化 F 作为回归目标，掩码限定有效测量；验证测量不参与拟合统计量。
- AUTOMATIC 表头为 `scan_id,source,checkpoint_sha256,geometry_checked,held_out,status` 后追加与特征名单顺序相同的 F 编号。每条测试扫描恰好一行。来源 automatic，成功状态 ok、空间核验 yes，失败状态 failed。held_out=yes 表示已审核分割模型训练和选模均未使用测试患者，定位不使用测试真值。代码核验声明格式，不能独立证明来源。训练及开发验证使用人工测量，正式 E3 输入只取自动测量。全缺失和失败扫描单列，禁止用人工数据替换。比较时在 E1 中按相同成功扫描及可评价列配对，同时单报总体覆盖率。

## 两阶段训练与解释

1. 影像投影单位阵初始化，E3 数值和有效标记两块从零开始，等价于拼接后线性投影。每个概念的肯定、否定提示相似度差除以温度得到 s。概念传播后 r = s + 0.25 sigmoid(s) CC，p = sigmoid(r)。CC 及 YY 对角线关闭，只有允许边有可训练增量。默认允许通过质量审核且训练正负各至少五患者组的 M 传出，医学阳性目标可接收。原 CC、CY 先验可能全部被屏蔽，开放零边仍能学习。需要独立审核医学概念来源后才能扩大传播范围。
2. 第一阶段优化投影和 CC，E2 另学习线性回归头 `F_hat = R P_v(v) + b`。辅助目标为训练组统计量标准化后的 F，按有效测量掩码和患者权重计算 Smooth L1，再乘 `--aux-weight`；梯度经过共享可训练的 P_v，冻结图像编码器保持不变。三组沿用 v2.2 监督：M 按列对患者加权掩码 BCE 求平均，English_GT 训练组 373 条普通阳性在 r 上独立归一化，系数 1.0。未知不补阴性。打印验证医学概念平均分以监测整体抬高。可用 --keep 0.01 在 CC 前约束语义偏移。--groups 指向已审核的 disease_id,concept_id,low,high,evidence CSV，按训练病组完整计算区间外平方损失，系数 0.1，与逐批方案分开计时。此模式需提供覆盖审核，按全批每轮一次更新。涉及诊断分组的结果仅作探索，未实现折外拟合，不据此宣称独立概念识别能力。
3. 第二阶段恢复概念阶段的最佳参数并冻结。E2 停用辅助回归，第二阶段及预测的患者输入均仅为 CT；疾病层读取由 CT 得到的预测概念 p。仅学习 CY、YY 增量和疾病偏置。u = detach(p) CY + b，q = u + 0.25 sigmoid(u) YY。按病种对 q 计算加权 BCEWithLogits，以验证损失选择最佳状态。两个阶段分别在开放的非零先验边上施加 0.001 均方偏移惩罚。使用独立 AdamW、余弦学习率，三组各阶段默认最多 200 轮、批量 32，连续 50 轮验证损失没有严格下降即早停。已部署 63400a2f 的训练和评价均须显式传入 `--epochs 200 --patience 50`，使用独立新输出目录。计划参数尚未实测优化。

   三组实验两阶段分别按全验证集总损失严格下降保存最佳检查点并早停。每轮结束后用同一份参数计算整组 train_loss 和 validation_loss，分项为 train_terms 和 validation_terms，更新期间的批平均值另记 update_batch_loss。概念阶段包含数学、医学、CC 正则及启用时的语义保持，疾病阶段包含加权 BCE 和 CY、YY 正则。病种资格由训练集固定，验证和测试不再次筛掉单类列。可选病组约束只用于训练更新，不纳入跨集合比较。测试核对两份最佳检查点的概念参数相同，报告 best_epochs、test_loss 和原指标，不参与选模。E2 概念阶段另计加权辅助回归损失。测试集不用于早停或选模。
4. 输出目录须分组独立，单写者。每轮完成后替换本任务 latest，保存优化器、调度器、打乱生成器和更新计数，同配置加 --resume 从上轮完成处继续。验证只用于选模。保持相同源码、训练设置、输入与缓存，评价时重复所用非默认参数。两阶段可单独调用，也可直接使用 --phase both。
5. 评价 JSON 保存 s0、s、r、p、关系矩阵、疾病偏置、初始 logits 和启用病种分数。每个概念对初始疾病分数的贡献为 p_i CY_ij，后续疾病贡献为 0.25 sigmoid(u_i) YY_ij。该分解不代表因果。数学概念以规则为参考，疾病指标只表示与诊断记录的一致性。涉及患者的输出不得公开。

6. 三组的 classification 输出疾病和数学概念两套多标签指标。每列只用有效监督，固定概率 ≥ 0.5 判阳性，不在测试集调阈值。矩阵按真实类别分行、预测分列，顺序均为阴性、阳性，即 [[TN, FP], [FN, TP]]。逐列、汇总全部有效决策的 micro 和各列等权的 macro 均给出准确率、精确率、召回率、特异度、阴性预测值、F1、Jaccard、平衡准确率、MCC 和 Brier 分数。分母为零记 null 并从该项宏平均排除，macro_columns 给出实际列数。这里每个有效扫描标签计一次，原 AP、AUROC 仍按患者加权。弱阴性与规则阴性是研究标注，不能当作临床确诊阴性。仅有阳性标注的医学概念不计算二分类混淆矩阵。

## 运行边界与验收

2026-12-19 · 先心代码助手1-2 · 编码流水线和缓存复用

- GPU 编码启用调度时默认每卡预取 2 例，`--prefetch 0` 关闭，1 至 4 指定上限。每卡只加载一个编码器。CPU 校验文件并并行预处理，GPU 按该卡原分片顺序逐例编码。预处理和前台计算共享分配到的线程数，线程不足时减少并发。主机或可见 cgroup 余量紧张时先消费已准备的病例，队列空后等待。内存估算用于控制预取，不能保证所有进程同时申请时仍有足够内存。
- 再次运行 encode 时，先核验扫描顺序、提示、影像清单摘要、权重与 BERT 摘要、编码版本和整套缓存文件。兼容 362a118d 的编码格式。匹配时不加载编码模型、不申请显卡、不重读 CT 体素。影像清单应对应不可变原图，替换影像须先更新清单。目录不完整或来源不一致会停止，原件保留。E1、E2 与 E3 训练直接使用同一份完整缓存。
- 移除 acceleration 时同时省略预取和调度参数，仍能顺序编码和复用缓存。

- 默认 CPU。用 `--threads 16` 申请整项任务的 16 个 CPU 计算线程，四个入口均支持。该参数自动启用 acceleration。单进程训练与评价使用全部申请量。编码按扫描分片，每个进程至少一个线程，余数从首个进程开始分配，例如 `--threads 17 --gpus 2` 分配 9 和 8。线程数控制 PyTorch 和已加载的 BLAS 线程池，辅助线程另计。
- 调度检查 CPU 亲和性、近期空闲量和可见 cgroup v2 配额。Linux 写入任务为手动申请的 CPU 和已选 GPU 持有文件锁。默认锁目录为 `~/.local/state/concept-CHD`。沙盒的各次运行请传相同的 `--lock-dir`，选用 course 下可写的共享路径。只读 audit 仅检查余量，不建锁。其他项目不受这些锁约束。
- `--gpus 1` 至 `--gpus 4` 选择卡数，`--devices 0 2` 指定两张可见逻辑卡。Linux 调度通过驱动 UUID 和 NVML 检查空闲卡。不指定线程时可用 `--auto` 自动计算线程数。CPU、内存或空闲卡不足时释放本轮临时申请，每 30 秒重查，默认持续等待。`--wait 20` 限制单次等待，外层服务超时独立生效。准入、每例编码和每轮训练前要求主机及可见 cgroup 至少 5% 可用内存。
- 移除 acceleration 后省略 `--auto`、`--threads`、`--wait` 和 `--lock-dir`，使用常规 PyTorch。轻量头采用 DataParallel 在主设备合并损失。
- audit 仅核验元数据。check.py 用两条真实监督记录检查 BCE 解析零点梯度、未知位置、关系资格和 F 读取，不构造虚假图文向量。实际训练前还需在获准环境核对编码版本、两阶段保存恢复、自动分割来源、病例级预测及多卡吞吐。
