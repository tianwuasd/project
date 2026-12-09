# 2026-12-02_模型未提供_代码助手3_CHT原生VoxTell适配

## 2026-12-07_N1_独立双卡微调

`prepare-imagechd --world-size 2`声明`voxtell-ddp2-v1`新合同：两张真实CUDA卡、NCCL，每rank一个已知case/query，global batch2。原seed的各epoch排列连续连接，每次更新消费两个连续位置，跨epoch不填充、不丢弃；BCE+Dice逐样本等权梯度归约，SGD、学习率与clip保持配置值。单卡配置缺少distributed字段时原行为保持；禁止单卡/双卡检查点互相恢复。

双rank四组RNG、共同采样流进度及验证pending与完整模型/optimizer一并保存。七类验证按病例分片、回收原名单顺序汇总，七类有效分母及best规则保持。资源父进程实际登记协调worker和两rank，全部计算完成后核监控成功，再允许所有worker正常退出。每rank有独立日志，父worker/result保留两rank恢复与峰值字段。

脚本`VOX_WORLD_SIZE=2 VOX_GPU_IDS=auto`使用独立`voxtell-imagechd-fold0-bf16-ddp2-v1`目录，自动分配两张空闲卡；显式`2,3`可限定范围。总RAM声明96GiB、CPU32线程，显存估计每rank16GiB并继续加原安全预留，实际准入不满足时等待或拒绝。原单卡默认目录和GPU参数保持。本机仅一张RTX4060 Laptop 8GiB且NCCL不可用；双CUDA完整decoder训练/恢复/正常退出尚未验证，不把旧单卡投影层证据扩为双卡通过。服务器验收和正式执行命令由用户运行。

用户明确跳过本轮新增动态验证；仅完成Python AST、差异及Bash语法检查，未启动Gloo或新模型。每次全局更新包含两个rank各一次optimizer.step，两个全局更新共四次rank更新；一次训练恢复包含两个rank重新加载和各自RNG恢复。更新前两rank共同核loss、元素范数及总L2范数，全部通过后仍使用原stock梯度裁剪。

作者v1.1最小材料来自`mrokuss/VoxTell`固定revision `4e3afbac2a8e30b13c5d6e3a76002bff5571bf32`：`voxtell_v1.1/plans.json`、`voxtell_v1.1/fold_0/checkpoint_final.pth`、`embeddings/voxtell_v1.1/text_embeddings.npz`。原生加载器只消费这三项，不需另外下载Qwen模型或生成文本向量。安装到独立环境并使用原生pyproject完整依赖，Torch要求`>=2.1.2,!=2.9.*`；正式双卡还要求Linux、NCCL、两张可用CUDA设备和两卡均支持BF16。

日期：2026-12-02，更新2026-12-06，Asia/Shanghai。模型：模型未提供；身份：代码助手3。外部原生实现固定为N4的4d01cbdf9616c89d818d25300dbeaf4f76fd127b，十二份运行文件按SHA256核验，具体清单见backend.py。N5编排作者读取、原解码器训练、权重导出和预测接口。

公共注册由N2维护：`models.voxtell.cli.main(argv=None)`。train/predict默认只做元数据核对，--execute才会准入资源并启动指定Python中的模型工作进程。没有experiment字段时保持有限诊断协议，累计尝试及成功更新各最多2次；可显式--save-weights保存约1.8GB完整原生权重，该诊断权重不含optimizer/RNG恢复状态。显式ImageCHD实验协议增加prepare-imagechd、完整decoder训练/恢复与独立evaluate，完整配置、来源和命令见[ImageCHD实验接口](../../../../docs/VOXTELL_IMAGECHD.md)。本机两例技术批次已通过两次局部投影更新、真实状态保存/新进程恢复、pending补验证及末次七类验证/提交，逐类Dice及计算计数已保存核对；完整decoder及双卡仍未验证。

## 有限诊断配置与输入

CHT配置为JSON或YAML，字段严格为：model=voxtell、dataset、manifest、cohort、fold、backend_root、python、native_manifest、work_root、targets、resources、fixed_ram_bytes、workspace_bytes、estimated_vram_bytes、seed。路径相对配置文件解析；主存字节数须按本批真实输入及设备填写。resources.device显式选择cuda或cpu，未填写时保留cuda；CPU支持FP32有限训练与预测，estimated_vram_bytes须为0且实际GPU demand为0；CUDA显存估计须为正整数。targets是class_id/prompt对象列表，复用CHT双数据集标签表，ImageCHD Myo=5、CHD1282 Myo=7；当前患者合同编译器只定义chd1282，ImageCHD临床训练准入尚未提供。公共resources继续使用CHT配置和资源会话，N5不修改公共资源政策。

2026-12-04，模型未提供，代码助手3：trainable显式选择decoders、all或final_mask_projection，复用N4共同执行合同。最后一种只更新原project_to_decoder_channels[0]，保持完整192³原生前向和其他原始权重，不能声明整个图像/Transformer解码器训练通过。CPU不自动降精度，CPU显存指标记为null。CUDA重置显存峰值位于实际模型加载之前，以包括加载峰值。

native_manifest沿用N4接口文档的私有JSON字段：api_version、model_dir、assets.plans/checkpoint/bank的path/SHA256、cases、training、report_path、split_contract_reference、authorization_reference，另含下述patient_contract原位引用。excluded_patient_ids由内存编译得到，若同时填写则必须与编译结果相等。原生材料和病例文件使用绝对路径；report_path为本批output根内的独立JSONL文件，不能与worker-ready.json/worker.log/result.json/summary.json/native_weights.pth重名。training采用显式device、trainable、precision、learning_rate、max_attempts、max_updates和time_limit_seconds（≤1200）。CUDA worker实际绑定公共资源会话获准卡的UUID，其内部设备为cuda:0；CPU worker不申请显卡，设备为cpu。保存后的完整原生权重通过assets.checkpoint.path/SHA256绑定，plans继续属于原model_dir。

未绑定迁移清单使用native的data_roots={image:绝对目录,label:绝对目录}，预测只需image根。binding.bind_source_view只对本批1–2个原索引行建立独立内存视图，核实际文件别名/字节数、声明SHA与冻结来源，清除的binding_required只属于该视图；原件保持。实际输入内容SHA由原生worker在模型加载前核验。每类源根必须为具体目录，不能声明整个盘；共同data_root只供公共校验器解析，输出保护使用每类真实源根。公共load_manifest_value由N2固定63c39047045f8841f42c582a23ab1a49bf25698b提供并内部再次deepcopy，保持原完整校验；本适配须与该公共增量整合，不能在旧公共基线上执行check。来源manifest必须与患者合同的固定原件为同一路径。源身份和患者角色继续由原索引及apply_split审核，不写复制患者名单，不全盘扫描。

每例case_id/patient_id/role须对应CHT冻结manifest、cohort及科研投影；image/label、SHA256、image_label_grid、input_values=raw_reader_values、geometry_source、intensity_source、annotation_coverage、targets均由实际生产者提供。targets含prompt/label_id/known/supervision_source。annotation_coverage显式必填，使用N4共同校验器。whole_volume_for_known_targets要求已知目标的全体积标注来源；unknown不作为背景。局部模式annotated_voxels_only仅支持已签AO5/LA3诊断配方、batch1、单known查询和FP32：annotated_voxels须包含recipe_id=ao5-la3-annotated-voxels-v1、negative_label_ids=[3]、positive_source/negative_source/mapping_source/mapping_version和provider_dictionary_verified=false。只在AO5正类及LA3可信负类体素监督，其他区域忽略；原体积与192³补丁的正/负/忽略/补齐计数由N4记录，任一正负缺失在更新前失败。该局部声明不代表全目标标注完整。ignore_label_ids与本次正负类别相交时拒绝训练；whole模式存在忽略区域时也拒绝训练。

仅接受CHT清单登记的同一CT与标签文件。默认geometry_policy=strict_affine，image_label_grid=verified，N4实际核验原affine及作者读取后的affine一致。显式geometry_policy=shared_index_excel只接受CHD1282同名冻结政策，image_label_grid也必须为shared_index_excel；CHT从冻结row注入dataset、spacing_xyz和spacing_evidence规范JSON字符串spacing_source，原生同名手填字段冲突直接失败。spacing_evidence须有source/row/sha256。原生读取调用CHT现有SourceReader.read_metadata，核同shape、同3×3轴矩阵、image basis下原点差全0或全1，再使用相同方向变换/crop/pad。原NIfTI、原头和像素保持，不作平移重采样；真实头差异、作者间距来源及实际校验器源码摘要写入训练记录。该政策不表示独立物理注册已认证。保留既有已观察患者及全部已知同源扫描的训练与选参排除。数据来自旧比较集合时，不能通过重新命名角色生成新训练样本。

前处理仅调用N4 prepare_native_patch：作者NibabelIOWithReorient、非零裁剪、一次ZScore、无重采样、192³。既有窗化/标准化B2ND不能直接作为原读取值。原生192³固定位置编码仍计算完整网络；补齐小ROI不代表已减少网络显存。文字从已有作者bank按小写精确读取，缺词失败，不下载Qwen或新模型。

## 2026-12-03_模型未提供_代码助手3_患者原位合同

patient_contract使用projection_version=chd1282-qindex-observed-closure-v1、patient_namespace、source_references、role_definition、h_source、expected_compiled_sha256、expected_denominators和approval_reference。source_references六项为q_groups、q_split、manifest、cohort、policy、formal_summary，每项包含受控原件的绝对path及固定sha256。role_definition为train=[A,B]、validation=[C]、test=[D]、excluded=predict；h_source为source=formal_summary、selector=formal_included、closure=cohort.patient。没有新的私有名单副本。

patients.compile_sources按原索引case_id/source_key/输入摘要核验角色，只消费原索引CT；H患者全部已知同源扫描形成排除闭包。原B保留source_role=train并在适配内部投影为训练，已观察H仅预测，其余formal额外扫描不自动纳入。实际病例/患者分母及闭包数量由原位审计产生，保存于受控回执并经负责人审签；测试集合保留历史曝光说明。

编译摘要使用artifacts.store.digest：UTF-8、JSON sort_keys=True、ensure_ascii=False、separators=(',', ':')后SHA256。摘要对象包含protocol/dataset/projection_version/patient_namespace/excluded_patient_ids/excluded_case_ids/cases/source_sha256/closure_scans/denominators/role_definition/h_source；各case包括patient_id/role/source_key/source_sha256。绝对源路径、approval_reference、expected_compiled_sha256、expected_denominators及追加的compiled_sha256不进入摘要。实际源及编译摘要保存于受控审计回执，须N9核原位源与结果、N8核角色、负责人审签。inspect-patients即时计算源摘要用于审计，明确approval_verified=false；生产check要求填写的源摘要、编译摘要及分母全部吻合。手填approval_reference不能替代负责人实际审批。

## 调用方式

N2完成公共注册后，使用相同的CHT入口：

```text
python -B run.py models voxtell inspect-backend --backend-root <VoxTell源码根> --model-dir <v1.1模型目录> --embedding-bank <作者bank.npz>
python -B run.py models voxtell inspect-patients --source-root <受控原件目录> --formal-summary <已观察集合summary.json> --patient-namespace <已签患者命名空间>
python -B run.py models voxtell check --config <本批私有配置>
python -B run.py models voxtell train --config <本批私有配置> --output <本批新输出根> --execute
python -B run.py models voxtell predict --config <本批私有配置> --output <本批新输出根> --case <本批合同中的病例ID> --execute
```

公共路由未合入时，可在配置好本分支src的PYTHONPATH后使用`python -B -m chd_segmentation.models.voxtell.cli`。执行依赖N2公共register_process(handle,psutil.Process(child.pid))接口6e94ab9c10d600f4725b33579fe1fc9b4ed94bb0及资源会话启动失败清理9a6a21432ad797ece532a96b717349de5acdfd62；须由N1整合公共接口与本模块后运行，本分支的旧公共基线尚未提供这些修订。前端使用CHT环境；模型子进程使用配置的python，显式加入同一CHT src及已核VoxTell工程根导入路径。离线、不写pyc、不compile、不写CUDA JIT缓存。父信号处理覆盖资源准入、会话初始化与模型执行，子进程在收到模型stdin前登记到公共ResourceSession；父进程检查资源采样/取消/时限，退出或失败后回收本批子进程。模型任务正常执行、真实worker登记和退出清理已有本机实证；实际模型运行中的信号中断与恢复未验证。只读check不启动资源会话或模型。

整合工程的包导入会固定代码快照，CHD_RUNTIME_DIR须在本批获准输出根内显式设置，快照文件数量/容量计入产物预算。shared原生读取也会导入CHT，须复用本批已核快照。不要把导入公共包当作无文件副作用的检查；不绕过工程代码固定。

2026-12-04，模型未提供，代码助手3：真实worker在读取模型stdin之前写本批worker-ready.json，父进程核其PID/出生身份及launcher后代归属，再调用公共register_process登记实际执行解释器。Windows虚拟环境启动器与真实worker分别记录，结果需与登记身份一致。退出按本批已捕获出生身份及新增后代回收，summary记录真实成员、资源采样峰值和实际内存政策；完整模型批的实际覆盖须以运行报告为准。

## 冻结输出及验证边界

训练输出包括实际步记录、worker.log、result.json、summary.json，显式请求时另有native_weights.pth。有限诊断协议不自动增加验证、预测或更新；ImageCHD实验协议按显式配方执行验证与检查点提交。预测沿N4原滑窗/阈值/精度策略，不读标签体素；逐目标二值NIfTI由N4保留props写回并验证输入shape/affine，N5只冻结prediction.json，绑定输入SHA256、患者及命名空间/角色、实际导出类别/提示、源强度/空间证据、模型材料、API、配方、逐文件SHA256/大小/网格。query_coverage记录实际结构数、数据集前景总数及完整性，未导出结构为unassessed，agent_input_validated=false。单query导出仅涵盖该query；完整Agent binary_by_structure输入要求ImageCHD7类或CHD1282十类，本批没有验证完整Agent消费。保持二值目标独立，不自动合并多类。恢复输入网格不等于重新证明原输入的真实扫描坐标。

2026-12-04，模型未提供，代码助手3：实际组合a0610e2694ceb98aa81314f62f3c2e2f13fdf1d7消费原生8bd79115，在Windows RTX4060上完成一个CHD1282既有研究训练输入、单aorta目标、FP32、完整192³前向及final_mask_projection一次真实更新。4261920个可训练参数对应4个非零有限梯度Tensor，原权重探针和两个bias均观测变化；其余encoder、图像/提示decoder与融合参数冻结。模型材料实际核内容SHA并strict加载；真实worker身份在stdin前登记，公共组RSS采样实际包含执行解释器；退出释放登记并完成临时清理。详细运行报告保留于私有交付目录。Torch allocator峰与物理GPU峰分别说明，物理峰未独立采集。局部更新不证明分割质量或完整decoder训练。

2026-12-04，模型未提供，代码助手3：组合95871e4386977b425d134094caa194efac38eb0d消费原生5278b2a4，在同一本机完成一个原CT、单aorta查询的一次完整作者预测，0更新、0可训练参数、不读GT体素。原192³、0.5步长共完成50/50滑窗；二值输出还原到512×512×194输入CT网格，原affine一致，实际值[0,1]及前景102092体素均从写出文件核验。冻结记录绑定输入和输出内容SHA、覆盖范围、实际二值、窗口完成数与运算精度。参数为FP32，CUDA作者前向使用FP16 autocast，CPU累计使用FP16；不能将该调用称为严格FP32预测。总任务80.641秒、worker44.5秒，Torch allocated/reserved峰5459727872/6060769280B，物理GPU峰未连续采集。单query覆盖1/10类，未评价Dice、患者方向或完整Agent输入。本批462个临时文件3569036B均已清理，正式运行证据保留。

2026-12-05，模型未提供，代码助手3：组合f8f321d3282f5c04924a80efcec94a2c15ca767b消费原生366ed89，在本机完成ImageCHD原辅助训练/验证各一例的真实HU/LPS、原数组/affine往返、192³准备与ignore检查；辅助训练Myo未知排除。累计两次模型调用，实际一次FP32 final_mask_projection更新，4个非零有限梯度张量及参数探针变化有记录；完整网络和局部optimizer/scaler/RNG/游标状态真实保存后，新进程恢复Python、NumPy、Torch CPU/CUDA RNG全部相等，四个参数共800元素探针一致，pending_validation=1保持。恢复后的七类各完成50窗口，共350窗口，随后冻结记录因NumPy float32摘要序列化失败；父端另有退出附近USS/PSS采样access_denied异常，触发先后未认证，不据此判断OOM。完整val指标/Dice、pending完成及第二次更新均未通过。fa8b9311的元数据转换修复仅完成真实头元数据零文件转换/摘要核对与静态检查，未执行第三次模型调用。详细成功与失败证据保留于受控运行报告，所有本批临时文件已清理。

2026-12-05，模型未提供，代码助手3：组合d360ec2a45382c261f910dd48fd87e20f62572e9与原生366ed89完成一个ImageCHD验证输入的作者原始权重七类预测，1次模型调用、0训练更新，七类各50窗口共350；七份二值NIfTI及完整冻结记录的网格/affine/摘要实际通过。独立评价主体正常返回并写出指标，检查驱动误用原生Python3.10运行要求>=3.11的CHT评价，监控退出报sys.exception缺失，整命令FAIL；指标内容未被保存至正式报告且随后清理，具体Dice数值无法复核。该结果不表示微调后效果。驱动已将CHT前端/评价环境及依赖检查放到模型加载前，保留原生worker独立环境，并在评价异常时保存已写指标、保留仍需原批零模型诊断的预测文件；这些驱动修正仅完成零模型依赖/接口检查，未再调用模型。CHT前端及独立评价使用Python>=3.11。

2026-12-05，模型未提供，代码助手3：组合b7f57ee27f17518ffd711e4248223fd3e89499b4与原生366ed89的新独立技术批次PASS、退出0。原辅助训练/验证各一例，HU/LPS、原数组及affine往返和ignore检查通过；两次生产模型调用累计完成两次FP32 final_mask_projection更新。第一次真实保存pending=1后退出，新进程恢复Python/NumPy/Torch CPU/CUDA RNG及四个参数共800元素探针，先补验证1，再执行更新2和末次验证2。最终pending=null、completed_validation=2、cursor=2，latest=2、best=1，检查点状态与指标引用一致。两次完整七类单例验证各350窗口，宏平均Dice分别0.7409238836、0.7404983779，逐类交集、真值/预测体素分母已留存并复算通过。训练仅更新原投影层4,261,920参数；验证沿作者CUDA FP16 autocast/CPU FP16累计。该单例结果不能代表正式微调收益、全数据集效果或独立零样本泛化。

本批总636.422秒，组USS采样峰4,874,874,880B；Torch allocated/reserved峰8,051,910,144/10,817,110,016B，物理显存峰未独立测量。主进程及九个捕获成员按出生身份确认退出、资源登记为空；结束清单497文件3,592,234,373B自动清理，临时根不存在，正式仅保留脱敏报告、指标计数和日志。旧f8/d360失败记录保持；本批没有第三次模型调用。

既有两例CPU共享索引读取、方向/crop/pad和监督分母已有实际证据；本机单query原空间预测写出已有上述实际证据。完整decoders/all反向、CPU完整模型、Linux/NCCL、多卡、有限诊断权重单独导出往返、不中断与恢复训练数值等价仍未测。ImageCHD两次局部更新及恢复验证不等于完整decoder继续训练已通过。父信号上下文已实际signal.raise_signal(SIGTERM)，确认SystemExit143与处理器恢复，不等于完整模型信号中断恢复通过。新的具体批次不得复用旧额度；服务器源码、环境、权重、配置及实际授权须按目标路径准备，本轮服务器保持原状态，通用代码由负责人统一发布。

## 2026-12-06_模型未提供_代码助手3_性能接口

ImageCHD完整七query一次调用原生预测，输出保持七份独立二值掩膜及完整冻结记录。新配置将训练precision、TF32/cuDNN benchmark、预测网络精度与累加policy写入科学合同；不提供execution的旧配置保留旧运算开关。固定FP32对照须显式--precision fp32 --no-tf32 --no-cudnn-benchmark --inference-precision fp32 --accumulation-policy cpu；author推断保持作者CUDA FP16 autocast。BF16/TF32或GPU累加属于不同运算配方，不声称与固定FP32逐位等价，恢复还核原生实际runtime identity。

训练PreparedSupply按绝对attempt生成相同epoch/cursor/query/crop_seed，使用字节LRU和双线程补丁预取。整卷驻留上限为workspace_bytes的75%，新卷载入前核头信息工作区并逐出无租用的LRU记录；源大小/mtime变化直接失败。整卷只读，补丁独立copy并在CUDA下pin；预取不访问全局RNG。验证前和退出时等待/清空预取队列，退出释放整卷。记录实际load/hit/eviction、驻留字节和供数时间。

check在实际模型解释器中核Python/Torch、voxtell/nnunetv2和工程依赖、CUDA/BF16条件，不加载模型；CHT前端和独立评价仍要求Python>=3.11。verify-predictions对已有summary、全部病例receipt、模型/科学合同、七类query、输入和掩膜摘要作只读核验；成功后脚本跳过预测直接评价。评价使用已核文件stamp消除同命令重复SHA，按实际工作区及CPU配额并行病例，保持顺序汇总。固定SHA安装优先使用本地完整Git对象，远端main可继续推进；仅清理本次新建且校验失败的release目录。新性能路径的真实数值、预取恢复和资源证据以本轮正式报告为准，历史12月5日结果保留原版本范围。

2026-12-06，模型未提供，代码助手3：71dd432d与原生4d01cbdf在固定FP32、关闭TF32/benchmark、CPU FP16累加条件下完成320×320/full-z技术输入的七类联合冻结及独立Dice，原权重宏平均0.7713061。两次真实final_mask_projection更新、一次新进程恢复的四组RNG/800元素探针、pending补验证和末验证均有worker结果、真实检查点与逐类分母证据；两次宏平均0.7713566/0.7711228。训练外层命令在worker退出时遇到资源采样access_denied，整体保留PARTIAL。原320控制仅前三类逐体素相等，旧驱动提前清理参考文件后，其余四类未完成原320对照。

同病例不参考GT的中央64³控制输入经作者补齐至原192³单窗口，七类联合与七次逐提示输出的文件SHA、数组SHA及逐体素差异全部相等。该小区域四类输出为空，不能据此声称七结构效果或原320全七类等价。完整decoder、BF16/TF32新配方、GPU累加及Linux容量仍未验。完成退出协议由worker提交实际完成身份后等待父端，父端停止并检查监控，再允许已完成进程退出；真实监控异常继续传播。

2026-12-06，模型未提供，代码助手3：独立退出专项生产01fe1d6f/原生4d01cbdf已PASS。两个原角色病例固定中央192×192/full-z，原192³、FP32、关闭TF32/benchmark、CPU FP16累加；真实runtime.run首次更新1/提交pending1/正常返回，第二入口新进程恢复四组RNG及800元素探针，补验证1、更新2、末验证2并正常返回。两阶段均核完成身份、监控停止、进程退出及active为空，累计2更新/1训练恢复；七类有效分母条件保持，两个完整技术验证各2窗口，宏平均Dice0.7655200875/0.7653260066。正常ACK、错误ACK及非法完成路径三个零模型项通过；最初0模型预检12.724秒超时及同原T0修复接续保留。累计主流程438.259秒，外层在父harness退出后完成清理至477.912秒。该验证仅证明本机小样本的生产训练/恢复正常退出，不覆盖完整decoder、全数据或Linux；历史320批PARTIAL保留原范围。
