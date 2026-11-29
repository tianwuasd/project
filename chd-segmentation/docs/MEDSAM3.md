# MedSAM3医学LoRA微调与文本提示预测

本模块对应论文《MedSAM3: Delving into Segment Anything with Medical Concepts》，作者仓库Joey-S-Liu/MedSAM3，固定提交84f43118b5b67b50abad81d7c946681ebb97dcda。使用本地SAM3基座和医学LoRA v1，保持作者的1008图像变换、逐文本前向、阈值、NMS及二值掩膜缩放语义。原始作者源码作为外部依赖，未复制到本工程。

## 入口与当前验证范围

```text
python -B run.py models medsam3 inspect --config PRIVATE_CONFIG --case CASE_ID
python -B run.py models medsam3 predict --config PRIVATE_CONFIG --case CASE_ID --output OUTPUT
python -B run.py models medsam3 predict --config PRIVATE_CONFIG --case CASE_ID --output OUTPUT --stop-after-slices 1
python -B run.py models medsam3 evaluate --config PRIVATE_CONFIG --case CASE_ID --output OUTPUT
```

所有病例显式列出；多个病例重复--case。基础配置模板为configs/models/medsam3.yaml。医学LoRA微调另使用configs/models/medsam3_finetune.yaml，包含check-training、train和validate入口；专用子入口不通过MedSAM2/Q训练分发，不继承旧模型的训练次数或豁免。

### 在服务器生成私有配置

共享CHD1282清单已完成bind-inputs绑定后，在服务器项目目录执行：

```bash
python -B run.py models medsam3 configure --root /data4/zhangruichen
```

命令在course/chd-segmentation/configs内生成medsam3.yaml及medsam3_finetune.yaml，无需从本机上传两份YAML。data_root取已绑定清单中的真实绝对目录；训练和development名单来自冻结cohort，执行included/index_scan筛选并检查患者分离，内部及外部测试不进入名单。原完整迁移包对应训练590例、development128例，子集清单只包含其实际登记病例。

配置沿用main模板的精度、双卡、固定global batch4及预算。默认引用根目录下env/chd-medsam3/bin/python、data/dependencies/MedSAM3和data/pretrained/MedSAM3；路径不同可增加--python、--official-root和--weights-dir，清单和划分可用--manifest、--cohort指定。不存在的材料在missing_materials列出；生成成功不表示环境、Git来源、GPU容量或模型运行已通过。材料齐备后再执行check-training和有界局部测试。

该命令只读清单元数据，不扫描病例体素、不下载或安装依赖、不启动训练。已有相同配置复用且不修改时间；任意一份已有配置不同则保留原文件并拒绝写入。私有配置包含病例编号，不上传公开代码仓库。

已通过Windows独立Conda环境的真实依赖导入、单GPU两例局部训练、保存恢复、训练后预测、空间回写、公共资源会话和独立评价。实际两进程CPU/Gloo检查覆盖梯度归约、随机状态和组内退出。完整多GPU/NCCL、Linux训练及全量分割效果尚未验收。病例运行需按具体范围确认产物。

## 医学LoRA训练输入与恢复

微调从base_config配置中的医学LoRA继续，保留rank16、alpha32及完整原生SAM3，训练dropout取官方full_lora_config.yaml。原模型参数冻结，只有lora_A/lora_B参与更新。损失沿用固定作者train_sam3_lora_native.py中的BinaryHungarianMatcherV2、分类/存在性、框L1/GIoU、掩膜focal/Dice及一对多匹配配置；每个样本为一张切片，一次更新处理固定global batch个样本，可含多个已知类别查询。多类别查询共享该片图像编码。作者入口：[固定版本训练源码](https://github.com/Joey-S-Liu/MedSAM3/blob/84f43118b5b67b50abad81d7c946681ebb97dcda/train_sam3_lora_native.py)。

训练和验证病例名单显式指定，并保持冻结train/development角色及患者分离。直接读取已绑定原始清单，复用SourceReader的共享数组索引/作者间距核对，按基础配置coverage/slices选择切片。未知类别完全不生成训练查询；已知类别在某片缺如时保留该类别真实阴性查询，不要求每片阳性。语义标签按同类8邻域连通分量构造真实实例，框来自实例像素；不使用框或标签作为模型输入提示，文本来自固定类别映射。当前官方实例损失缺少像素忽略区域接口，遇到该区域明确终止，不将其作为背景监督。

已有预处理路径可通过--prepared/--preprocessed-source指定登记JSON：format为medsam3_training_slices_v1，samples每项包含case_id、slice、file和source_stamp；file指向已有NPZ，其中rgb为uint8[H,W,3]、labels为整数[H,W]、valid为bool[H,W]。source_stamp含image、label各自的[字节数,mtime_ns]，必须对应既有源清单。已有RGB不重复窗化，官方1008变换仅在构造模型输入时执行；输入仍需保留原始来源登记。

### 如何预处理

默认prepared为null，训练自动调用training_data.read_slice读取绑定的CT和标签，无需先执行独立预处理命令。先按coverage/slices选取原始轴向切片image[:,:,k]，转置为行j/列i；默认将HU截取到[-160,240]，线性映射并取整为uint8，再复制成三通道RGB。标签使用相同切片和转置，保留原始类别编号。同类像素按8邻域构造实例掩膜及框，固定类别文本由配置提供。

原始切片和已有NPZ均在构造模型输入时执行作者变换：Resize到1008×1008、ToTensor到[0,1]、以mean=0.5/std=0.5归一化到[-1,1]，框和掩膜同步变换。输入不做三维等间距重采样；作者Excel间距和共享数组索引用于来源、网格核对，原始空间假设见下文。

已有NPZ保存的是上述窗化后的原尺寸RGB、整数标签和valid，尚未执行1008变换。复用时将登记JSON写入训练配置prepared，或执行：

```text
python -B run.py models medsam3 train --config PRIVATE_TRAIN_CONFIG --prepared PREPARED_INDEX
```

当前生产入口支持自动读取原图和消费已有NPZ，没有独立的models medsam3 prepare命令。局部测试中的--prepare-only用于两例输入构造检查；通用NPZ批量生成命令尚未提供。训练原图路径每次取片通过Nibabel读取，已有NPZ可避免训练中反复读取压缩NIfTI。

### 恢复兼容

恢复校验使用完整科学合同，数据、权重及词表按实际内容摘要绑定；精度、类别文本、预处理语义、global batch和优化配方保持检查。workers、prefetch、CPU预算、RAM/显存限额、等待及运行路径可调整，恢复后保留原训练身份。源码摘要保存在来源记录中，源码变化不会单独导致科学身份改变；更改科学行为仍须更新合同。

旧摘要格式仅接受legacy_resume.json登记来源及可核验的原合同。原配置能重建旧摘要时直接核验；调整旧运行字段前须保留摘要与检查点一致的resume-proof.v1.json。缺少可核验来源时明确拒绝。该规则支持登记的c245efac/222eaa53实现，不承诺任意历史检查点兼容。

完整优化器更新边界允许在固定global batch下改变rank数；原rank恢复已保存RNG，新rank按main的原则确定性派生随机状态。拓扑或实现发生变化时记录迁移，不能据此承诺逐位相同的数值轨迹。待完成验证状态写入latest，恢复时先补验证再继续训练；没有该字段的旧检查点保守地补做验证，最终步也执行此检查。

```text
python -B run.py models medsam3 check-training --config PRIVATE_TRAIN_CONFIG
python -B run.py models medsam3 train --config PRIVATE_TRAIN_CONFIG --stop-after 1 --deadline UNIX_SECONDS
python -B run.py models medsam3 train --config PRIVATE_TRAIN_CONFIG --resume --stop-after 1 --deadline UNIX_SECONDS
python -B run.py models medsam3 validate --config PRIVATE_TRAIN_CONFIG --checkpoint best --deadline UNIX_SECONDS
```

CPU按workers/prefetch有界预取真实切片；读取线程和Torch主线程合计受cpu_threads预算限制。训练必须显式选择CUDA，官方损失直接执行Triton内核。GPU按显式精度运行原生前向/反向，使用AdamW、warmup及cosine学习率。整机80%/项目100GB和显式ram_limit_bytes继续约束进程组；显存额度取配置上限与实际空闲扣除公共预留的较小值，至少保留1GiB。配置限额表示允许的上限，实际分配和峰值另行测量，不自动缩小模型或分辨率。

每次完整更新原子保存latest.pt；验证平均官方损失改善时保存best.pt。检查点含全部医学LoRA张量、优化器、调度器、随机状态、更新位置、最佳值和来源身份。暂停边界保存latest，释放模型及优化器后等待，再从检查点真实恢复；固定deadline不续时。另保存latest_lora_weights.pt、best_lora_weights.pt，直接把其路径写入已有预测配置的lora_weights即可使用训练结果，其他输入和预测命令保持一致。

训练检查点含优化器状态，容量大于仅推断LoRA；模板会保留best/latest及两份纯LoRA导出，实际测试前需按其总量申请产物范围。Triton、Torch、Hugging Face、Matplotlib和CUDA缓存及临时文件均定向到该训练目录的runtime-cache子目录，纳入同一产物范围。单GPU微调梯度、检查点恢复、CPU预取与GPU协同、训练后预测已在两例范围实测；Linux及完整多GPU训练尚未实测。

## 输入、空间和标签

显式data_root绑定已有CHD1282原迁移清单及冻结cohort；保留其患者角色，不把清单中的点号数据根解释成源码目录。预测仅从所选记录提取图像和空间/监督声明，不打开标签文件。评价为独立命令，此时才读取标签路径。

十类固定为LV、RV、LA、RA、AO、PA、Myo、SVC、IVC、PV，对应1至10，0为背景。英文提示在config.py固定，不依赖病例标签中的类别是否存在。未检出时该类无前景；多实例按检测分数进行掩膜融合；类别重叠时高分实例优先，同分时较小class_id优先。检测阈值和NMS阈值预先设置，不以测试标签选择。

RAS仅为经抽查支持的研究约定，原数组(i,j,k)的+i右、+j前、+k上。输入源记录必须有作者Excel逐例spacing及证据；图像原始头和affine完整记录，研究affine单独保存，内部原点为首体素中心零。图像/标签原点差不触发标签平移；评价使用显式shared_index_excel共享数组索引合同，不能据此宣称已恢复扫描仪物理坐标或已证明逐体素解剖对应。

每次按k取image[:,:,k]，转置为行j/列i，再灰度复制RGB，使用官方1008变换；返回时先恢复原切片大小，再转置回i/j。HU取NIfTI实际缩放值属于项目假设，证据通过intensity_evidence记录。固定CT窗默认[-160,240]为本工程设计参数；窗化线性映射到uint8，不采用逐片min/max。明确的windowed_uint8可以直接输入，标准化值必须提供mean/std；不尝试恢复已截断的信息。

预测输入压缩NIfTI复用artifacts/nifti.py的有界解压，每个病例、每种原件只生成一份.nii映射及完成记录。恢复时核对已登记的来源路径、大小、mtime及空间合同，不重新解压；直接提供未压缩原件时原地映射。缓存不能跨不同来源合同误用。训练恢复的科学合同另计算来源文件内容摘要；原始数据只读。

## 覆盖、保存与恢复

coverage=all覆盖全部k；coverage=selected需要逐例指定零基切片索引，仅证明部分切片流程。每片完成后先原子提交slice-k.npy，再原子提交case.json的完成范围。新进程只计算未提交的切片；文件缺失、来源或科学设置改变直接失败。--stop-after-slices仅在完成规定新片数后正常停于提交边界，不代表请求范围已经全部完成。

同一worker只初始化一次基座和LoRA。每个切片的类别结果在内存融合，不保存PNG，不逐文本重载模型。全部请求范围完成后输出原数组形状的prediction.nii.gz，保留原图空间头；输出标签dtype改为uint8、强度缩放改为1/0。未计算切片填255，不能按背景解释。case.json记录覆盖和原始头内容、研究空间及变换。独立评价只读取已完成的请求切片，忽略未覆盖区域，并按清单处理未知类别、忽略标签；指标保留体素数及Dice。

切片事务的待提交文件在进程中断后可以重新计算；没有完成标志的解压文件只在同一已登记的专属目录重新生成。正式输出由调用方保留，微型验证必须由监督器先记实际耗时/速度/容量/峰值和退出证据，再自动清理本次独占产物，不删除原件或共享依赖。

## 环境、资源与权重

父进程复用主工程ResourceSession和公共多进程启动器；默认min(100GB,整机80%)、共享资源目录登记和准入等待，每rank按预算逐片供数，不继承Q3局部测试豁免。GPU准入在公共显存预留之外增加显式estimated_vram_bytes预算，此值是保守估计，不能称为实测峰值；模板请求的卡数和容量须符合实际设备。不会静默切换CPU、精度或缩小分辨率。日志按阶段、解压块、病例、切片、模型加载和复用输出；worker有显式时间上限。

模型worker使用指定Python。启动前在该解释器的-I -B模式只读核对sys.executable、numpy版本/文件和torch文件；numpy须小于2，两项依赖均须来自该解释器prefix。spawn启动数据中的sys.path替换为该解释器实际路径及本工程源码路径，同时临时移除PYTHONHOME/PYTHONPATH并禁用user site；启动完成恢复父进程设置。该实现显式使用CPython multiprocessing.spawn准备接口，接口缺失即失败。子进程再次核对实际导入证据后才加载模型；独立环境路径隔离已通过本机真实子进程检查。

官方代码Git版本须固定且已跟踪源码干净；词表、配置、基座和LoRA须为本地有效文件。构建器设置load_from_HF=False，所有worker使用离线模式；基座detector权重严格加载，LoRA键集合和加载结果必须完整匹配。尺寸错误或缺失直接终止，不能换用普通SAM3或其他医学模型。

医学LoRA模型卡标记Apache-2.0；SAM3基座使用SAM License且需Hugging Face访问许可，不能将组合描述为单一Apache授权。上游作者仓库独立许可证仍需核实，未澄清部分保持外部依赖，不随本工程公开分发。依赖、词表、权重长期保留的位置和下载峰值需在执行前登记许可，本模块不自动安装或下载。

来源：

- https://arxiv.org/abs/2511.19046
- https://github.com/Joey-S-Liu/MedSAM3
- https://huggingface.co/lal-Joey/MedSAM3_v1
- https://huggingface.co/facebook/sam3
## 医学LoRA微调接入记录（2026-11-23）

目标：在现有独立分支，从现有MedSAM3-v1医学LoRA继续训练，复用原生SAM3完整图像模型、1008输入和官方检测/掩膜损失。保留现有预测入口及其他模型。

微调入口为check-training/train/validate；输入引用冻结病例清单、作者间距和可选已有切片NPZ。使用官方Datapoint/collator、匹配器及分类/框/掩膜损失，未知类别不生成查询，真实阴性保留；出现像素忽略区域则拒绝该样本。CPU有界读取与预取，GPU BF16，复用公共准入及暂停检查。原子保存LoRA、优化器、随机状态、步数、最佳验证值和来源身份，另导出兼容预测的纯LoRA权重。退出续训及资源暂停后的恢复读取真实检查点。

2026-11-24材料核对：医学LoRA与原生sam3.pt已齐备。原生权重大小3,450,062,241字节，SHA256为9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e；用户提供文件及长期保存副本均与facebook/sam3固定版本3c879f39826c281e95690f02c7821c4de09afae7的官方文件记录一致，未进行权重格式转换。已完成下述两例真实局部测试。

## Windows独立Conda环境（2026-11-24）

依赖清单为requirements-medsam3-windows.txt。已安装Python3.11.18、NumPy1.26.4、PyTorch2.9.1+cu126、torchvision0.24.1+cu126、triton-windows3.5.1.post24与Decord0.6.0，pip check通过。Triton采用维护者提供的Windows发行包，版本匹配依据为其[Windows说明](https://github.com/woct0rdho/triton-windows/tree/readme)。

tests/verify_medsam3_environment.py实际导入固定作者的infer_sam、lora_layers、模型构建器、Datapoint/collator、匹配器和官方损失，检查实际依赖属于独立解释器，并确认CUDA可识别。本机该检查耗时16.54秒，病例读取0、训练更新0；未创建模型，未执行CUDA内核，不据此认定显存容量、真实损失反向或模型恢复已通过。

```text
conda create -n chd-medsam3 --override-channels -c conda-forge python=3.11 pip "vc14_runtime>=14.42"
conda run -n chd-medsam3 python -m pip install --index-url https://pypi.org/simple -r requirements-medsam3-windows.txt
conda run -n chd-medsam3 python -B tests/verify_medsam3_environment.py --official-root OFFICIAL_MEDSAM3_ROOT
```

私有运行配置中的python应指向该独立环境的解释器；共享研究环境和显卡驱动保持原配置。安装日志、完整版本清单和环境检查记录保存于私有安装目录；完成后清理本次专用安装缓存，保留可复用环境与记录。

## 两例局部联测（2026-11-24）

tests/verify_medsam3_local_workflow.py使用显式指定的冻结train/development各一例，按各自体积深度的中间索引取一片，训练查询为主动脉。原图与标签的SHA256、来源路径、患者分离、作者间距及共享数组索引检查通过；原始affine差异保留。真实窗化RGB与NPZ保存后重读逐元素一致，作者Resize/Normalize、实例构造和collator实际生成[1,3,1008,1008]图像及对应文本、框和掩膜；workers1/prefetch2读取检查通过。

最终实现于本机RTX4060 Laptop完成两次真实更新：首次7.82秒，退出并恢复916组优化器状态后的第二次4.74秒；两次LoRA参数变化量均大于零，最终优化器步数均为2。最佳检查点来自第1次更新，重新加载后的验证损失6.983952045440674，与保存值相同。该检查点完成验证病例一个切片的十类预测，计算耗时7.00秒；NIfTI形状、已计算切片和未计算区域255检查通过，独立评价通过。主动脉该片Dice为0.01515，只证明有限流程可执行，尚未验证可用分割效果或全量稳定性。

最终实现的完整局部流程含等待耗时255.97秒。监测的CLI及其子进程RSS峰值2.544 GiB，训练PyTorch显存保留峰值5.877 GiB，预测显存保留峰值4.582 GiB；测试监督脚本自身RSS未计入该进程组值。同一两例在整合和审查后分别执行一轮，每轮两次更新，累计四次完整模型更新；两个运行具有独立检查点身份，未延长正式训练。

加载使用Accelerate空参数构建及PyTorch assign加载，原生图像模型所需参数严格完整；基座中的交互组件参数按官方图像结构筛选。LoRA注意力使用[PyTorch SDPA](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html)，保留实际投影、缩放、掩膜及训练dropout。tests/verify_medsam3_attention.py用官方词表、真实医学文本、基座文本层及医学LoRA，完成两种张量排列和六种掩膜形式的12项输出及梯度对照；FP32输出最大绝对差2.61e-6。

capacity_probe_bytes默认为0。--capacity-probe显式启用首次有界容量检查，连续观察共享GPU至少30秒，并检查利用率及“显存上限加预留”的真实空闲量；工作进程使用PyTorch分配器上限，至少保留1 GiB显存。此模式不生成假定容量记录，实际峰值保存在本轮报告，普通共享准入仍要求同配方实测记录。GPU容量身份按权重/配置、查询数、阶段、精度、实现及依赖版本区分。主机80%、进程组16 GiB及固定截止继续生效。

现有加速包括低内存加载、SDPA、已预处理切片复用、有界CPU预取、线程预算、GPU BF16和作者训练激活检查点。训练的同片多类别查询共用图像编码；预测仍按类别执行完整前向，尚未实现跨类别图像特征缓存或跨片批量预测。实际吞吐提升尚无同条件对照结果。输入身份、未知类处理、非有限损失/梯度检查、原子检查点、优化器/RNG恢复、资源等待和固定截止构成运行保护；退出恢复已实测，资源暂停后的完整恢复尚未实测。

本次两个整合回归目录和分布式检查共清理169个切片、检查点、预测文件和缓存，释放2,514,960,716字节；保留58个日志、配置及报告，共194,503字节，保留至用户主动删除。私有验收记录为multigpu-acceptance.json，清理记录为multigpu-cleanup.json；原始病例、共享依赖及正式权重保持原样。可用--prepare-only单独运行真实输入构造检查，该模式的通过只覆盖预处理。

## 固定全局批量的多卡执行

公共配置以main为准。MedSAM3复用ResourceSession、ResourceDemand、HostCoordinator、layout、distributed_backend、all_states和synchronize_gradients，资源等待、CPU及主机内存保护沿用公共实现。模板配置为双卡、全局batch4、CPU总线程4；RAM声明及工作区按全部rank累计。单卡检查显式设置gpu_count1及batch1，不将双卡请求自动替换为单卡执行。

每个rank持有完整原生模型，按公共layout分担固定全局批量，并逐样本累积官方损失。每个样本损失除以global batch；各rank的可训练LoRA梯度求和后统一裁剪、更新，某rank未使用而其他rank使用的参数补零参与归约。[2,2]和[2,1]分别对应全局4和3，不随卡数增加采样量。完整检查点保存卡数、global batch、份额及逐rank的Python/NumPy/Torch/CUDA RNG。在完整更新边界可改变拓扑；精度、数据和科学配方继续校验，公共梯度归约源码摘要保存为来源证据。

训练每次全局更新的读取池关闭后才验证。验证按相同轮次数同步，各rank每轮最多读取一个样本；该轮无样本的rank同样经过资源边界。预测按病例分配到各rank，切片进度由病例独立提交。--stop-after-slices使用全组共享额度，中断报告保留已完成病例；父进程合并各rank结果。公共启动器记录各子进程出生身份，任一rank失败、取消或达到截止时停止本组。

tests/verify_medsam3_distributed.py使用真实官方文本层及医学LoRA，实际两进程CPU/Gloo完成[1,1]、[2,1]、[2,2]归约检查，最大梯度绝对差3.73e-9；逐rank RNG实际保存/重读、完整边界拓扑检查、新rank确定性随机状态派生、全局预测额度和空验证rank同步检查通过。实际不存在的检查点使一个rank失败，监督器停止同组其他rank，退出及资源释放检查通过。该检查使用main现有Torch2.12.1环境；真实文本/权重材料由原生MedSAM3环境生成并在结束后清理。原生Windows Torch2.9.1的Gloo初始化在本机失败，此环境的完整模型检查使用单GPU。

多GPU训练需要提供NCCL的目标环境；本次没有实际多GPU/NCCL硬件验证，未确认多卡完整模型训练、恢复、按病例并行预测或持续吞吐提升。显存容量按每卡完整模型核算，不将多张卡的显存合并成单模型容量。资源暂停后的完整GPU恢复仍需目标环境实测。

## 运行资源变更后的恢复检查（2026-11-24）

同一冻结训练及development各一例、各一个主动脉切片，旧c245efac实现真实更新一次后保存检查点。新版将CPU线程4改为2、读取线程1改为0、预取2改为1、RAM上限16改为12 GiB、显存上限7改为6.5 GiB，实际恢复916组优化器状态并完成第二次更新，所有Adam步数为2，原训练身份保留，LoRA变化量大于零。第一、第二次更新分别11.70秒和4.68秒；训练PyTorch显存保留峰值5.877 GiB。旧阶段CLI进程组RSS峰值2.461 GiB，新恢复阶段RSS峰值未测量。

新旧合同均拒绝精度、global batch、学习率及来源类别改变。额外检查在相同两例中各选相邻两片，仅构造原图来源合同，不执行模型更新；真实最终步检查点重新恢复并补做验证，优化器与LoRA逐元素保持相同，validation_pending清除。该补充流程耗时167.47秒。两rank真实文本LoRA/Gloo检查通过；六个命令接口串行检查通过，Windows并行CLI受到公共代码锁限制。

本轮完整模型更新共两次，检查范围不包含全量效果。测试目录resume-compat-regression保留resume-final-report.json、resume-boundaries.json、resume-cleanup.json及运行日志；已清理78个切片、检查点和缓存文件，释放616,788,270字节，保留记录小于20 MiB，至用户主动删除。具体来源路径、摘要、分阶段耗时及未测量项见私有报告。

## 检查点与输入身份接口

科学合同schema3按病例保存来源、几何、类别及切片名单。输入身份使用冻结清单中已登记的SHA256以及实际文件大小和修改时间；初始化材料使用大小和修改时间。启动与恢复不重复计算大文件内容摘要。这些元信息不能检测刻意保持大小和修改时间的内容变更，跨机器迁移需要保留时间戳并核对原始清单。schema2旧合同首次迁移仍按实际内容摘要核验，成功后保留原训练身份并保存schema3。

新检查点的latest.json与best.json指向各自的state-*.pt完整状态文件。写入使用独立文件，元信息最后原子提交，提交后删除该指针原来的状态文件。完整状态包含LoRA、AdamW、调度器、逐rank RNG、更新步数及validation_pending；父进程读取JSON，rank只读取一次完整状态。无JSON的旧latest.pt/best.pt通过显式兼容入口读取。程序调用使用checkpoints.checkpoint_path解析实际文件，勿依赖新运行始终存在固定latest.pt。

latest_lora_weights.pt与best_lora_weights.pt继续提供预测所需纯LoRA导出。validation_pending为真时，恢复先完成验证并更新最佳检查点，再允许训练下一次更新。--stop-after控制新增训练更新数量；验证会读取配置中的全部验证切片，不能用正式验证队列的--stop-after 1代替有界短测。

恢复检查保留LoRA键集合、形状与精度、优化器设备及更新进度检查。日志中的same_topology_implementation仅说明拓扑及实现相同；逐位数值复现须由连续运行与跨进程恢复的真实对照确认，不能根据状态加载成功推断。

tests/verify_medsam3_local_workflow.py --runtime-matrix使用训练、验证各一例、每例两张相邻真实切片，比较连续两次更新与跨进程两次更新，并在第二次更新后的验证提交前停止本组进程，再零更新恢复验证，最后执行一片预测。测试限四次训练更新、30分钟、800文件和4 GiB。该范围覆盖本机单GPU BF16单类别；服务器FP32双GPU/NCCL和完整验证队列仍需实际验证。

2026-11-29本机实际完成四次更新、验证前中断后的零更新补验证及一片预测。切片NPZ与原始读取逐元素一致，恢复916组优化器状态；补验证期间LoRA和优化器保持相同。连续与跨进程分组的最终RNG、调度器及步数完全相同，LoRA最大绝对差1.480216e-4，AdamW状态与最佳验证损失也有差异，严格数值对照记为失败。第一步退出前已出现数值差异，具体算子根因尚未通过隔离试验确认；不能将该结果表述为逐位复现通过。最后源码的显式latest验证读取两片，损失7.866414785385132，与补验证一致，新增训练更新为0。

同日零更新数值诊断调用正式训练共用的official_criterion/official_loss，对同一真实训练切片重复两次前向/反向，每次恢复相同RNG，不创建优化器。损失均为59.67008590698242，参数和缓冲区保持相同，RNG相同，854组梯度仍有差异，最大绝对差0.75。独立严格确定性检查完成前向后，反向实际报grid_sampler_2d_backward_cuda没有确定性实现。该证据确认当前计算图的CUDA复现限制，差异可以在没有退出恢复时出现；尚未确认所有差异的唯一算子来源，原连续/恢复逐位对照继续保留失败。普通模式仍可运行，对最终Dice的影响未由该零更新诊断测量；严格标志仅用于诊断进程，未修改正式配置或官方计算图。
