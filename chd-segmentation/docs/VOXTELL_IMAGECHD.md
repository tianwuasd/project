# 2026-12-05_模型未提供_代码助手3_VoxTell ImageCHD实验接口

## 2026-12-09_N1_解释器入口与自动准入

配置中的`python`保留虚拟环境启动入口的绝对路径，允许该文件为符号链接；环境检查同时记录真实`sys.executable`、`sys.prefix`和Torch版本。准入前要求可见卡数不少于world，双卡要求Linux/NCCL；准入后由已登记的真实worker检查恰好两张可见卡及所选卡BF16能力。

已有未训练实验通过`scripts/voxtell_imagechd.sh repair-config`修复。该动作使用显式`VOX_NATIVE_PY`和新部署SHA对应的`VOX_BACKEND_ROOT`，核验12个原生接口摘要，保留原字节备份，只更新解释器、后端路径、自动选卡及等待设置。科学配方、划分、资产摘要和精度保持原值；存在活动锁或训练产物时拒绝。随后`check`继续核验全部原位来源和模型材料。重复相同修复保持配置mtime。

新配置及该修复动作显式设置`gpu_ids=null`、`max_wait=null`、`host_max_wait=null`、`memory_wait_seconds=null`，资源不足时持续等待，可用SIGTERM取消后台启动器并按归属收尾；硬上限不可能满足、未知计量、实际模型错误仍直接失败。已有其他模型缺省的30秒主存等待不变。等待日志位于实验`logs/resources-train`，成功准入后才创建`train`；已有完整检查点继续使用`resume`。Linux真实双卡、NCCL及长期等待仍需目标环境验证。

## 2026-12-07_模型未提供_N1_双卡独立配方

`prepare-imagechd --world-size 2`创建`voxtell-ddp2-v1`科学合同，要求两张CUDA卡和真实NCCL。每rank一个已知case/query，global batch2；原seed的每epoch排列接为连续流，更新消费两个连续位置，跨epoch不重复填充或丢弃尾样本。逐样本原BCE+Dice等权平均梯度，原SGD、momentum、学习率和clip不变；不同global batch不声称与单卡轨迹等价。新合同记录world/batch、归约、采样和rank种子，单卡检查点禁止跨模式恢复。

rank0原子写完整模型、optimizer和两rank四组RNG/全局游标，验证pending、latest/best及原指标摘要均纳入恢复校验。恢复同时核实际GPU架构/NCCL版本；各rank真实参数探针与原检查点比较。七类验证沿原冻结角色按case分片，空片也参加合并，按原病例次序归并计数；原七类有效分母及best门槛保持。主资源会话先登记两rank的真实PID/出生身份，再发送模型载荷；两rank完成计算后继续等待，父端核监控并停止后放行退出。

脚本设置`VOX_WORLD_SIZE=2`、`VOX_GPU_IDS=auto`，默认独立目录`voxtell-imagechd-fold0-bf16-ddp2-v1`。自动模式取消父进程GPU掩码，公共准入选择两张空闲卡，再按实际UUID限制模型进程；显式`2,3`仍可限定选卡范围。总主存声明96GiB、CPU32线程，显存估计每rank16GiB另加原安全预留；整机5%余量、排他GPU准入和未知状态拒绝保持。配置/预测/评价仍使用同一实验合同，推断调用单GPU，微调调用两GPU。原单卡默认目录与参数保持，已有单卡run不迁入双卡目录。

本机实核仅一张RTX4060 Laptop 8188MiB，Python3.10.22/Torch2.5.1+cu124的Gloo可用、NCCL不可用。当前双卡代码只作源码准备；本机真实Vox参数通信组件与Linux两卡完整decoder的两次更新/一次新进程恢复分别验收。旧单卡投影层结果不用于声明双卡已通过。新批次产物、时间和资源单独确认，服务器命令交用户执行。

本模块新增显式`cht-voxtell-imagechd-v1`实验协议，原1–2例有限诊断协议及其次数上限保留。当前源码准备不等于完成正式训练或部署；目标服务器需要先具备包含本模块的固定CHT、与backend.py逐文件pin一致的VoxTell/hc06、两套可用Python及原模型材料。不能把本地分支提交当作服务器已经更新。

模型环境按作者pyproject.toml：Python>=3.10，torch>=2.1.2且排除2.9.*，nnunetv2>=2.7、dynamic-network-architectures>=0.4.1,<0.5、acvl-utils>=0.2.3,<0.3、numpy>=1.24，另有nibabel/SimpleITK/positional-encodings/einops/tqdm/transformers>=4.56,<6/huggingface_hub及工程所需packaging、psutil、filelock、pyyaml。服务器既有MedSAM3 Torch2.9.1不符合这一作者约束，不能直接用作VX_PYTHON。本机既有实测环境为Python3.10.22/Torch2.5.1+cu124/NumPy1.26.4；服务器依赖和CUDA仍须实核。本模块不自动安装或下载模型。

## 输入、提示和监督

使用已绑定的ImageCHD原始NIfTI清单与冻结fold0：53主训练、13辅助训练、10验证、33测试。病例级研究划分，患者级隔离尚未认证。训练共有449个已知病例—目标组合：13辅助例Myo未知，另外20例的冻结额外标号按ignore_label_ids排除。已知缺如与未知分开，已知目标允许全零真值；未知目标不进入损失或Dice分母。

|类别|作者bank中的精确query|
|---|---|
|1 LV|left ventricular cavity|
|2 RV|right ventricular cavity|
|3 LA|left atrium|
|4 RA|right atrium|
|5 Myo|myocardium|
|6 AO|aorta|
|7 PA|pulmonary artery and branches|

ImageCHD专用来源合同由N4 `imagechd_source_contract()`自动生成。CHD-Bench固定da9690f4067855a376c022fee543bd36dfb49cfe的ImageCHD loader说明原数组LPS与占位头；固定强度来源和摘要在N4合同中。实际读取核原NIfTI scaling符合slope=1/inter=0，在reader-scaled原始值上恰好减1024一次，标签不减。按LPS及冻结作者spacing进行可逆内存轴变换，再执行作者非零裁剪/ZScore/原192³；不修改原文件或创建CT副本，不输入已校正/窗化/ZScore/B2ND缓存。输出逆回原数组并使用原CT头。原占位头保留与真实扫描仪方向认证分别记录，physical_registration_verified=false；不能凭占位I推断真实RAS。

作者原始v1.1 checkpoint、plans、文字bank保持内容SHA绑定。直接预测称作者原始权重基线；作者预训练与ImageCHD的重叠尚未核实，不声明独立零样本泛化。

## 配置生成和检查

下列环境变量是目标机实际路径；CHT/course/ImageCHD路径采用既有工程约定，VoxTell材料和Python在目标机现存情况仍须核验。配置生成只读取原清单/划分、材料内容摘要和影像头，0模型/体素。写出两个配置文件，不要求用户编写逐例JSON，也不修改共享原清单。

```bash
ROOT=/data4/zhangruichen
CHT_ROOT="$ROOT/code/chd-segmentation"
COURSE="$ROOT/course/chd-segmentation"
: "${CHT_PYTHON:?指定已核CHT环境解释器}"
: "${VX_ROOT:?指定含hc06的固定VoxTell工程根}"
: "${VX_PYTHON:?指定已核VoxTell环境解释器}"
: "${VX_MODEL:?指定原v1.1模型目录，含plans.json和fold_0/checkpoint_final.pth}"
: "${VX_BANK:?指定原作者text_embeddings.npz}"
EXPERIMENT="$COURSE/experiments/voxtell-imagechd-fold0-bf16-ampere-v1"
export CHD_RUNTIME_DIR="$EXPERIMENT/runtime" PYTHONDONTWRITEBYTECODE=1
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell prepare-imagechd \
  --root "$ROOT" --backend-root "$VX_ROOT" --model-dir "$VX_MODEL" \
  --embedding-bank "$VX_BANK" --python "$VX_PYTHON" --fold 0 \
  --manifest "$COURSE/inputs/imagechd_manifest.json" \
  --cohort "$COURSE/inputs/imagechd_splits.json" \
  --output "$EXPERIMENT/config" --updates 1000 --learning-rate 0.001 \
  --precision bf16 --ram-bytes 51539607552 --vram-bytes 17179869184 --cpu-threads 16
CONFIG="$EXPERIMENT/config/voxtell_imagechd.yaml"
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell check --config "$CONFIG"
```

服务器脚本显式使用48GiB RAM/16GiB显存工作集估计、16CPU线程和单GPU BF16，尚未在服务器实测；公共整机5%保留及GPU余量另行执行，容量不足明确停止。CLI省略--precision时仍为FP32，CPU技术配置仅允许FP32，batch1、无固定运行截止。新生成配置显式保存TF32和cuDNN benchmark；固定FP32对照需--no-tf32 --no-cudnn-benchmark，恢复核同一科学与runtime合同。完整decoder反向及Linux容量仍未验。`prepare-imagechd`输出按原头体素数估算的二值文件/检查点峰值磁盘预算，实际压缩比未知；失败现场需另诊断。已绑定manifest是前置，缺失时明确失败，禁止为本实验批量改写其他项目配置。

## 作者直接预测与独立评价

预测不读取GT体素，全部七query一次联合调用作者完整滑窗与原阈值，输入只做一次SHA、解压、HU/LPS和作者预处理，结果为七份独立二值NIfTI。模型参数FP32；--inference-precision author保持作者CUDA FP16前向，fp32显式关闭autocast，bf16要求真实硬件支持。累加默认FP16，--accumulation-policy auto按明确授予显存、实时余量、最多12GiB累加和4GiB前向规划余量选择设备；cpu固定CPU，cuda准入不足直接失败。实际policy写入冻结记录，不声称这些模式数值相同。评价单独读取原GT，核CT/GT与预测网格、输入输出内容摘要及同一固定模型；同命令已核文件不重复整文件SHA，按工作区上限并行病例。Dice只统计已知且非ignore体素；真值与预测都为空时记null并从该类均值排除，逐类保留真实缺如计数。

```bash
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell predict --config "$CONFIG" --role validation --output "$EXPERIMENT/author-val" --execute
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell evaluate --config "$CONFIG" --role validation --prediction-dir "$EXPERIMENT/author-val" --output "$EXPERIMENT/evaluation/author-val.json"
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell predict --config "$CONFIG" --role test --output "$EXPERIMENT/author-test" --execute
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell evaluate --config "$CONFIG" --role test --prediction-dir "$EXPERIMENT/author-test" --output "$EXPERIMENT/evaluation/author-test.json"
```

省略`--execute`时train/predict只核元数据。技术预测与评价可显式`--case`限定原角色中的1–2例，输出scope为subset，不等同完整test；正式命令省略病例参数，要求整个冻结角色。

## 完整decoder有限容量确认与正式训练

encoder冻结，原图像decoder与图文融合参数训练；原192³不变。SGD、momentum0.99、Nesterov、weight_decay0、clip_norm12、恒定学习率0.001为本项目微调配方，未声称作者原训练复现。每次从449个已知case-query对的确定性全排列取一个query，以局部seed随机取192³补丁；数据顺序和crop_seed进入日志，恢复保存epoch/cursor及RNG。默认1000更新、最多1000尝试；每100更新或600秒保存。每200更新及结束时完整验证10例七类，按有效监督类宏平均Dice选择best，test不参与；默认无早停。全图验证对10例分别执行七query联合整例滑窗预测，正式队列耗时尚未测量，不能套用单aorta耗时作为正式七类性能。

以下阶段分别等待相应服务器运行许可；当前仅提供命令，不执行。容量确认的stop_after是绝对更新数，正式合同不变。

```bash
TRAIN="$EXPERIMENT/train"
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell train --config "$CONFIG" --output "$TRAIN" --stop-after 1 --execute
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell train --config "$CONFIG" --output "$TRAIN" --resume --stop-after 2 --execute
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell train --config "$CONFIG" --output "$TRAIN" --resume --execute
```

检查点是完整network_weights、optimizer、scaler、RNG、attempt/update、采样游标和pending验证状态。先写唯一generation，再一次原子提交checkpoints.json，内含latest与best两条记录，两者可共享同份文件；只清理已退出引用的旧本任务generation。恢复核内容SHA、科学合同、参数范围及实际运行条件，先补pending完整验证再做下一更新。完整val指标使用唯一文件名并与检查点状态绑定，重做不会覆盖旧记录。常规保存不进行重复全量反序列化。未完成step不提交状态；未提交日志可能重放，日志update不能简单相加。训练成功后再启动独立预测，避免继续训练时清理正在被外部使用的旧generation。

2026-12-05，模型未提供，代码助手3：局部实际验证可显式使用prepare-imagechd的--technical-cases（原fold中合计最多2例，必须包含训练与验证）、--data-root和--trainable final_mask_projection；技术累计尝试最多2次。病例来源只在内存绑定，角色不变，原清单不写回；该合同及参数范围进入科学摘要，不能恢复到正式完整队列。没有technical字段时仍要求原完整decoder与完整划分。到达--stop-after且验证到期时，提交真实pending后退出；恢复先完成该验证，再执行下一次更新。技术验证缓存保留到获准批次统一清理，正式训练仍即时清理成功的验证缓存。恢复额外记录小型参数探针、RNG及真实游标核对，未据此声明全部参数逐位数值等价。

```bash
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell predict --config "$CONFIG" --role validation --checkpoint "$TRAIN/checkpoints.json" --output "$EXPERIMENT/finetuned-val" --execute
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell evaluate --config "$CONFIG" --role validation --prediction-dir "$EXPERIMENT/finetuned-val" --output "$EXPERIMENT/evaluation/finetuned-val.json"
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell predict --config "$CONFIG" --role test --checkpoint "$TRAIN/checkpoints.json" --output "$EXPERIMENT/finetuned-test" --execute
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell evaluate --config "$CONFIG" --role test --prediction-dir "$EXPERIMENT/finetuned-test" --output "$EXPERIMENT/evaluation/finetuned-test.json"
tail -f "$TRAIN/worker.log"
```

训练事件与每次完整val指标保留；完整指标/检查点提交后清理本次val临时二值结果。中断留下的pending与未完成val目录保护至诊断后按归属清理。原权重、CT/GT和旧模型结果不删除。

## 验证边界

2026-12-05，模型未提供，代码助手3：组合f8f321d3282f5c04924a80efcec94a2c15ca767b与原生366ed89在Windows本机完成ImageCHD原辅助训练/验证各一例的真实HU/LPS、GT原数组及原affine往返、192³准备和ignore检查；辅助训练例未知Myo排除。累计两次模型调用、一次真实FP32 final_mask_projection更新，4,261,920个参数对应四个非零有限梯度张量，权重与bias探针实际变化。

完整网络及局部optimizer/scaler/RNG/采样状态已真实保存并由新进程读取恢复；Python、NumPy、Torch CPU/CUDA RNG相等，四个参数共800元素探针一致，epoch/cursor与pending_validation=1恢复。恢复后的七类单例预测完成350窗口，随后冻结记录因NumPy float32摘要序列化失败，未生成完整val指标/Dice，也未完成pending及第2次更新。父端另记录退出附近USS/PSS采样access_denied异常，触发先后未认证，未推断OOM。本批临时产物已清理，首次工具输出失败和后续生产失败均保留于受控报告。

fa8b9311修复原生元数据进入冻结摘要前的JSON数值转换。随后独立获准的单例作者原始权重预测批次使用d360ec2a45382c261f910dd48fd87e20f62572e9与原生366ed89，1次模型调用、0更新，七类350窗口与完整冻结记录真实通过；恢复至原CT网格/affine和逐文件摘要均已核验。独立评价主体正常返回及写出指标，检查驱动误用原生Python3.10运行要求>=3.11的CHT评价，监控退出sys.exception错误使整命令FAIL；指标数值未被正式报告保留且随临时根清理，具体Dice不可复核。当前驱动已修正前端/模型解释器分工，评价环境和依赖预检位于模型加载前；真实零模型导入/接口检查通过，未增加模型调用。

2026-12-05，模型未提供，代码助手3：后续独立获准的两例技术批次使用组合b7f57ee27f17518ffd711e4248223fd3e89499b4与原生366ed89，PASS、主进程退出0。真实HU/LPS、GT原数组/affine往返、192³及ignore/未知监督检查通过。累计两次生产模型调用、两次FP32 final_mask_projection更新；第一次提交真实pending=1并退出，第二进程恢复全部记录的Python/NumPy/Torch CPU/CUDA RNG、四个参数共800元素探针及epoch/cursor，实际顺序为补验证1→更新2→末验证2。最终pending=null、completed_validation=2、cursor=2，latest=2、best=1，指标内容摘要与提交状态引用一致。

两次验证均为同一原验证例的完整七query、每query50个原192³窗口，累计700窗口。逐类Dice与交集/真值及预测体素分母已保存并复算，更新1/2后的七类宏平均为0.7409238836/0.7404983779；保留best=1符合实际指标。训练范围仅原project_to_decoder_channels[0]的4,261,920参数，两个更新均有四个非零有限梯度张量及权重/bias变化。验证采用作者CUDA FP16 autocast和CPU FP16累计。该单例极短局部训练结果不用于声明正式微调收益或独立零样本泛化，作者预训练重叠、患者级独立性和真实物理方向仍未认证。

总636.422秒，两次验证224.719/221.187秒。组USS采样峰4,874,874,880B，Torch allocated/reserved峰8,051,910,144/10,817,110,016B；allocator reserved不等于物理显存驻留，物理峰未独立测量。主进程和九个捕获成员按PID/出生身份确认退出、active登记为空；497个结束清单文件3,592,234,373B自动删除、临时根不存在，正式仅保留脱敏指标计数、报告与日志。此前失败证据保持，没有追加模型调用。

完整decoder反向及容量、正式队列/完整epoch、Linux/NCCL、多卡、长期运行、信号中断恢复及不中断训练与恢复训练数值等价仍未验。已有CHD1282单次局部更新及单aorta原网格导出保持其历史范围。未登录服务器、未安装；通用代码由负责人统一发布，实际部署和服务器实验状态以其交付记录为准。

## 2026-12-06_模型未提供_代码助手3_运行与复用

外部API固定4d01cbdf9616c89d818d25300dbeaf4f76fd127b及backend.py的十二个真实摘要。check启动实际模型Python子进程，核版本、全部工程依赖和所选设备；评价资源会话导入只在前端evaluate内部执行。CHT前端和评价使用Python>=3.11，模型环境Python>=3.10，两者路径分别保存。OMP/MKL/ITK线程在子进程启动前设置为获准CPU配额，OpenBLAS/NumExpr为1。

训练整卷采用workspace_bytes的75%字节LRU；根据原头保守工作区预先逐出、只保留无变更的只读数组，独立局部种子生成补丁。按绝对attempt有序载入，双线程预取当前及后续补丁，不推进主线程游标或全局RNG；验证及退出清空队列，恢复按原检查点epoch/cursor重新供数。命中、载入、逐出、实际驻留及供数时间记录在结果中。

scripts/voxtell_imagechd.sh的install-native优先从服务器code仓库的完整固定提交对象检出VoxTell；否则按同一固定SHA远端获取，验证提交及逐文件blob，不要求main仍停留该SHA。失败时只删除本次新建的未完成release。author/finetuned发现summary.json时调用verify-predictions，核当前合同、模型、原角色全部病例及七类文件完整性，成功后跳过predict并执行evaluate；已有同identity评价按原规则复用。部分输出、内容变化或身份不符直接失败，保留现场。

2026-12-07，N1：远端固定提交获取可显式设置`VOX_GIT_URL=https://gh-proxy.com/https://github.com/tianwuasd/project.git`，保持TLS、固定完整提交和逐文件blob校验；不更改服务器全局Git配置。双卡入口为`VOX_WORLD_SIZE=2 VOX_GPU_IDS=2,3`，独立目录`voxtell-imagechd-fold0-bf16-ddp2-v1`，global batch2与两rank独立RNG进入科学合同，禁止跨单卡/双卡恢复。每次全局更新包括两次rank的真实SGD更新，验证按原病例名单汇总七类计数。用户选择跳过新增本地动态测试，本轮只完成AST、差异与Bash语法检查；真实双CUDA/NCCL、完整decoder和双卡恢复尚未验证。

新BF16/TF32配方默认独立目录voxtell-imagechd-fold0-bf16-ampere-v1；可用VOX_EXPERIMENT显式指定同一course/experiments内的其他独立目录，并传递给后台阶段。已有FP32配置、检查点及冻结来源保持，不在原目录自动生成新配方。

显式技术ROI协议仅限冻结角色中的1–2例，声明固定中心XY宽192、256或320、保留完整Z，CT/GT同一数组区域，不根据标签选择位置。原manifest/cohort及原件不写回，派生输入以自己的SHA、实际ROI形状和原placeholder affine乘索引平移绑定；原SHA和数组bounds保留于technical_source及科学合同。仍执行原192³网络和七类有效分母要求，输出/评价标source_array_roi，不能声称全原CT或实际患者物理坐标已经验证。数据生成和保留按具体短测许可执行。

2026-12-06，模型未提供，代码助手3：320/full-z实际联合预测、冻结、独立评价及评价复用通过，原权重宏平均Dice为0.7713061；两次真实局部投影更新后的七类验证分别为0.7713566/0.7711228。新进程核四组RNG及800元素探针一致，先补pending=1，再更新2并提交末验证。worker已完成全部计算和检查点写出，外层资源采样在其退出期间报access_denied，整体记录PARTIAL，未伪称命令完整通过。原320联合/逐提示仅前三类完成相等核验；独立中央64³单窗口控制完成全部七类逐体素、文件SHA和数组SHA相等，其中四类为空。该输入不承担正式Dice或原320全七类等价证明。

父子完成握手覆盖训练和预测：实际worker结束计算与写出后提交阶段、科学身份和出生身份，等待父端；父端停止监控并传播已有监控错误，再允许该进程退出。诊断与全部必要对照完成前保留真实掩膜及receipt，模型harness退出后由外层核原owner及全部已知PID/birth、active和目录归属，再统一清理。

2026-12-06，模型未提供，代码助手3：新独立退出专项生产01fe1d6f/原生4d01cbdf通过两个真实runtime.run：更新1/pending提交/正常退出；新进程恢复Python、NumPy、Torch CPU/CUDA RNG及800元素探针，补验证1、更新2、末验证2/正常退出。两次资源会话返回时成员已退出且active为空，累计2更新/1训练恢复。固定中央192×192/full-z两原角色技术输入，原192³/FP32/关闭TF32和benchmark/CPU FP16累加，原七类有效分母条件保持；两次验证各2窗口，宏平均Dice0.7655200875/0.7653260066。三项正常/错误ACK/非法路径零模型组件通过；最初0模型12.724秒等待超时保留，普通驱动修复沿原T0接续。主流程438.259秒，父进程退出后的外层清理完成至477.912秒。旧320批PARTIAL及64³七类等价证据各自保留；本次不重新验证联合/逐提示，不代表完整decoder或服务器流程通过。
