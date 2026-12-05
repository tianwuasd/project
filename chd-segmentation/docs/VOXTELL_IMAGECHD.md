# 2026-12-05_模型未提供_代码助手3_VoxTell ImageCHD实验接口

本模块新增显式`cht-voxtell-imagechd-v1`实验协议，原1–2例有限诊断协议及其次数上限保留。当前源码准备不等于完成正式训练或部署；目标服务器需要先具备包含本模块的固定CHT、与backend.py逐文件pin一致的VoxTell/hc06、两套可用Python及原模型材料。不能把本地分支提交当作服务器已经更新。

模型环境按作者pyproject.toml：Python>=3.10，torch>=2.1.2且排除2.9.*，nnunetv2>=2.7、dynamic-network-architectures>=0.4.1,<0.5、acvl-utils>=0.2.3,<0.3、numpy>=1.24，另有nibabel/SimpleITK/positional-encodings/einops/tqdm/transformers>=4.56,<6/huggingface_hub及工程所需packaging、psutil。服务器既有MedSAM3 Torch2.9.1不符合这一作者约束，不能直接用作VX_PYTHON。本机既有实测环境为Python3.10.22/Torch2.5.1+cu124/NumPy1.26.4；服务器依赖和CUDA仍须实核。本模块不自动安装或下载模型。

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
EXPERIMENT="$COURSE/experiments/voxtell-imagechd-fold0"
export CHD_RUNTIME_DIR="$EXPERIMENT/runtime" PYTHONDONTWRITEBYTECODE=1
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell prepare-imagechd \
  --root "$ROOT" --backend-root "$VX_ROOT" --model-dir "$VX_MODEL" \
  --embedding-bank "$VX_BANK" --python "$VX_PYTHON" --fold 0 \
  --manifest "$COURSE/inputs/imagechd_manifest.json" \
  --cohort "$COURSE/inputs/imagechd_splits.json" \
  --output "$EXPERIMENT/config" --updates 1000 --learning-rate 0.001 \
  --ram-bytes 34359738368 --vram-bytes 21474836480 --cpu-threads 8
CONFIG="$EXPERIMENT/config/voxtell_imagechd.yaml"
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell check --config "$CONFIG"
```

32GiB RAM/20GiB显存是未实测的服务器工作集估计，公共整机5%保留及GPU余量另行执行，容量不足明确停止。配置默认单GPU、FP32、batch1、无固定运行截止；CPU/GPU容量、完整decoder反向和Linux环境仍需获准的有限确认。`prepare-imagechd`输出按原头体素数估算的二值文件/检查点峰值磁盘预算，实际压缩比未知；失败现场需另诊断。已绑定manifest是前置，缺失时明确失败，禁止为本实验批量改写其他项目配置。

## 作者直接预测与独立评价

预测不读取GT体素，七个query逐一使用作者完整滑窗与原阈值，结果为独立二值NIfTI。模型参数FP32，CUDA前向及CPU累计精度沿作者推断策略记录。评价单独读取原GT，核CT/GT与预测网格、输入输出内容摘要及同一固定模型。Dice只统计已知且非ignore体素；真值与预测都为空时记null并从该类均值排除，逐类保留真实缺如计数。

```bash
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell predict --config "$CONFIG" --role validation --output "$EXPERIMENT/author-val" --execute
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell evaluate --config "$CONFIG" --role validation --prediction-dir "$EXPERIMENT/author-val" --output "$EXPERIMENT/evaluation/author-val.json"
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell predict --config "$CONFIG" --role test --output "$EXPERIMENT/author-test" --execute
"$CHT_PYTHON" -B "$CHT_ROOT/run.py" models voxtell evaluate --config "$CONFIG" --role test --prediction-dir "$EXPERIMENT/author-test" --output "$EXPERIMENT/evaluation/author-test.json"
```

省略`--execute`时train/predict只核元数据。技术预测与评价可显式`--case`限定原角色中的1–2例，输出scope为subset，不等同完整test；正式命令省略病例参数，要求整个冻结角色。

## 完整decoder有限容量确认与正式训练

encoder冻结，原图像decoder与图文融合参数训练；原192³不变。SGD、momentum0.99、Nesterov、weight_decay0、clip_norm12、恒定学习率0.001为本项目微调配方，未声称作者原训练复现。每次从449个已知case-query对的确定性全排列取一个query，以局部seed随机取192³补丁；数据顺序和crop_seed进入日志，恢复保存epoch/cursor及RNG。默认1000更新、最多1000尝试；每100更新或600秒保存。每200更新及结束时完整验证10例七类，按有效监督类宏平均Dice选择best，test不参与；默认无早停。全图验证含70次逐query整例预测，真实耗时尚未测量，不能套用单aorta耗时作为正式七类性能。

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
