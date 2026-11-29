# MedSAM3医学LoRA微调与文本提示预测

维护日期：2026-11-29。模型：模型未提供。身份：代码助手3。

本模块使用外部MedSAM3源码、原生SAM3基座、医学LoRA及固定词表。上游提交固定为`84f43118b5b67b50abad81d7c946681ebb97dcda`；外部源码、权重、私有配置及病例材料由使用者单独提供，不随代码分发。材料或接口不匹配时直接失败，不自动下载、转换模型或替换精度。

## 配置及命令

基础模板为`configs/models/medsam3.yaml`，微调模板为`configs/models/medsam3_finetune.yaml`。路径指向使用者自己的输入清单、冻结cohort、数据目录、独立Python环境、官方源码、基座、LoRA、官方配置和词表。

```text
python -B run.py models medsam3 configure --root SERVER_ROOT
python -B run.py models medsam3 configure --root SERVER_ROOT --dataset imagechd --fold 0
python -B run.py models medsam3 check-training --config PRIVATE_TRAIN_CONFIG
python -B run.py models medsam3 train --config PRIVATE_TRAIN_CONFIG --stop-after 1 --deadline UNIX_SECONDS
python -B run.py models medsam3 train --config PRIVATE_TRAIN_CONFIG --resume --stop-after 1 --deadline UNIX_SECONDS
python -B run.py models medsam3 validate --config PRIVATE_TRAIN_CONFIG --checkpoint best
python -B run.py models medsam3 export-weights --run-dir RUN_DIR --checkpoint best
python -B run.py models medsam3 inspect --config PRIVATE_CONFIG --case CASE_ID
python -B run.py models medsam3 predict --config PRIVATE_CONFIG --case CASE_ID --output OUTPUT
python -B run.py models medsam3 evaluate --config PRIVATE_CONFIG --case CASE_ID --output OUTPUT
```

`configure`从已绑定输入清单生成两份私有配置。数据目录和训练验证角色来自冻结记录，按数据集规定检查分离单位。已存在且相同的配置复用；已有配置不同则保留并拒绝写入。可显式覆盖`--manifest`、`--cohort`、`--python`、`--official-root`及`--weights-dir`。配置生成或`check-training`通过均不代表模型运行通过。

ImageCHD复用公共`LABELS`、清单加载、冻结划分及`SourceReader`接口；使用`imagechd_manifest.json`和`imagechd_splits.json`，`--cohort`可覆盖冻结划分文件。按fold读取train/val/test/aux_train，辅助训练仅进入训练，验证和测试保持分离单位为公共划分记录的case。生成`medsam3_imagechd_foldN.yaml`及对应`_finetune.yaml`，与CHD1282配置及运行目录分开。显式病例子清单取原冻结划分交集，公共划分的默认完整性校验保持不变。

ImageCHD标签1–7为LV、RV、LA、RA、Myo、AO、PA，文本随公共类别表派生；CHD1282仍使用原十类编号。ImageCHD缺Myo的病例过滤未知类别5监督，预测类别及评价按ImageCHD编号输出。图像/标签要求同形状和匹配affine，毫米间距取逐例作者证据；原空间头与未验证方向声明保留，不套用CHD1282的RAS研究假设。灰度窗为显式研究配置，HU单位未独立核实。

预测多个病例重复`--case`。`coverage: all`处理全部切片；`selected`须在`slices`逐例指定零基索引。`--stop-after-slices`限制全组新增预测切片。训练的`--stop-after`限制新增更新，验证仍读取配置中的全部验证片。

## 输入及预处理

默认无需独立预处理命令。训练按绑定清单读取CT和整数标签；预测只读取图像，独立评价才读取标签。类别文本固定为左/右心室、左/右心房、主动脉、肺动脉、心肌、上/下腔静脉和肺静脉对应的英文提示，不从病例真值生成输入提示。

按`image[:,:,k]`取片，转置为行j/列i；默认HU窗为`[-160,240]`，线性映射及取整到uint8，复制为三通道RGB。官方变换缩放至1008×1008，ToTensor后以mean/std各0.5归一化。标签同网格取片，同类8邻域连通分量构造监督实例及框；未知类别不生成训练查询，已知阴性查询保留。像素忽略区域尚无对应官方实例损失接口，遇到时终止。

既有NPZ可通过训练配置`prepared`或`--prepared/--preprocessed-source`复用。登记格式为`medsam3_training_slices_v1`；每项包含`case_id`、`slice`、`file`和原件`source_stamp`。NPZ含原尺寸`uint8[H,W,3]`的rgb、整数labels和bool valid，读取时仍执行官方1008变换。当前没有独立的`models medsam3 prepare`生产命令。

输入不做三维等间距重采样。`shared_index_excel`按共享数组索引核对图像和标签，作者间距及RAS假设单独记录，保留原始affine。该合同不等于恢复扫描物理坐标或证明逐体素解剖对应。

## 供数、资源及训练

病例级只读`.nii`映射缓存减少压缩原件的重复顺序解压；每rank使用有界LRU，退出关闭并清理自己的缓存。常驻CPU线程池完成实例构建、缩放和collator，按原顺序预取。主线程在样本消费时推进等价Python RNG，未消费预取不推进恢复游标。

生成器按CPU预算及rank数设置线程与worker，预取工作区计入内存准入。公共资源会话管理CPU、RAM和GPU，正常训练不设置CUDA分配器比例上限，显式容量探测保留；显存余量计入PyTorch可回收缓存。共享登记锁的`filelock.Timeout`延后重试，本机采样继续；其他异常直接失败。

训练冻结基座，仅更新医学LoRA参数，使用官方检测/掩膜损失及AdamW、warmup和cosine调度。固定全局batch按rank分担，各样本损失除以全局batch，梯度按设备/精度打包求和，全局未使用参数保持`grad=None`。每张卡持有完整模型，显存不会合并为单模型容量。

默认正式精度保持FP32；CPU支持、GPU设备及BF16须符合显式配置。样本顺序、全验证、OOM直接失败策略保持不变。验证使用一条有界预取流，每32轮及末尾检查资源和有限值。日志按窗口汇总；默认无训练/预测总截止，显式deadline、资源等待、集合通信时限及取消机制继续生效。

## 检查点及预测输出

首次写入静态`contract.json`，完整状态及JSON指针保存引用。`latest`默认每100步或300秒提交；验证前、资源暂停及结束强制提交。未提交步可在恢复时重放。完整状态包含LoRA、优化器、调度器、逐rank RNG、更新位置及待验证状态，验证起点RNG用于pending重放。验证平均官方损失改善时保存best。

`latest.json`和`best.json`指向独立`state-*.pt`。JSON最后发布，提交后清理原代次；使用`checkpoint_path`解析，不能假定新运行存在固定`latest.pt`。旧内嵌合同及登记来源可核验时兼容，科学合同改变仍拒绝恢复。schema3使用登记来源摘要及文件大小/修改时间，跨机器迁移须保留身份并核对清单；不能检测刻意保持元信息的内容更改。

`latest_lora_weights.pt`及`best_lora_weights.pt`是纯权重导出名，可用`export-weights`重新生成。工程内预测按旁边提交指针读取已提交状态中的LoRA；外部直接读取派生文件须自行核验代次。拓扑或实现变化不保证逐位相同的数值轨迹。

预测每片执行一次视觉编码，缓存固定文本特征，并按`prompt_batch_size`分组grounding。保留原检测阈值、NMS、二值掩膜缩放及高分优先融合规则；同分时较小类别编号优先。共享队列动态领取病例。

每病例使用`volume.mmap.npy`，默认每32片或30秒先刷新数据再发布`case.json`，结束和切片限额强制提交。接续清除所有未提交区域为255，经核验的旧逐片输出可迁移。全部请求范围完成后导出原形状NIfTI并保留原始空间头，未计算区域255不能解释为背景。独立评价直接映射体积并按有界区段累计各类体素数和Dice。

## 验证边界

用户授权按现有局部结果合入main。局部预处理、配置及文件锁检查已有证据；本轮整模型训练更新、跨进程恢复、pending验证、修正后新旧预测数值对照、两进程Gloo与队列、体积中断恢复和评价，以及服务器FP32/NCCL及长期性能仍未测。

ImageCHD接入的局部检查覆盖真实输入、冻结角色、原生类别编号、匹配affine、映射读取、静态科学合同及CLI。受资源条件限制，ImageCHD原生模型训练、恢复、预测和评价尚未运行，相关结果不标为通过；完整缺Myo监督、多fold及长期运行仍待覆盖。

完整成功与失败记录保存在本地，未随公开代码上传。语法、导入、配置及局部检查均不能推定整模型流程、数值复现、分割效果或正式吞吐已经验收。
