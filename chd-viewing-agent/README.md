# CHD Viewing Agent

日期：2026-11-30（Asia/Shanghai）；模型：GPT-6；身份：先心agent项目助手1。
研究编号：Q-3-agent-01主动检查、Q-3-agent-02概念学习。

推理输入只有CT原图和白名单几何、强度来源。结构标签、标签派生测量及疾病答案在评价侧隔离；含mask或coronary_mask的推理配置直接拒绝，不读取标签文件。默认流程为原图概览 → 模型自主选择层号/局部坐标 → 原图核查 → 预算内提交带真实EV与未校准确定性的结果。

后台通过Python文件打开审计拒绝label、答案及派生数据，并限制医疗数据读取白名单。此限制属于应用进程，不替代Windows账户级权限；原生模型宿主只接收受控原图并禁用文件/命令工具。

## 安装与启动

Python 3.11及以上。以下安装由使用者在已授权环境执行；程序不自动安装、下载模型、训练或调用外部服务。

```powershell
python -m pip install -e ".[gui,metadata]"
python -B run.py check
python -B smoke.py
python -B smoke_gui.py
python -B smoke_ct_contracts.py
python -B smoke_host_protocol.py
python -B smoke_shutdown.py
python -B gui.py --profile private/workbench.local.toml
```

GUI使用Tk/Pillow/Pydantic，可选择已有独立数值解释器。JSON/YAML/TOML配置可导入；YAML依赖PyYAML，TOML导出依赖tomlkit。数值工具需要NumPy、SciPy、nibabel、scikit-image、scikit-learn、psutil。Excel间距需要同一数值环境的openpyxl；MCP另需可选SDK。缺失依赖直接说明，不自动安装。

主屏包含病例/后端、Prompt/开始停止、实时进度、诊断证据与关键原图。高级配置放在设置中；图片在内存显示。默认可复用Codex既有登录。图像传输默认关闭，每批必须确认病例、请求、文件与传输范围。

## CT-only五项工具

|工具|行为|
|---|---|
|`look_whole_heart()`|根据输入范围均匀取五层轴位及中央冠/矢状位原图，使用CT自适应窗与已知毫米比例；不自动定位心脏，不提供标签线索|
|`check_connection(struct_a,struct_b,center_vox,plane="axial",radius_vox=48)`|模型指定疑似连接位置，返回连续五层局部CT原图；不计算标签接触面积|
|`check_vessel(structure,center_vox,plane="axial",radius_vox=48)`|模型指定血管核查位置，返回连续五层原图；不计算分量、标签管径或自动弓侧别|
|`view_slice(plane,target,overlay=False)`|target为整数层号；不支持标签质心跳转，禁止轮廓|
|`finish_diagnosis(overall_status,diagnoses,unevaluable_diseases)`|使用真实EV提交异常候选或NO_ABNORMALITY、确定性、所见理由及不可评价项|

center_vox使用当前local_shape中的体素坐标；结构名称只是核查任务，不表示结构已被分割或确认。plane的Schema枚举为axial/coronal/sagittal，radius_vox为正整数，实际视野与CT边界相交并保持固定显示尺寸。所有图像为灰度原图，不含标签面板。四项观察返回evidence_id、tool、status、summary、metrics、coords_mm、key_slices_xyz、images、budget_remaining。无序结构对规范化后共享缓存，重复请求仍消耗预算。

```powershell
python -B run.py schemas
python -B run.py --config private/config.local.json --dataset imagechd --case-id sample-a run
python -B run.py --config private/config.local.json --dataset imagechd --case-id sample-a tool view_slice --arguments '{"plane":"axial","target":50,"overlay":false}'
python -B run.py --config private/config.local.json --dataset imagechd --case-id sample-a tool check_connection --arguments '{"struct_a":"LV","struct_b":"RV","center_vox":[120,120,60]}' --include-images
python -B -m chd_viewing_agent.mcp_server --config private/config.local.json --dataset imagechd --case-id sample-a
```

CT-only模式不开放--expert-tools标签原语，deterministic几何规则不参与诊断。内部geometry、rendering和rules保留研究代码；实时推理通过CT-only注册表与执行入口隔离。MCP首次调用look_whole_heart；SDK/Schema检查不代表实际MCP联调已通过。

## 输入、空间与结果

参考configs的配置、病例清单与冻结分组示例。病例只提供image、匿名病例/患者键、划分、几何和强度来源；不提供mask、mask_source、冠脉label或诊断。病例原件路径及间距表键不会送给模型。所有真实影像、标签、表格、路径映射、报告、缓存和密钥保持私有。

voxel使用原生数组轴；local_mm使用有来源的间距；verified_nifti_ras要求可信来源、有效且非identity的毫米affine。Excel PixelSpacing可用于本地毫米比例，calculate_z_thick仍标记估计；间距不能验证患者方向或DICOM世界原点。HU需明确转换来源，0..1或12-bit范围本身不能证明校准。CT-only显示窗从CT采样得出，未使用标签选取血池。

原始ImageCHD可显式选择imagechd_lps：按[CHD-Bench作者的ImageCHD适配](https://github.com/Maitri-Labs-Amrita/CHD-Bench/blob/main/src/chd_client/task/imagechd.py)将原生i/j/k解释为L/P/S，以diag(-sx,-sy,sz)映射RAS，使用数据集定义的零原点。每次加载核对原始1mm头间距及单位方向矩阵，不采用原头占位原点；不匹配则停止。该约定仅用于ImageCHD，不外推CHD1282。渲染标出R/L/A/P/S/I，轴位采用放射学显示，坐标与Slicer使用同一修正。原始DICOM原点及强度校准分别记录。

初始图是对输入体积的取样，局部roi_vox保留原始偏移；未覆盖的范围必须如实说明。缺少分割不能直接将18类全部归为不可评价；模型需从CT识别解剖及实际可评价范围。RAA侧别需要已核实患者方向。最终每项引用真实EV，certainty_score为未校准模型分数。未提交类别保留未知，不自动计为阴性；局部检查不能证明整例正常。

默认最多12轮、32次工具、16次模型请求，重试及最终提交都计入总额。无新增图像信息可早停，最后一次模型额度用于提交。所有阶段与完成/等待状态均通过即时刷新的JSON行传给GUI。

## 后端、资源与恢复

支持codex、openai_compat、anthropic、gemini及显式cli_agent。真实视觉后端需要实际可用模型与现有认证；不以确定性规则冒充VLM。Codex采用新建exec --ephemeral，图像路径禁用记忆、用户config及CLI/应用等工具，并核对事件。它不继承本项目聊天历史；普通Codex聊天的记忆与项目说明仍由其自身设置控制。--ephemeral不保证CLI不产生辅助文件。

模型目录必须在公开源码外，每次调用登记PNG与Schema确切名单。累计附图上界与生成器、GUI申报、清理共用同一计算函数，每次请求PNG上限150MiB。父进程确认本批进程树退出后清理已登记文件；自然退出不会被taskkill的非零码误报为分析失败。未知文件、认证、原件及已有报告受到保护。

遵守任务RAM及项目100GiB适用上限；`budget.available_fraction`默认0.8（整机保留20%），显式设置最高0.95（保留5%），申请时扣除工作集。CLI可用`--available-fraction`调整，GUI设置同步传递到本机工具、分割Worker和Codex子进程。采样是软件保护，不能保证瞬时峰值。可取消GPU等待，不自动预留资源或加载模型。Slicer只接本机HTTP，患者空间加载须核实affine，并只加载CT、关闭标签层。

检查点保存病例指纹、代码、预算、EV与请求状态。--resume核对身份及未完成请求，拒绝旧标签辅助状态与未确认请求，避免重复调用。CT-only不加载旧标签辅助训练记忆。

疾病答案只在提交后的独立evaluate中读取，train之外不得写训练记忆。ImageCHD与CHD1282分别报告，核实患者重叠前不称独立外部测试；源表未注释的病种不能自动作为阴性。

## 验收与公开范围

默认check、smoke及合同/进程检查不读取病例、不调用模型、不生成文件。smoke_ct_only.py须单独许可，只处理1例中央128×128×32、最多5个观察工具；图片在内存，零模型、零标签/答案读入、零临床诊断输出、零临时文件。历史标签辅助短测不能证明CT独立性能。

smoke_spatial.py检查真实NiBabel方向运算及屏幕方向标记；显式传入--config时最多读取两例影像头，不读取体素或label、不调用模型、不生成文件。

### 2026-11-30 · GPT-6 · 先心agent项目助手1 · 双模型预测分割

在私有配置中填写`configs/segmentation.example.json`或`.toml`的模型路径、解释器及输出目录；同样支持YAML导入。主配置可用`segmentation_config_file`引用，CLI可用`--seg-config`覆盖。GUI提供导入按钮和自动双模型开关。关闭开关保留CT独立看片；启用后按ImageCHD七类或CHD1282十类，串行执行冻结VoxTell、MedSAM3及最多三轮缺陷层精修，再进入主动看片。

```powershell
python -B run.py --config <private-agent-config.json> --seg-config <private-seg-config.json> --dataset imagechd --case-id <anonymous-case-key> run
python -B smoke_segmentation.py
```

人工GT持续禁止输入。只有本次Worker产生的预测掩膜可以提供结构几何与轮廓；`mask_source`统一为`prediction`。VoxTell依赖本地embedding bank，提示词必须存在于该bank中；缺失时停止，不自动下载文本模型。MedSAM3使用官方文本/框接口，正负点走实例交互接口。前一Worker确认退出后才启动下一Worker；驱动中其他程序的显存保持。

私有结果固定为`fused_mask.nii.gz`、`segmentation_summary.json`、`diagnosis_report.json`、`diagnosis_report.md`。GUI可导出四份结果，并经确认将CT和本次预测载入Slicer。双模型Dice和迭代门控均为无GT质量代理，不构成准确率或临床无退化保证。进程退出后只清理运行前登记的五个分割工作文件及既有模型图像白名单；保留正式结果。真实短测必须明确批准病例、工作文件、资源和模型传输范围，`smoke_dualseg.py`不会自动运行。

50%提速和8秒仅是目标。实际失败、耗时、资源、清理及未测范围记录在获准本机报告。工具通过不等同于真实VLM、MCP/Slicer全流程或临床准确率验证。

公开仅按public_files.txt逐项列明的通用源码、无临床数据配置示例、技术文档与测试。禁止整个项目目录提交，禁止CT、标签、Excel、真实身份/路径映射、病例报告、证据、记忆、权重、缓存、私有配置与凭据进入Git历史。
