# CHD Viewing Agent

日期：2026-11-30（Asia/Shanghai）；模型：GPT-6；身份：先心agent项目助手1。
研究编号：Q-3-agent-01主动检查、Q-3-agent-02概念学习，沿用医师式五阶段闭环。

默认工作流：全心概览与排序线索 → 主动核查连接/血管/切片 → 直接提交带真实证据与未校准确定性的诊断。默认最多12轮、32次观察，全部模型请求及重试、最终提交一起计入16次模型预算。

## 安装与启动

Python 3.11及以上。以下安装由使用者在自己选定的环境执行；程序不自动安装、下载模型或调用付费服务。

```powershell
python -m pip install -e ".[gui,metadata]"
python -B run.py check
python -B smoke.py
python -B smoke_gui.py
python -B gui.py --profile private/workbench.local.toml
```

GUI需要Tk、Pillow、Pydantic和GUI可选依赖；数值工具还需NumPy、SciPy、nibabel、scikit-image、scikit-learn、psutil。可在设置中选用已有的独立病例解释器。YAML依赖PyYAML，TOML导出依赖tomlkit；Excel间距表依赖同一病例解释器中的openpyxl。标准MCP另需`.[mcp]`，SDK为`>=1.28,<2`；缺失依赖时立即停止。

主屏只有四段：配置/病例/后端；预设和可编辑Prompt/开始/停止；实时轮次与请求状态；左右诊断证据树和关键切片。API地址、密钥环境变量、Slicer地址、预算和RAM集中于设置弹窗。图片通过左右按钮浏览，原始JSON单独展开，底部导出私有报告或在Slicer打开当前位置。默认Codex使用本机既有登录，模型名称留空沿用其配置。

## 默认五项工具

|工具|自动完成的内容|
|---|---|
|`look_whole_heart()`|读取已有间距与强度来源、自适应显示窗、全心统计、五层轴位全景和物理比例冠位/矢状位，返回排序`metrics.hints`|
|`check_connection(struct_a,struct_b)`|接触面积、位置、相对高度；有接触时生成局部五层原图/轮廓和相对对比度，无接触时显示真实最近邻表面点层面|
|`check_vessel(structure)`|有效连通分量、物理主轴分箱后的连通正交截面、最窄/参考直径及关键图；方向已核实时提供带来源限制的AO侧别信息|
|`view_slice(plane,target,overlay=True)`|target为层号整数或结构名，结构名自动定位质心层；自适应窗和物理比例|
|`finish_diagnosis(overall_status,diagnoses,unevaluable_diseases)`|核查完成、无新增有用信息或到达预算时直接提交最终结论，绑定真实EV及确定性|

四项观察统一返回：

```json
{"evidence_id":"EV_0001","tool":"look_whole_heart","status":"supported","summary":"…","metrics":{},"coords_mm":null,"key_slices_xyz":null,"images":[],"budget_remaining":{"tools":31,"models":16,"seconds":0}}
```

上例仅说明字段结构。真实图片位于`images`，测量与底层观察位于`metrics`。同一高层请求中的原子测量共用该EV，原子观察名保留在`metrics.observations`。无序结构对规范化后共用病例缓存；重复请求仍扣次数并登记命中。没有独立`stop_inspection`工具，最终阶段仅开放`finish_diagnosis`。

底层几何和渲染函数保留为内部原子函数。只有显式使用`--expert-tools`，Agent、CLI、MCP才暴露这些工具。默认GUI主屏不提供手写JSON参数或调试控件。

```powershell
python -B run.py schemas
python -B run.py --expert-tools schemas
python -B run.py --config private/config.local.json --dataset imagechd --case-id sample-a run
python -B run.py --config private/config.local.json --dataset imagechd --case-id sample-a tool check_connection --arguments '{"struct_a":"LV","struct_b":"RV"}' --include-images
python -B run.py --config private/config.local.json --dataset imagechd --case-id sample-a --expert-tools tool orthogonal_section --arguments '<合法参数JSON>'
```

`overview/slice/contact`兼容入口分别调用默认全心/切片/连接工具；手动窗宽窗位和`zoom`原子入口需要`--expert-tools`。`demo/viewing_cli.py`等入口继续共用CLI。JSON/YAML/TOML配置均可用，路径相对配置文件解析。宿主桥接使用`chd-agent-json-v1`；常驻`host`使用JSON行保持单例体积与缓存，GUI通过内存进度事件显示实际观察。

```powershell
python -B -m chd_viewing_agent.mcp_server --config private/config.local.json --dataset imagechd --case-id sample-a
```

MCP首次调用为`look_whole_heart`，图片使用标准ImageContent。SDK导入或Schema检查不代表实际MCP联调通过。

## 规则与最终报告

`rules/registry.py`注册全部18类，五组规则及共用几何原语分开维护。阈值和评分参数集中在`configs/rules.default.json`，附`thresholds_version`及`certainty_score_source=uncalibrated_rule`。原型VSD、ASD、PDA、APVC四项公式保持原值。新增SA/SV、流出道、主动脉弓、DSVC和AAOCA规则基于真实已登记测量，SA优先于ASD，ToF/DORV及PuA/PS边界保留原始测值与冲突说明。

每项规则只检查自身结构类别、方向或绝对HU前提；当前仅RAA要求核实患者方向，形态规则不统一要求绝对HU。ImageCHD缺PV/SVC/IVC时相关项不可评价；全心7/10类掩膜缺冠脉时AAOCA不可评价。可用私有`coronary_mask/coronary_mask_source/coronary_labels`接入专项LCA/RCA掩膜，或通过专家工具登记真实局部原图EV、起源窦与近段走行。壁内段仍需专项或手术核实。

最终`final_report`为异常组合或唯一`NO_ABNORMALITY`，每项含真实支持证据、确定性等级、0至1分数及理由。`implemented_rule_codes`表示已编写规则；`evaluated_rule_codes`表示本次真正取得判断依据的范围；缺测量或定位的项目列入`pending_rule_checks`并在评价时保留unknown。未完成项不能因最终无异常格式而计作已评价阴性。兼容四态另存`evidence_based_report`。

主轴管径、接触面积和FOV中线属于几何代理，不能单独证明瓣环起源、真实弓段、导管开口或患者解剖中线。单相CT的PS规则仅反映形态；ToF的PA/AO发育阈值未指定时为null。低确定性候选注明待复核条件。规则分数和模型自报信心均未经校准，不能当作诊断准确率。

## 私有输入与空间

参考`configs/config.example.json`、`cases.example.json`和`groups.example.json`准备私有配置、无真值清单与冻结患者划分。推理侧仅接收CT、掩膜、空间与来源信息；疾病真值在最终提交后才由独立评价读取。

|数据集|整数标签1至最后一类|
|---|---|
|ImageCHD|LV,RV,LA,RA,Myo,AO,PA|
|CHD1282|LV,RV,LA,RA,AO,PA,Myo,SVC,IVC,PV|

`mask_source`区分ground_truth、prediction、manual，GT辅助结果单列。`voxel`无毫米测量；`local_mm`使用有来源的局部间距；`verified_nifti_ras`要求已核实、非identity的NIfTI affine及毫米单位。Excel间距不能推导患者方向或DICOM世界原点。ROI使用`roi_vox`三个半开区间，返回偏移和partial_roi，局部阴性不能证明整例正常。

`metadata.spacing_excel/excel_layout/metadata_key/array_axis_to_spacing_axis/axis_mapping_provenance`显式匹配私有影像间距表。ImageCHD只读idx/PixelSpacing/calculate_z_thick；dicom2nii使用编号及间距、层厚、矩阵大小字段白名单。元数据键和原路径不发送给模型。Excel库仍可能内部解析整本工作簿，字段白名单不构成操作系统隔离。

XY优先Excel间距，Z优先有来源的manifest或有效毫米头层间距，随后采用Excel层间距/层厚估计，返回逐轴来源、slice_thickness_mm及spacing_is_estimate。HU核实要求`hu_verified`及`metadata.hu_provenance`；归一化或12-bit范围本身不能证明HU校准，也不自动减1024。未校准图像采用自适应窗口和相对对比度。质心符号只作方向一致性提示。

## 后端与文件边界

|后端|条件|
|---|---|
|deterministic|CPU几何规则，零模型调用|
|codex|官方CLI既有登录、私有codex_workspace及本批传输/临时文件许可；宿主JSON动作|
|openai_compat|实际支持图片和工具的Ollama/vLLM/LM Studio或兼容服务|
|anthropic/gemini|厂商协议、明确模型和密钥环境变量|
|cli_agent|实现chd-agent-json-v1的显式本机桥接命令|

外部后端默认不允许数据传输。必须先取得本批授权并设置`allow_external_data`；密钥只读环境变量，不输出凭据/响应正文。后端拒绝重定向，HTTP仅限loopback。境外网络使用当前进程配置的代理，境内服务直连，不修改系统代理。HTTP 429/503重试、请求数、token及显式价格估算分别登记，未提供用量或价格时不推造费用。

Codex配置示例为`configs/codex-agent.example.json`。通过--image发送去身份PNG，禁用CLI命令、插件、MCP应用、浏览及子agent能力，并检查实际完成事件。只读模式本身仍允许读取本机文件，纯文字指令不构成系统隔离；历史文字请求未保留完整事件时不能证明没有工具调用。

GUI创建本批专用私有目录，启动前登记每个call-NNNN目录的全部PNG及1份动作Schema确切路径。默认累计去重附图上限为`3+2*(max_tool_calls-1)`：全心3张，其余观察每次最多2张；32观察对应最多65张。专家模式因原子全心工具可返回3张，上限为`3*max_tool_calls`，32观察对应96张。申报、生成限制与父进程清理使用同一个计算函数。每次请求PNG合计上限150MiB；正常请求清理自身文件，停止或退出时父进程确认进程树退出后清理登记文件与空目录。未知CLI辅助文件、认证、原图、报告及既有记录受保护。调用前必须获得具体病例、调用、文件与传输许可，程序不会自行扩大批次。

## 资源、恢复与评价

内存同时遵守任务上限、项目100GiB适用上限和整机至少20%保留量。每次准入扣除拟申请工作集，采样为软件保护，无法保证两次检查间的瞬时峰值。GUI与Codex进程可观测RSS分别记录。CPU工具不需要GPU；loopback模型可按gpu_uuid/gpu_min_free_mb等待，cancel_file或Ctrl+C取消等待，检查不会预留GPU。

显式指定`--checkpoint private/session.local.json`保存原子恢复文件，`--resume`核对病例、完整代码与阈值摘要、预算、后端和训练记忆。保留请求计数、EV、累计耗时和非图像缓存；恢复需重读当前体积，图像按需重建。未确认模型请求或tool_pending时拒绝自动恢复，避免重复计费。检查点和证据只保留本机。

```powershell
python -B run.py --config private/config.local.json --dataset imagechd --case-id sample-a evaluate --report private/submission.local.json --truth private/truth.local.json
```

训练记忆只在train病例最终提交后显式`evaluate --learn`更新；validation/test禁止写入，同一患者的训练原型不能进入自身推理。患者重叠未核实前两数据集分别报告。指标按数据集/掩膜来源/后端分组，包含弃权覆盖率与包含弃权的阳性召回率。static使用冻结训练样本的实际LogisticRegression，compare要求同例同预算；faithfulness实际干预图像，需要额外明确许可。

## 验收与公开范围

`run.py check`、`smoke.py`和`smoke_gui.py`默认不读取病例、不调用模型、不生成文件。`smoke_five.py`仅在独立许可后对1例执行最多8观察+1最终提交，图片仅在内存，唯一私有记录≤100KiB。历史专家短测脚本仍需各自具体许可，不能复用已经结束的额度。

50%提速和8秒仍是未完成同口径实测的目标。实际测试范围、失败、耗时、RAM与清理保留在获准的本机报告；工具/协议通过不代表临床准确率、真实VLM、厂商API、MCP、Slicer或全队列验收通过。

`public_files.txt`为逐文件发布白名单。CT、标签、Excel、逐例映射、私有配置、患者标识、真实切片、证据账本、错题记忆、逐例报告、缓存、训练权重与凭据禁止上传。技术说明见`docs/2026-11-30_GPT-6_先心agent项目助手1_五工具单屏重构.md`。

## 更新

```powershell
git -c http.proxy=http://127.0.0.1:7897 clone --filter=blob:none --sparse https://github.com/tianwuasd/project.git research-code
git -C research-code sparse-checkout set chd-viewing-agent
git -C research-code -c http.proxy=http://127.0.0.1:7897 pull --ff-only origin main
```

私有配置和结果放源码目录之外。更新后在已有适当解释器执行三项无病例检查，再运行本批获准的病例。
