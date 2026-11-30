# CHD Viewing Agent

日期：2026-11-30（Asia/Shanghai）。模型：GPT-6；身份：先心agent项目助手1。
研究编号：**Q-3-agent-01**（主动检查）、**Q-3-agent-02**（概念学习），沿用2026-11-29五阶段医师式闭环。

本工程提供先心CT研究工具、可追溯证据账本、多后端工具调用及独立评价。默认先浏览全心，再按异常界面选择局部核查，最多12轮、32次工具请求，连续2轮无新增证据时结束探索，最终提交诊断及证据。确定性模式复用指定原型的VSD、ASD、PDA、APVC四项几何规则；模型模式可判断18类词表。规则分数与模型信心均未校准，结果需研究人员复核。

## 安装与检查

Python 3.11及以上。安装命令由使用者在独立环境中执行；本工程不自动安装依赖、下载模型或调用API。

```powershell
python -m pip install -e .
python -B run.py check
python -B smoke.py
python -B run.py schemas
python -B run.py knowledge
```

Excel图谱、间距表、YAML和MCP分别需要`.[atlas]`、`.[metadata]`、`.[yaml]`、`.[mcp]`。间距表使用openpyxl，需要安装在执行病例的同一解释器中。MCP封装使用官方Python SDK的1.x接口，版本限制为`>=1.28,<2`。真实后端需要自行运行且支持图像和工具调用的模型服务，或已授权的厂商账号。密钥只从指定环境变量读取。

## 可视化界面、问答与结果

在具备Tkinter、Pillow、Pydantic及GUI可选依赖的解释器中启动：

```powershell
python -m pip install -e ".[gui]"
python -B gui.py
python -B gui.py --profile configs/workbench.example.toml
```

界面包含问答、生成结果、病例与Slicer、配置方案、影像问答五页。常用设置使用表单，全部字段可在JSON页编辑，点击“应用当前页设置”后生效。配置方案可以保存为JSON、YAML、TOML，也可导入现有病例CLI配置。JSON/YAML/TOML同样可用于CLI的`--config`；YAML读取需要PyYAML，TOML导出需要tomlkit。路径相对配置文件解析，私有配置保存到公开代码目录之外。

问答及生成默认执行本机`codex exec`，强制使用已登录的ChatGPT账号。模型名称留空沿用Codex配置；应用只调用官方CLI，不读取或复制认证文件。执行采用只读权限和`--ephemeral`，CLI仍可能产生自身辅助文件、刷新登录及加载已有配置和规则。账号可用额度与模型权限由Codex决定。界面保留当前会话文字在内存，下一轮发送已有会话；新建会话前可导出。每个请求的实际token用量保存在导出记录中；Codex未报告具体模型时标为“模型未提供”。Codex请求受时间预算约束；CLI未提供每次请求的输出token硬限制。

问答来源可切换为本机OpenAI兼容服务、Claude、Gemini或宿主CLI。API密钥仅从指定环境变量读取；外部服务需显式允许数据传输。境外服务按本机要求配置`backend.proxy_url`。文字宿主程序从stdin接收`{"protocol":"chd-text-json-v1","system":"…","messages":[{"role":"user","content":"…"}]}`，stdout返回`{"text":"…","model":"实际模型","usage":{}}`。病例Agent宿主仍使用原有`chd-agent-json-v1`工具协议。

“生成结果”支持根据要求和当前问答生成文字，导出Markdown、JSON或纯文本。病例路径、患者分组、图片及工具结果不会自动加入文字问答；手动输入的内容将发送给当前所选后端。临床结果应按原图证据及可评价范围复核。

病例页选择具备数值依赖的独立Python解释器及私有病例配置。相同病例通过现有`host`常驻进程复用体积与工具缓存，页面显示真实返回图片；切换配置、释放缓存、时间预算届满或关闭界面时释放该进程。运行病例Agent使用病例配置中的后端与预算，并确认所选一例的调用范围。结果仅保存在内存，显式导出后写入私有文件；本页不读取真值或写入训练记忆。完整恢复操作继续使用现有CLI的显式检查点入口。

Slicer须由使用者启动带本机接口的程序。界面读取当前场景、保留已有节点、载入所选CT与标签及定位切片，只接受loopback HTTP地址。载入前使用病例解释器只读NIfTI头，核查三维形状、标签类型、CT/标签affine一致性及可信毫米空间；identity或来源未核实的输入使用体素工具。源图IJK通过已核实的NIfTI affine转换为RAS毫米后定位，避免把Slicer内部数组索引等同源图索引。ROI输入使用病例工具。Slicer载入前按48 bytes/voxel估计附加工作集，叠加现有Slicer进程内存，检查任务/100GiB和整机20%保留量；该准入检查无法保证加载中的瞬时峰值。

无文件、无模型调用的界面检查：`python -B smoke_gui.py`。真实登录短测只在获得明确许可后运行`smoke_gui.py --live --directory <已批准私有目录>`，固定两次普通文字请求、三份格式配置及一份验收记录；配置文件完成后删除。真实Tk、三种配置格式、Codex文字请求及本机Slicer载入已经实际执行；GUI常驻病例工具整例运行、其他厂商真实调用和正式临床模型性能分别保留未验收状态。

影像问答仅在明确授权后使用私有批次配置，接受1至6例输入，病例包含`image`及可选的`metadata`、空间和HU核实字段。参考`configs/reading.example.json`，独立指定`temporary`、`report`、`question`和`allow_openai_images=true`；示例默认不授权传输。批次配置可用JSON/YAML/TOML。运行入口为`python -B gui.py --profile <私有界面配置> --reading-config <私有批次配置>`，点击“开始所选病例看片”；明确需要自动开始时添加`--start-reading`。执行器必须具备数值依赖。灰度拼图使用匿名顺序编号，首轮为Z轴15%、35%、50%、65%、85%五层与另外两轴中心图；后续由模型在每轮选择最多三个中心，查看偏移−4、−2、0、2、4的五层。重复视图复用，不生成新文件；请求仍计入工具预算。仅发送PNG与脱敏视图元数据，不读取标签或诊断表。

`budget.max_model_calls`包含全部探索及最终提交请求，默认16次；`max_views_per_case`默认32张、最多32张；`min_rounds/max_rounds/no_gain_patience`默认2/12/2。所有上限均需纳入对应批次授权。达到轮次、视图、工具上限或连续无新增证据后，使用总预算内预留的一次模型请求生成`NO_ABNORMALITY`或18类词表中的异常组合，每项附真实证据、确定性等级、0至1分数和理由。缺少所需结构类别时单列`unevaluable_diseases`。最终合同见`configs/reading.schema.json`。调用或协议失败保留失败原因和已有观察，立即停止；失败请求不能保证生成有效诊断。

影像调用禁用CLI命令、MCP应用、插件、浏览、图像读取工具和子agent等能力，直接通过`--image`附图；同时记录完整的已完成事件类型。待办事件和非致命通知属于文字运行元数据，保留通知内容；命令、文件修改、MCP、协作及网页检索等非文字事件触发停止。具体能力受所用CLI版本影响，必须核实实际事件。结构化输出取最终一条Agent消息，避免把过程文字混入JSON。Slicer本机HTTP接口直接返回执行结果的JSON值，使用真实接口协议解析。

可用内存足够时复用原生类型病例缓存，受限时采用代理逐平面读取，Slicer显示范围明确标为整例或局部体素区域；未核实的空间仅用于显示，禁止据此作患者侧别或毫米测量。载入准入计入真实Slicer进程RSS与预计工作集，读取缓存准入和模型等待采样计入Slicer及阅片进程RSS，同时保持整机20%保留量。该限制为软件估计与采样，GUI、Codex及检查间的瞬时峰值不构成已测硬限制；`peak_rss_sampled`单独表示阅片工作进程采样值。

批次结束或失败后，子进程清理本次配置、进度和固定PNG白名单；GUI父进程在启动前根据病例数及视图上限登记确切路径，在确认本次进程退出后再次核对并清理，覆盖Windows取消/超时强制结束导致子进程finally未执行的情况。父进程将清理结果追加到私有报告，原始影像、报告和其他文件不进入删除清单。Windows主动取消及超时各一次已用真实非临床PNG文件验证：任务退出、白名单内容删除、保护文件保留，随后清理全部测试样本。其他操作系统未做动态验收。已请求过模型的失败不自动重新开始整批；显式继续须保留累计请求数，并具备本批剩余额度与有效授权。

登录与事件格式依据[Codex认证](https://learn.chatgpt.com/docs/auth)和[非交互运行](https://learn.chatgpt.com/docs/non-interactive-mode)。

Codex只读权限限制文件写入，仍可按本机配置读取文件和调用工具；回答要求中的“不读取文件、不调用工具”属于模型指令。应用不提供CLI级纯文字隔离，使用前须核实当前工作目录和Codex连接工具的数据授权。两次文字短测未保留完整item事件，不能据此证明没有工具调用。

## 私有输入

按照`configs/config.example.json`和`configs/cases.example.json`建立自己的私有配置。固定患者划分放独立`groups`文件，推理清单只包含影像、掩膜、空间与来源字段。患者分组应覆盖跨数据集可识别的同一患者；尚未核实重叠时两套数据集分别评价。

|数据集|整数标签1至最后一类|
|---|---|
|ImageCHD|LV, RV, LA, RA, Myo, AO, PA|
|CHD1282|LV, RV, LA, RA, AO, PA, Myo, SVC, IVC, PV|

`mask_source`明确区分`ground_truth`、`prediction`、`manual`。GT掩膜辅助结果单独报告。原始的病例清单、患者分组、诊断Excel与病名文件名均保留在本机；后端仅接收无路径、无病例ID的结构化状态与观察图像。诊断真值采用独立规范化JSON，提交后由`evaluate`读取；派生AVSD和单相CT功能性标签分别登记。

空间合同：

- `voxel`：毫米位置、体积和接触面积为空。默认采用这一状态。
- `local_mm`：明确提供局部间距与来源，报告本地毫米坐标。Excel间距可作为已核实的局部尺度，不能推导患者方向。
- `verified_nifti_ras`：使用已核实来源的NIfTI affine及RAS+毫米坐标，检查单位、qform/sform及CT/掩膜一致性；拒绝identity affine。配置声明本身不能替代来源核实。

`hu_verified`仅在核实原始HU及转换关系后开启。axial/coronal/sagittal为保留的CLI名称，切片沿原生体素轴获取；患者方向由返回affine解释。尚未核实的原生轴视图不作为标准患者解剖平面。

### 影像间距与强度来源

病例的`metadata.spacing_excel`指定私有影像信息表，`excel_layout`为`imagechd`或`dicom2nii`，`metadata_key`显式对应表内编号，`array_axis_to_spacing_axis`给出三个数组轴到表格间距轴的排列，并在`axis_mapping_provenance`记录核实依据。ImageCHD影像信息表使用行内`idx/PixelSpacing/calculate_z_thick`格式，其文件编号与表内idx相差1000；元数据键只保留本机，不发送给模型。dicom2nii读取编号及间距、层厚、矩阵大小白名单字段，应用不保留身份字段或整行记录。Excel读取库仍可能在内部解析工作簿，不构成操作系统级字段隔离。

XY优先使用Excel间距，随后采用具备来源的`manifest_spacing_mm`或毫米NIfTI头；Z优先采用manifest/有效头的层间距，再采用Excel的层间距或层厚估计。返回逐轴来源、`slice_thickness_mm`与`spacing_is_estimate`。只有层厚时，测量保留估计标记。NIfTI头占位不阻止使用已核实的本地间距；该间距不能生成患者左右方向或绝对世界原点。质心符号仅输出一致性提示，不自动翻转方向。已核实患者方向的切片标注方向字母，其他视图标注问号。

可用CLI覆盖间距来源：`--spacing-excel <私有表> --metadata-key <表内键> --axis-mapping-source <核实说明>`。轮次可用`--min-rounds`、`--max-rounds`及`--no-gain-patience`覆盖；均放在子命令之前。

强度范围只标记`normalized_0_1_like`、`unsigned_12bit_like`、`hu_like_uncalibrated`等提示，返回实际采样范围及来源。掩膜工具复用完整体积范围和前景强度统计；原始CT影像问答使用有界采样。归一化和12-bit自适应窗口按原型公式计算；开启`hu_verified`还须提供`metadata.hu_provenance`，记录真实转换核实来源，灰度范围本身不能证明HU校准。未校准图像使用自适应窗口及相对对比度；已核实HU使用标准窗口。三方向切片按物理间距保持纵横比；Z为估计值时同样保留说明。

## 运行与宿主工具

所有病例命令显式指定私有配置与清单中的匿名键，没有默认测试病例。

```powershell
python -B run.py --config private/config.local.json --dataset imagechd --case-id sample-a run
python -B run.py --config private/config.local.json --dataset imagechd --case-id sample-a overview
python -B demo/viewing_cli.py --config private/config.local.json --dataset imagechd --case-id sample-a contact --a AO --b PA
python -B run.py --config private/config.local.json --dataset imagechd --case-id sample-a slice --plane axial --index 100 --ww 800 --wl 200
python -B run.py --config private/config.local.json --dataset imagechd --case-id sample-a zoom --a AO --b PA --center 120 130 90
```

`demo/viewing_cli.py`、`demo/run_demo.py`、`demo/run_viewing_eval.py`共用同一入口。`--config`取代原型中的机器默认路径；阶段1的`knowledge`、阶段2冻结训练记忆、阶段3–4的`run`、阶段5的`evaluate --learn`分别显式调用。

`tool NAME --arguments JSON --include-images`返回真实PNG的Base64及元数据。普通CLI默认只输出元数据。`host`提供常驻JSON行协议，保持同病例体积及工具缓存：每行输入`AgentAction`，每行输出真实工具结果及图像。宿主首先浏览全心及工具协议，然后主动选择局部工具；`submit_diagnosis`接受最终诊断合同，并兼容已有18类四态`judgments`格式。

```json
{"tool_name":"inspect_interface_contact","arguments":{"struct_a":"AO","struct_b":"PA"},"call_id":"inspection-1"}
```

标准MCP入口：

```powershell
python -B -m chd_viewing_agent.mcp_server --config private/config.local.json --dataset imagechd --case-id sample-a
```

MCP首次工具必须为`get_volume_overview`。同一服务绑定一个明确病例，图像使用标准`ImageContent`返回。没有SDK时立即报依赖错误。JSON行服务可用于已安装环境的宿主集成。

## 后端

统一接口为`reset`、`next_action`、`observe_tool_result`。

|配置值|条件|
|---|---|
|`deterministic`|CPU全心概览、关键界面初筛、按接触面积排序局部核查及四项原型规则；结果标注`deterministic_geometry_rules`|
|`openai_compat`|配置完整`/v1`根地址及模型；支持Ollama/vLLM/LM Studio等图像与工具兼容服务|
|`anthropic`|根地址、模型、密钥环境变量；Messages `tool_use/tool_result`|
|`gemini`|版本根地址、模型、密钥环境变量；保留完整模型响应与函数调用上下文|
|`cli_agent`|实现`chd-agent-json-v1`的本机JSON桥接命令；stdin包含真实图像，stdout输出单个AgentAction|

`cli_agent`需要明确的JSON桥接程序，普通Codex/Antigravity命令不能假定直接符合该协议。宿主可直接使用CLI/MCP工具。外部后端和CLI桥接默认禁止数据传输；运行前必须具有对应数据授权并显式配置`allow_external_data`。HTTP仅限loopback。后端拒绝重定向，不在错误日志中打印凭据或响应正文。代理按进程配置，不修改系统设置；中国境内服务直连，境外服务通过使用者已配置的代理。

一次响应要求一个工具调用。协议错误立即终止，HTTP 429/503允许有限重试。实际请求次数、服务端报告的token及按显式单价计算的费用分别登记；未提供用量或价格时费用为null。

## 证据、预算与恢复

日期：2026-11-30；模型：GPT-6；身份：先心agent项目助手1。默认12轮、32工具、连续2轮无新增证据早停，轮次、已观察界面、待核查局部队列及最终提交状态均写入检查点。确定性初筛的多次工具请求计为同一规划轮，实际请求逐次计数。新证据计数使用视图摘要或工具参数，表示观察去重，不能作为已经验证的临床信息增益。`stop_inspection`在最少轮次后接受`no_more_useful_info`。最终阶段仅开放`submit_diagnosis`，HTTP重试与CLI请求计入同一总模型预算；最终请求不会突破该上限。主结果`final_report`按原型输出异常组合或`NO_ABNORMALITY`，每项包含证据和未校准确定性；兼容四态结果另保留于`evidence_based_report`。

每项证据包含EV编号、工具版本、参数、坐标来源、切片/显示窗、视图摘要及剩余预算。18类分别声明`needs_orientation`与`needs_absolute_hu`，当前仅RAA要求患者方向，18类形态定义均不统一要求绝对HU。全心五层拼图为800×178；冠位及矢状位按间距调整比例；局部图为640×276，上排原图、下排轮廓。VSD/ASD/PDA/APVC规则阈值分别为20/20/15/12mm²，PDA相对高度0.62，局部相对对比度0.8，评分公式保持原型原值。规则输出标注`uncalibrated_rule`，模型输出标注`uncalibrated_model`。接触面积反映掩膜邻接，临床连接仍需原图开口和完整路径核实；规则分数不能当作诊断准确率。完整提示词见`chd_viewing_agent/prompts.py`，迁移对应关系见`docs/2026-11-30_GPT-6_先心agent项目助手1_全心阅片迁移.md`。

全心清点计入工具预算，重复调用也计入请求预算并标记缓存命中，失败工具同样消耗请求次数，模型请求含限流重试另行计数。单病例共享CT/掩膜及有界LRU结果缓存。RAM同时遵守任务上限、项目100GiB上限和整机80%使用上限：每次检查按真实总内存/可用内存预留至少20%整机容量，再扣除拟申请工作集。检查为软件采样保护，无法保证两个检查点之间的瞬时峰值。CPU工具无GPU需求；loopback模型可配置gpu_uuid/gpu_min_free_mb等待可用显存，cancel_file或Ctrl+C可取消，日志标记waiting_gpu，检查不预留GPU。外部模型服务的显存分配由其部署端管理。

内存受限时可在病例清单显式提供`roi_vox`，例如三个半开区间。NIfTI代理只读取对应局部区域，工具返回`voxel_origin_in_source`及`coverage=partial_roi`；局部体素坐标加偏移可还原源图体素坐标。最终结论需要说明实际覆盖范围；局部未见异常不能证明完整病例正常。

显式添加`--checkpoint private/session.local.json`保存原子恢复文件，`--resume`核对病例指纹、代码摘要、预算、后端及记忆上下文。恢复保留工具计数、证据编号、累计时间和非图像工具缓存。进程恢复需要重新读取当前病例体积，结果图像按需重建。网络请求未确认时拒绝自动恢复，避免自动重复计费。恢复文件含私有证据和模型上下文，禁止公开。

## 学习与评价

```powershell
python -B run.py --config private/config.local.json --dataset imagechd --case-id sample-a evaluate --report private/submission.local.json --truth private/truth.local.json
```

训练病例追加`--memory private/memory.local.json`并显式使用`evaluate --learn`，提交后才读取真值，更新训练原型与错题核查提醒。validation/test禁止写入；当前患者的训练原型及记忆不会进入自身推理。同数据集、同掩膜来源检索，加载时核查全部来源患者属于当前训练划分。疾病临床阈值不根据掩膜接触自动调整。

`static`使用冻结训练样本拟合实际LogisticRegression并输出特征得分，缺少正负训练样本时得分为空；临床状态仍遵守原图证据要求。`compare`要求病例、掩膜来源及预算一致。`evaluation.metrics`按数据集/掩膜来源/后端分别给出可评价Precision/Recall/F1、包含弃权的阳性召回率、unknown/unevaluable覆盖率、有效概率样本上的AUPRC/Brier、耗时与调用次数。没有概率时不推造AUPRC。

`faithfulness --condition blank|occlude|shuffle`实际干预观察图像；遮挡需预先冻结的视图摘要到像素框映射，shuffle对局部连续层图像顺序实施反转。数值工具保持相同，可用于检查是否依赖非视觉捷径。该命令会额外运行真实病例及后端，执行前需对应短测和传输许可。

## 发布与验证边界

`public_files.txt`是逐文件发布白名单。数据、逐例报告、错题记忆、缓存、私有配置、原始规划、真实图像、模型权重与凭据均不属于公开内容。

无病例检查用`python -B smoke.py`。`smoke_cases.py`仅供已获独立许可的1–2例确定性短测，最多16次工具请求/例、300秒/例、6GiB软件采样保护，报告、日志和恢复文件使用指定私有目录，测试结束按批准清单清理。

`smoke_cancel.py`仅在获得文件许可后验证真实PNG及自身进程的主动取消/超时；`smoke_active.py`仅在获得病例许可后验证一例128×128×32局部，最多6次工具、120秒、1GiB软件采样保护，图片仅在内存中生成，结果追加指定既有私有记录。本轮实际通过了局部比例/自适应窗、重复缓存、无新增证据早停和18类最终报告；该工具检查使用GT掩膜辅助，未评价诊断性能。

另已在同一数值解释器实际完成一例原始CT局部的Codex登录联调：读取Excel间距、自适应物理比例渲染、模型连续三轮选择追加视图、实际EV证据返回，达到6次视图上限后，第四次模型请求按仅允许submit_diagnosis的最终合同生成18类报告。此为宿主JSON动作接口；未读取标签或诊断真值，局部18类均为unevaluable，整体indeterminate。约123秒，读取与CLI进程树可观测RSS采样约223MiB；软件采样不包含全部瞬时峰值和服务端资源。6张PNG、配置和进度共8文件已清理。测试后仅补充保存每轮请求和工具结果的审计字段，没有再次调用模型。其他厂商、MCP、整例诊断性能和本轮Slicer显示修改仍未做真实联调。

2026-11-30完成一例完整体积的CPU工具验证：主流程6次工具请求、4轮、18.078秒，采样RSS峰值约654MiB，同一份真实工具证据输入原型与正式工程，诊断代码、等级、分数和亚型一致。同批余下2次工具请求复核最终图像布局，7.546秒，确认800×178概览、345×384物理比例冠位/矢状位及640×276局部图、五层偏移和裁剪边界。累计8次工具请求、25.624秒，图像只在内存中生成，零临时文件。使用现有GT掩膜辅助，未读取疾病真值，未调用模型；该结果验证工具流程与公式迁移，不代表诊断准确率。

50%提速和8秒为未完成同口径实测的目标。完整临床诊断性能、本次迁移后的真实VLM/厂商API/MCP、GPU平台和全量队列仍未验收。未核实数据集重叠前不称独立外部验证。

## 获取与更新

在独立代码目录取得当前项目，避免混入其他项目的本地修改：

```powershell
git -c http.proxy=http://127.0.0.1:7897 clone --filter=blob:none --sparse https://github.com/tianwuasd/project.git research-code
git -C research-code sparse-checkout set chd-viewing-agent
git -C research-code -c http.proxy=http://127.0.0.1:7897 pull --ff-only origin main
```

私有配置及运行结果放代码目录之外。更新后在原解释器中执行`run.py check`和`smoke.py`，检查依赖再启动授权任务。

接口参考：[Ollama工具调用](https://docs.ollama.com/capabilities/tool-calling)、[Claude工具定义](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools)、[Gemini函数调用](https://ai.google.dev/gemini-api/docs/function-calling)、[MCP Python SDK 1.x](https://github.com/modelcontextprotocol/python-sdk/tree/v1.x)。
