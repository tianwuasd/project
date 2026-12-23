# 新三表历史消融实验

2026-12-23 · 科研助手1-2、先心代码助手1-2

本目录收录 86 组有完整记录的历史实验。所有命令从 `concept-CHD` 目录运行，每次选择一个编号。查询清单无需数据，也不会启动训练。

```bash
python -B -m ablations_legacy --list
```

## 怎样找实验

| 归档来源 | 组数 | 主要变化 |
|---|---:|---|
| 第一轮 E1 | 1 | 纯 CT，概念预训练后让疾病损失回传 |
| 第一轮 E3 | 16 | 阴性权重、强结构边、群体约束、输入概念、向量残差与疾病预测头 |
| 第二轮 E1 | 35 | 纯 CT，改变训练步数、概念读出、关系矩阵、损失与疾病预测头 |
| 第二轮 E3 | 32 | CT 和 323 项测量，另测缺失标记和疾病层学习率 |
| 第二轮 evi-CEM 不确定性对照 | 2 | E1 和 E3 各一组，保留原概念方向、数学概念校准和疾病层 |

`catalog.py` 登记编号和超参数。归档中同配置的 `base1`、`base3` 分别由 `E1_full42`、`E3_full42` 表示。第一轮 `neg040` 和第二轮常规 `E3_neg040` 分别使用主工程的 `A1` 和 `B1` 入口。两份 evi-CEM 不确定性对照在原编号前加 `evi_`，`original_id` 保留原名。

### 第一轮

| 对照 | 编号 |
|---|---|
| E1 纯 CT | `R1_E1_42` |
| E3 阴性权重 0.35 | `new42`、`w035_vec` |
| E3 阴性权重 0.4 | `w40vec`、`w40noYY`、`w40mlp`、`w40seen`、`w40struct`、`w40structVec` |
| E3 阴性权重 0.5 | `neg050` |
| E3 阴性权重 1 | `neg1`、`neg_vec`、`neg_mlp`、`neg_seen`、`neg_noYY`、`neg_struct`、`neg_group0` |

两种输入各自先用 686 份训练扫描预训练概念层，每轮 22 步。E3 预训练随机遮蔽一半分割特征，微调时关闭遮蔽，使用 648 份训练扫描、每轮 21 步，以 123 份验证扫描的疾病损失选轮。E1 疾病阶段使用全部 686 份，每轮分 22 批更新，用 128 份验证扫描选轮。第一轮使用连续概念分数。向量残差在原 CY 预测上增加由正负原型混合产生的四维表示。

### 第二轮

下表前四行的每个后缀都分别加上 `E1_` 和 `E3_`，例如 `E3_vecP_035`。其余行使用完整编号。

| 对照 | 后缀或完整编号 |
|---|---|
| 基线、初值与双响应一致性 | `full42`、`noprior42`、`noCC`、`noCY`、`noYY`、`agree42` |
| 概念连续分数、疾病阴性权重 | `prob42`、`cprob42`、`cprob040`、`neg035`、`neg050` |
| 三态向量、并行分数、展平映射 | `vec_035`、`vecP_035`、`vecS_035`、`flat_035` |
| 正负原型混合 | `gao_035`、`gao_040` |
| E1 监督、更新、权重 | `E1_nounc`、`E1_nocomp`、`E1_nogroup`、`E1_p70_42`、`E1_s1`、`E1_s4`、`E1_back25`、`E1_warm`、`E1_neg040`、`E1_zeroYY040`、`E1_power25_040`、`E1_s4_040` |
| E1 结构 | `seen1`、`math1`、`med1`、`mlp1`、`offyy1`、`offcc1` |
| E3 监督、输入、权重 | `E3_nounc42`、`E3_nocomp42`、`E3_nogroup42`、`E3_dropMask040`、`E3_YYoff040`、`E3_prob040` |
| E3 结构 | `seen`、`math`、`med`、`mlp`、`offyy`、`offcc`、`nomask`、`mlp_slow`、`linear_slow` |
| evi-CEM 不确定性 | `evi_E1_neg040`、`evi_E3_neg040` |

第二轮在 686 份训练扫描上联合优化，以 128 份验证扫描的概念与疾病损失之和选轮。轮初用完整训练集计算参照值，每步替换当前批次对应位置。训练样本中的同组多阳性保留集合监督。默认每轮 8 步，`steps` 记录各组实际配置。

- `noCC`、`noCY`、`noYY` 清除相应初值，保留开放位置的学习能力。`offcc` 和 `offyy` 将对应传播系数设为零。第一轮的 `struct` 只保留 CC 层级与 YY 定义初值，沿用原正则化范围。
- `subset` 控制传入疾病层的概念。全部为 159 项，`seenM` 为 48 个有阳性记录的医学概念和 31 个数学概念，`M` 只取 31 个数学概念，`C` 只取 128 个医学概念。`mask=false` 仅关掉测量有效标记的独立投影，仍按有效性处理缺失值。
- `prob` 使用全连续分数，`cprob` 保留数学概念的三态判定。`vec` 使用八维三态向量，`vecS` 仅给未知状态加连续方向分，`vecP` 另将所有选中概念的标准化预测概率投影到疾病层。`flat` 将各概念向量展开。
- 带 `gao` 的历史编号在 `model.py` 中对应 `mix`，按预测概率混合每个概念的两条共享原型。`evidence.py` 单独实现 evi-CEM 的证据不确定性对照，用两个证据头学习强度，训练及恢复最佳轮时按对应轮次计算 KL 退火系数。这些对照只采用论文中的部分方法。

## 运行与输出

沿用[主工程的输入说明](../README.md#运行与数据)。`PLAN` 还需保留关系明细 `ledger` 中的矩阵、坐标和强结构边标记。示例使用 Bash，`OUT` 为本机已有目录。

```bash
args=(--labels "$LABELS" --cache "$CACHE" --plan "$PLAN" --evidence "$EVIDENCE")
python -B -m ablations_legacy --arm new42 "${args[@]}" --smoke
python -B -m ablations_legacy --arm E1_s4 "${args[@]}" --output "$OUT/E1_s4.json"
python -B -m ablations_legacy --arm E3_vecP_035 "${args[@]}" --automatic "$AUTOMATIC" --output "$OUT/E3_vecP_035.json"
```

短测只取训练偏移 2 和 1，每阶段一次更新，在内存中检查输出。跳过完整折外校准和群体相容性计算，不读取自动测量或留出集编码。正式运行使用种子 42、每阶段最多 200 轮、早停耐心 50。E1 不接收自动测量。E3 正式运行需要 323 项自动测量。路径已存在时拒绝覆盖，汇总不含模型或逐例分数。

- `groups.<编号>.settings` 和 `assembly` 分别记录配置和实际构造的输入维度、参数数量、三表开放位置和非零初值。
- `warm`、`disease`、`joint` 按适用阶段记录更新次数、验证曲线和最佳轮次。`mean_abs_delta` 记录三表平均绝对改变量。
- `test.full_any` 统计全部 456 份，`test.old_any` 统计历史 435 份。各自包含 Xu＋3 整体和宏平均的敏感性、特异度、准确率、AUC、F1。逐病种见 `xu_per_label`，概念见 `math_detail` 和 `medical_ranking`。医学概念未记录位置按未知处理。预测集参与过开发选型。

## 移除

单独移除 `ablations_legacy/` 即可。主线和 `ablations/` 都不导入此目录。主工程保留通用的纯 CT 输入开关，默认使用带 323 项测量的 E3。
