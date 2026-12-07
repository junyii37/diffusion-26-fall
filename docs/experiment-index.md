# 实验索引与报告范围

当前报告围绕三条固定电压观测后的参数推断、跨刺激概率预测、采样成本与真实响应检验组织。本文列出全部实验分支在报告中的位置及取舍理由；原始协议、结果、模型权重和实现继续由各实验目录保存。

## 1　报告中的主要证据

| 实验 | 报告位置 | 回答的问题与保留内容 |
|---|---|---|
| [三种留出短脉冲](response-transfer/README.md) | 正文 4.1；附录 C.1 | 参数集合是否优于单组参数。保留经验残差、混合密度网络、条件流和额外获得查询标签的专用分类器。 |
| [参数配对置换](response-transfer/test.json) | 正文 4.1；附录 C.1 | 主查询是否依赖样本的参数配对关系。该对照对联合结构的解释有直接约束。 |
| [40 种刺激网格](sampling-supplement/grid.csv) | 正文图 1；附录 C.4 | 同一批参数如何用于更广的电流幅度与时长；哪些区域有更大的绝对误差改善。完整六方法逐格结果保留在 CSV。 |
| [样本数与完整耗时](sampling-supplement/budgets.csv) | 正文图 2；附录 C.3 | 不同样本预算下的误差与计算。保留五种分布方法，统一实际生成和回代数量。 |
| [固定误差目标](sampling-supplement/target.csv) | 正文结论；附录 C.3 完整表 | 第一批选预算后的第二批复核。全部预选配置未按阈值规则复核达标，限制固定误差效率的主张。 |
| [五种子教师消融](claim-check/teacher.json) | 正文 4.2；附录 C.2 | 教师初始化是否有额外贡献。保留同结构从头训练、延长预算，以及 Brier 和五维联合参数评分。 |
| [二维多种子分布比较](extended/hh.csv) | 正文 4.2 摘要；附录 B.1 | 分别检查教师、端点蒸馏、真值微调与从头训练。保留代表性强基线、覆盖率及训练预算说明。 |
| [精确双峰后验](extended/analytic.csv) | 附录 B.2 | 以已知参考分布检查总体距离和峰间概率误差。 |
| [iSteps 真实跨电流](claim-check/README.md) | 正文 4.3；附录 D.1 | 同一冻结电压模型的真实迁移。保留插值对照、事件、次数与电压误差。 |
| [匹配真实布局的模拟实验](claim-check/matched.json) | 正文短引；附录 D.1 | 将刺激布局变化与真实记录迁移区分开。 |
| [eFEL 单细胞检查](claim-check/real-scores.json) | 附录 D.1 短段 | 相同冻结流程的独立来源检查；仅一个细胞，单独说明范围。 |
| [真实 50 ms 与 3.5 ms 脉冲](cross-waveform/scores.json) | 正文 4.3；附录 D.2 | 检查时长变化。保留先验、跨细胞置换、参数配对打乱与始终放电对照。 |
| [首次放电时间](cross-waveform/time-scores.json) | 正文图 3；附录 D.3 | 终点事件分数是否掩盖响应时序偏差，保留阈值敏感性链接。 |
| [三条已测记录的电流增益校正](cross-waveform/gain-scores.json) | 正文短段；附录 D.3 | 诊断响应速度能否由已有观测校正。保留时间改善、事件误差恶化，以及先验和其他采样器的同规则结果。 |

## 2　保留在仓库的其他实验

这些实验使用不同输入、模型、目标，或已由更完整的实验接替。它们的正面结果和不利结果一并保留在原目录，当前报告集中解释上表中的证据。

| 实验分支 | 材料 | 当前报告的处理理由 |
|---|---|---|
| 项目起点的二维单种子模拟、训练与采样 | [原说明与命令](early-two-conductance.md) · [数值](pilot.json) · [图](pilot.png) | 后续三种子分布基准接替了这组小规模比较；根 README 改为当前报告入口。 |
| 早期区间校准、师生保真、单条真实记录 | [校准记录](replication.md) · [后验检查](posterior-checks.md) | 核心分布问题已有多种子实验，真实诊断已有完整队列；保留研究过程与旧模型记录。 |
| 二维刺激强度回代与八参数 Allen 后半段预测 | [extended 原完整记录](extended/README.md) | 前者由五参数查询与网格扩展，后者使用另一模型与同刺激留段任务。当前报告仅引用其中二维与解析分布基准。 |
| 七维电导与背景输入率联合推断 | [joint-input](joint-input/README.md) | 研究净输入、总输入与电导可识别性，目标与当前五参数跨刺激检验不同。 |
| 九维参数后验、布局迁移、混合模型与计算匹配 | [frontier](frontier/README.md) · [混合校准](frontier/reference-mixture.md) | 输入是三组电流与放电计数，需要独立的参数模型和方法比较。原报告 B.3 的七维／九维部分移出。 |
| Allen 与人脑皮层的计数条件响应曲线 | [Allen](cross-current/README.md) · [人脑皮层](cross-current/human/README.md) | 条件输入、搜索与拟合流程均不同于原始电压模型。原报告 D.4 的这一部分移出。 |
| 同步类别、序贯停止与测量效率 | [active-inference](active-inference/README.md) · [等准确率比较](active-inference/matched-accuracy.md) | 优化观测采集与同步分类；当前报告固定三条观测，评价其后的跨刺激预测。原附录 E 移出。编码器及训练数据的必要定义仍在方法中保留。 |
| 自适应电流选择、固定策略与等规划深度 | [closed-loop](closed-loop/README.md) · [等深度复核](closed-loop/horizon.md) | 是刺激策略比较，包含另一套观测决策与目标。 |
| 波形选择、双目标与重复试验 | [waveform-design](waveform-design/README.md) · [双目标](waveform-design/joint-objective.md) · [重复试验](waveform-design/repeat-trials.md) | 研究怎样获取下一条观测，当前报告研究怎样使用已测观测。 |
| 因果观测前缀与本机通信回放 | [延迟与回放记录](active-inference/README.md) | 说明软件链路可行性，与当前完整预测成本的计算口径不同。 |
| 形态面积、停止规则、表示消融与历史回测 | [active-inference 完整目录](active-inference) | 分别涉及形态真实性、测量停止和观测表示选择。报告继续准确使用“有效膜面积”，不扩大为形态恢复。 |
| 使用其他日期目标标签的真实校准 | [短脉冲校准](cross-waveform/calibration.json) | 引入真实目标协议的监督，与冻结模型直接迁移回答不同问题。 |
| iSteps 融合与额外增益扫描 | [融合比较](claim-check/exploratory-blend.json) · [增益与预测](claim-check/real-predictions.json) | 融合改变预测器，跨日期拟合还增加目标标签；增益权衡由短脉冲诊断代表，详细扫描保留原记录。 |
| 原生成 128 组、回代 64 组的计时 | [原计时](response-transfer/timing.json) · [原图](report-figures/probability-cost.png) | 新预算扫描统一实际生成与回代数量，报告采用新曲线；旧值保留用于复现先前配置。 |

## 3　当前附录结构

| 附录 | 内容 |
|---|---|
| A | 五参数模拟器、表示、训练、数据划分与统计单位 |
| B | 二维电导与精确双峰的参数分布检验 |
| C | 三查询对照、参数置换、五种子消融、样本预算与 40 种刺激 |
| D | 真实记录协议、基率对照、首次放电时间与增益诊断 |
| E | 代码、数据、权重与复现命令的对应关系 |

本文是实验导航与编辑取舍记录，数值及实验结论以[中文总报告](project-report.md)和各原始实验材料为准。
