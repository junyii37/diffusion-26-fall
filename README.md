# A2 · 一步扩散后验采样用于神经元跨刺激预测

**[中文项目总报告（PDF）](paper/project-report-zh.pdf)** · [在线阅读全文](docs/project-report.md) · [英文研究稿](paper/cross-current.pdf)

本项目研究：从有限电压观测生成一组可复用的神经元参数，能否高效预测新刺激下的放电概率？我们用 32 步条件扩散教师训练一步学生，再以仿真真参数进行能量评分微调。三条已测记录只推断一次参数；不同刺激共用这些样本，通过前向仿真得到概率预测。

总报告围绕三个实验发现展开：

- **参数集合改善概率预测。** 在 4,096 个模拟细胞上，5 ms 主任务的 Brier 分数由单组参数的 0.0947 降至一步学生的 0.0678。经验残差、混合密度网络和条件流也达到相近水平。
- **一步采样降低参数读出成本。** 从缓存的波形特征开始，编码并生成 128 组参数用时 0.44 ms，条件流为 3.46 ms；计入三种刺激的仿真后，分别为 7.92 和 10.82 ms。
- **真实时序提供进一步检验。** 44 个真实细胞的 50 ms 脉冲上，事件 Brier 为 0.0477，但首次放电明显预测过早。终点事件与响应时序反映不同的模型误差。

正文依次说明问题、方法、实验设置和上述发现；附录收录完整后验基准、教师消融、真实记录诊断、序贯刺激与复现索引。中英文报告使用同一主线。

![5 ms 概率误差与参数读出、完整查询耗时](docs/report-figures/probability-cost.png)

## 重建报告

图表直接读取归档 JSON，不重新训练或仿真。中文 PDF 需要 Python、NumPy、Matplotlib、Pandoc、XeLaTeX，以及 Noto CJK 字体。

```bash
python scripts/plot_project_results.py
python scripts/render_active_report.py --project
```

## 实验与复现记录

| 研究内容 | 对应材料 |
|---|---|
| 后验推断与分布评估 | [二维与双峰基准](docs/extended/README.md) · [七维联合推断](docs/joint-input/README.md) · [九维后验比较](docs/frontier/README.md) |
| 仿真跨刺激预测与蒸馏消融 | [未见脉冲预测](docs/response-transfer/README.md) · [教师消融与留出电流评估](docs/claim-check/README.md) |
| 序贯刺激设计与测量效率 | [闭环刺激选择](docs/closed-loop/README.md) · [波形与测量目标](docs/waveform-design/README.md) · [分类准确率、刺激次数与总耗时](docs/active-inference/README.md) |
| 公开电生理记录验证 | [Allen 留出电流评估](docs/cross-current/README.md) · [独立人脑皮层记录](docs/cross-current/human/README.md) · [44 个细胞的跨时长评估](docs/cross-waveform/README.md) |

早期实验评估了原始 90% 参数区间的独立校准，并在单细胞上检查拟合与预测。[校准与仿真预算](docs/replication.md) · [师生保真度与单例预测](docs/posterior-checks.md)

![不同电导下的膜电压轨迹与记录 A 的扩散后验](docs/five-spikes.png)

## 早期二维实验

以下为项目起点的单种子结果。当前主报告采用后续独立队列、多种子消融和真实记录检验；各实验使用各自的模型、参数维数与评价协议。

2,048 条记录用于训练和验证（1,843 / 205），另有 64 条独立测试记录。每条记录抽 128 组电导，取前 4 组用新噪声回代。表中的覆盖数是 90% 中心边际区间包含对应真实电导的记录数。耗时是云端单线程 CPU 预热后，一次为一条记录抽 128 组参数的中位数，仅计推断。

| 采样方法 | 钠覆盖数 / 64 | 钾覆盖数 / 64 | 回代脉冲数平均绝对误差 | 每条记录耗时 |
| --- | ---: | ---: | ---: | ---: |
| 从先验抽样 | 52 | 54 | 1.09 | 0.04 ms |
| NPE（MAF 流） | 62 | 60 | 0.13 | 1.84 ms |
| NPSE，直接积分 1 步 | 55 | 58 | 0.75 | 0.71 ms |
| NPSE，直接积分 4 步 | 60 | 57 | 0.41 | 2.60 ms |
| NPSE，32 步教师 | 48 | 41 | 0.34 | 19.24 ms |
| 同一 NPSE，128 步复核 | 50 | 43 | 0.34 | 76.20 ms |
| 一步蒸馏学生 | 55 | 47 | 0.36 | 0.18 ms |

将积分步数从 32 增至 128 步，钠、钾覆盖数各增加 2 条，漏覆盖仍然存在。直接做一步积分虽有较高覆盖率，但区间平均横跨约四分之三的先验范围，脉冲数也更难匹配。蒸馏学生的钠、钾区间平均宽度分别为先验跨度的 15.3% 和 16.3%，教师为 13.6% 和 15.7%。上述排名和耗时比对应单一数据种子与训练种子。

![同一条测试记录的教师和学生联合后验、一次回代电压，以及全部留出记录的边际覆盖曲线](docs/pilot.png)

## 复现环境与命令

在已有工作区，从仓库根目录启用环境。仿真数据由本地代码生成，无需申请数据集。

```bash
source .venv/bin/activate
python -m a2 simulate --run runs/repro
python -m a2 train --run runs/repro
python -m a2 evaluate --run runs/repro --refinement-steps 128
```

新克隆的 Linux CPU 环境先安装依赖，当前验证组合为 Python 3.12、PyTorch 2.9.1+cpu、sbi 0.26.1。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu'
uv pip install -r requirements.txt
```

新实验用新的 `--run` 目录。`simulate` 支持 `--train-size`、`--test-size`；`train` 支持 `--epochs`、`--teacher-steps`；`evaluate` 可单独加载已有权重，支持 `--draws`、`--ppc-draws`。三个入口均支持 `--seed`，默认 2026。回归检查可运行 `python -m unittest discover -s tests`。

## 仿真、推断与评估

- **仿真与观测。** 单室 Pospischil 型 HH 模型在 10–110 ms 注入方波，步长 0.01 ms，共记录 120 ms。只改变钠、钾最大电导，独立均匀先验分别为 [0.5, 80] 和 [0.0001, 15] mS/cm²。条件输入包括刺激期脉冲数、静息电压均值与标准差、刺激期电压均值、方差、偏度与峰度。固定种子的三条轨迹与上游教程逐点比对，最大电压差小于 3 × 10⁻¹⁰ mV。[仿真与摘要](a2/hh.py) · [上游版本与许可](third_party/README.md)
- **训练与采样。** 两个模型共用相同的训练和验证索引，用先验分位数的正态逆变换把两维电导映射到无界空间。NPE 估计条件密度，NPSE 估计方差保持扩散的条件 score，沿概率流 ODE 用固定步长 Euler 积分。学生在给定相同电压摘要和初始噪声时拟合冻结教师的 32 步终点，每个训练条件配 8 组噪声，以独立验证条件上的端点误差选权重。学生额外的教师标注和训练时间单独记录。[数据划分](a2/data.py) · [模型与蒸馏](a2/models.py)
- **输出。** 运行目录下的 `data.npz` 保存两组数据及逐条噪声种子，`models.pt` 保存网络权重与训练索引。`results.json` 保存按参数分列的覆盖率、区间宽度、回代误差和耗时。`posteriors.npz` 保留逐记录样本、SBC 秩、钠钾相关系数和回代摘要，`diagnostics.png` 是可重新生成的诊断图。[评估实现](a2/evaluation.py)
