# A2 · 用一步扩散从神经元电压预测新刺激响应

**[中文项目总报告（PDF）](paper/project-report-zh.pdf)** · [在线阅读全文](docs/project-report.md) · [英文研究稿](paper/cross-current.pdf)

给同一个细胞三条电压记录，模型能生成多组与观察相容的参数，判断原输入，并预测换一种电流后的反应。总报告从 A2 的电导逆问题出发，汇总参数可辨识性、扩散蒸馏与强基线、闭环选针、仿真和真实第四针验证。44 个真实细胞的检验显示，模型在 50 ms 脉冲上的放电概率分数较好，也会把首次放电时间预测得过早。

## 实验与复现记录

| 问题 | 对应材料 |
|---|---|
| 参数分布是否可信，少步采样保留了什么？ | [二维与双峰基准](docs/extended/README.md) · [七维未知输入](docs/joint-input/README.md) · [九维后验与强对照](docs/frontier/README.md) |
| 同一份参数能否预测新刺激，扩散教师贡献了多少？ | [仿真脉冲迁移](docs/response-transfer/README.md) · [五种子消融与真实跨强度预测](docs/claim-check/README.md) |
| 如何选下一针并决定何时停？ | [闭环电流选择](docs/closed-loop/README.md) · [波形与测量目标](docs/waveform-design/README.md) · [90% 正确率、针数与耗时](docs/active-inference/README.md) |
| 真实细胞能否跨条件预测？ | [Allen 与跨电流验证](docs/cross-current/README.md) · [独立人脑皮层记录](docs/cross-current/human/README.md) · [44 个细胞的跨脉宽盲测](docs/cross-waveform/README.md) |

早期实验评估了原始 90% 参数区间的独立校准，并在单细胞上检查拟合与预测。[校准与仿真预算](docs/replication.md) · [师生保真度与单例预测](docs/posterior-checks.md)

![两组电导都产生五次放电；波形特征帮助缩小电导范围](docs/five-spikes.png)

## 单种子初步实验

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
