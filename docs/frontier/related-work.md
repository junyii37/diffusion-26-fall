# 这个任务上，怎样才有资格说领先？

本轮的问题限定为同一细胞只测三档电流的放电次数，预测它在其他一秒阶跃电流下的次数。可用的刺激范围事先已知。主要指标是未见电流上的平均绝对误差，每个细胞权重相同。检索截至 2026-12-06，沿单神经元预测竞赛、仿真后验基准、稀疏函数预测和电生理建模四条线查找。检索词包括 “single-neuron prediction challenge”, “firing-current / F-I curve sparse current steps”, “Hodgkin–Huxley SBI benchmark” 和 “diffusion processes conditional regression”。查到的公开竞赛与论文里，没有找到同时固定为这三档输入、这些独立细胞和同一评分规则的排行榜。

| 最接近的工作 | 它测量的能力 | 对本轮比较的影响 |
|---|---|---|
| EPFL 单神经元建模竞赛 | 从随时间变化的输入电流预测尖峰出现的时刻，用毫秒级符合度评分 | 可以直接检验模型的时序预测；竞赛分数与三档电流的次数误差没有换算关系。[原始评分规则](https://lcnwww.epfl.ch/gerstner/QuantNeuronMod2007/Lossfunction4.pdf) |
| Lueckmann 等的 SBI 基准 | 在预先规定的仿真任务和计算预算上，用参考后验检验推断方法 | 适合判断模拟器参数的后验质量。真实细胞上的电导没有这类逐细胞真值。[AISTATS 论文](https://proceedings.mlr.press/v130/lueckmann21a.html) |
| Gonçalves 等与 NOBLE | 前者训练神经密度估计器推断神经模型参数；后者把电生理特征嵌入和注入电流映射到电压 | 真实电压和丰富的细胞特征有额外信息。这里训练了同模拟库的九参数归一化流，并单列原始 HH 回放误差。[eLife 论文](https://elifesciences.org/articles/56261) · [NOBLE 原文](https://arxiv.org/abs/2506.04536) |
| PACE 与 Neural Diffusion Processes | 群体曲线能提供相关结构，以稀疏观测预测其他位置。扩散也可在函数值空间表示条件分布 | 我们比较了经验协方差条件预测、相邻细胞的曲线残差和联合残差扩散。实现面向当前三电流协议，未复刻两篇论文的完整算法。[PACE 作者材料](https://www.stat.ucdavis.edu/PACE/) · [ICML 论文](https://proceedings.mlr.press/v202/dutordoir23a.html) |
| TACO | 从电压迹提取放电特征，并拟合输入输出曲线 | 三点拟合的阈值幂律与 Hill 曲线纳入对照，附加自由度的效果由留出电流评分。[作者实现](https://github.com/Jballbe/TACO_pipeline/blob/eb5acbc0e116e778cd8969b42dbbbf34d23335f6/Firing_analysis.py) |

因此，本文能检验的主张是指定数据、观测预算和评分下，相对于公开可复现对手的表现。仅当一个模型在新细胞上预测得更准，还能把这种改善追溯到扩散组件时，才有实证理由说这里需要扩散。恢复真实细胞电导是另一个还需要独立证据的主张。

## 数据来历

Allen 的原始研究测量了小鼠神经元对注入电流的响应。本轮使用固定版本的第三方 Allen RMA 清单导出，带逐扫描的物理刺激幅度、时间和显式放电计数，并与此前已使用细胞的独立计数器交叉核对。没有显式计数的正电流只影响数据可用性统计，不能直接充当有标签样本。iSteps 提供独立的逐扫描表和原始 ABF 电压，公开示例未提供动物身份，按日期聚类只作敏感性分析。[Allen 原始研究](https://www.nature.com/articles/s41593-019-0417-0) · [固定版本的清单生成程序](https://github.com/Patel-Princy/INCM_project/blob/e035f400a43729528293d37b557682b5aeb0dbc7/src/data_audit/allen_inventory.py) · [iSteps 原始材料](https://github.com/garrettscarpa/iSteps/tree/3bf3e38637dd38875b5c94b2b5526053b5cd6f17)

## 参数后验最接近的先例

Simformer 在 Hodgkin–Huxley 仿真上根据多种观测推断参数，还估计给定电压时的能量。ConDiSim 的作者沿用七参数 HH 任务，把八个观测特征输入条件 DDPM，用参数边缘分布及电压回放与 Simformer 比较。论文附录 D.2 对这个任务给出图形比较。我们在自己的九参数、三电流协议上重新实现了其 HH 分支，使用相同的 300 步反向采样和噪声日程，并另列输入、样本量与批大小差异。给作者原始反向采样器和我们的实现完全相同的权重、条件及高斯噪声，训练损失相同，4,608 个输出坐标的最大绝对差为 6.6×10⁻⁷。两个任务上的成绩要分别解读。[实现核对](condisim-check.json)[Simformer 原文](https://proceedings.mlr.press/v235/gloeckler24a.html) · [ConDiSim 原文与附录](https://proceedings.mlr.press/v300/nautiyal26a.html) · [ConDiSim 作者的 HH 实现](https://github.com/mayank05942/ConDiSim-Conditional-Diffusion-Models-for-Simulation-Based-Inference/blob/965a8f538eecb72192c008fefffdb2962639f97e/hh/hh_main.py)

对最近仿真样本按观测差异做局部线性校正，有明确的 ABC 先例。用严格适当评分规则学习分布混合权重也有先例。这里实际检验的是，在相同仿真预算下，变化刺激布局的训练、一步扩散和局部校正 ABC 的组合能否泛化，以及移除扩散预训练的代价。算法构件的原创性与在这个实验中的预测价值需要分别判断。[Beaumont 等，2002](https://doi.org/10.1093/genetics/162.4.2025) · [Yao 等，2018](https://doi.org/10.1214/17-BA1091)
