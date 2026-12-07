# A2 · 一步扩散后验采样用于神经元跨刺激预测

**[中文项目总报告（PDF）](paper/project-report-zh.pdf)** · [在线阅读全文](docs/project-report.md) · [英文研究稿](paper/cross-current.pdf) · [实验索引与报告范围](docs/experiment-index.md)

本项目研究：从有限电压观测生成一组可复用的神经元参数，能否预测新刺激下的放电概率？我们用 32 步条件扩散教师训练一步学生，再以仿真真参数进行能量评分微调。三条已测记录只推断一次参数；不同刺激共用这些样本，通过前向仿真得到概率预测。

总报告围绕三个实验发现展开：

- **参数集合改善跨刺激概率预测。** 两批共 4,096 个模拟细胞上，5 ms 主任务的 Brier 由单组参数的 0.0947 降至学生的 0.0678。40 种刺激网格显示，绝对误差改善在放电过渡区域最大，残差集合和其他密度模型也呈现这一趋势。
- **样本预算决定完整预测成本。** 学生从 32 组增至 128 组参数，三刺激预测耗时由 3.84 增至 13.53 ms，Brier 仅再降低 0.0016。混合密度网络在相近总耗时下误差更低；五种子比较中，直接训练同结构学生也达到相近精度。
- **真实响应时序揭示模拟器失配。** 44 个真实细胞的 50 ms 脉冲上，事件 Brier 为 0.0477，但首次放电明显预测过早。终点事件与响应时序提供不同的模型检验。

正文给出主要结果与对照；附录 A–E 展开实现、分布基准、完整模拟实验、真实协议和复现入口。

![40种刺激的放电发生率，以及参数集合相对单组参数的Brier改善](docs/report-figures/stimulus-grid.png)

## 报告中的实验

| 研究内容 | 原始结果与协议 |
|---|---|
| 三种模拟脉冲与分布基线 | [跨刺激预测](docs/response-transfer/README.md) |
| 样本预算、完整耗时与 40 种刺激 | [补充实验记录](docs/sampling-supplement/README.md) |
| 五种子教师消融与真实跨电流检验 | [教师消融、iSteps、匹配布局](docs/claim-check/README.md) |
| 二维电导与精确双峰分布 | [多种子分布基准](docs/extended/README.md) |
| 真实跨脉冲时长与首次放电 | [真实记录检验](docs/cross-waveform/README.md) |

各实验使用的模型、观测与评分口径见对应协议。七维／九维推断、计数条件下的 Allen／人脑预测、序贯刺激设计、通信回放及早期单种子结果，保留在[完整实验索引](docs/experiment-index.md)中。

## 重建报告

正文图直接读取归档 CSV/JSON，无需重新训练或仿真。中文 PDF 需要 Python、NumPy、Matplotlib、Pandoc、XeLaTeX 和 Noto CJK 字体。

```bash
python scripts/plot_project_results.py --figures sampling-budget stimulus-grid stimulus-grid-methods
python scripts/render_active_report.py --project
```

英文稿的源文件为 [cross-current.tex](paper/cross-current.tex)，可在 paper 目录中使用 XeLaTeX 编译。各预测与评分阶段的命令见中文报告附录 E 和上述实验记录。

## 复现环境

新克隆的 Linux CPU 环境可安装仓库已验证的依赖组合：Python 3.12、PyTorch 2.9.1+cpu、sbi 0.26.1。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu'
uv pip install -r requirements.txt
```

原始二维模拟、训练与评估入口保存在[早期实验记录](docs/early-two-conductance.md)；当前主报告的冻结模型、数据与命令由附录 E 索引。
