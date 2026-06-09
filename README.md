# 发酵培养基优化 — RSM 与机器学习对比分析

本项目基于响应面法（RSM）和正则化机器学习（Ridge / Lasso / ElasticNet）对微生物发酵培养基进行建模与优化。

---

## 项目简介

- **响应值**：OD600（菌体光密度）、μmax（最大比生长速率，h⁻¹）
- **实验因子**（4 个，编码 −1/0/+1）：
  - x1：乳糖（15/20/25 g/L）
  - x2：马铃薯浸粉（20/40/60 g/L）
  - x3：磷酸二氢钾（10/20/30 g/L）
  - x4：半胱氨酸（1/3/5 g/L）
- **实验设计**：CCF（30 组）+ BBD（30 组）合并，共 54 组有效数据

---

## 目录结构

```
.
├── AGENTS.md              # AI 编程助手开发规范（详细技术指引）
├── README.md              # 本文件
│
├── data/                  # 数据文件
│   ├── data.csv           # 全量 54 组数据
│   ├── ccf.csv            # CCF 子集 30 组
│   ├── bbd.csv            # BBD 子集 30 组
│   └── data.xlsx          # 原始 Excel 数据源
│
├── scripts/               # Python 分析脚本
│   ├── rsm.py             # RSM 全二阶 OLS 回归
│   ├── ml.py              # Ridge / Lasso / ElasticNet
│   ├── opt_rsm.py         # 单目标 L-BFGS-B 优化
│   ├── generate_schemes.py # 多模型最优方案生成（自动缓存）
│   ├── figures.py         # 3D 响应面 + 等高线图
│   ├── figures_subsets.py # CCF/BBD 子集图
│   └── create_validation_excel.py  # 验证实验 Excel 生成
│
├── figures/               # 生成的图表（PNG, 300 dpi）
│   ├── Figure2A_OD600.png
│   ├── Figure2B_mumax.png
│   └── ...
│
├── reports/               # 分析报告与文档
│   ├── rsm_report.md
│   ├── ml_report.md
│   ├── 综合分析报告.md
│   ├── result_discussion.md
│   ├── discussion2.md              # 多模型最优方案（自动生成）
│   ├── 文献方法对比分析.md
│   ├── μmax_OD600差异分析.md
│   ├── 验证实验与补充实验设计分析.md
│   └── ...
│
├── references/            # 参考文献与外部资料
│   └── 文献1.pdf
│
└── archive/               # 废弃/遗留文件（不再维护）
```

---

## 快速开始

```bash
# 激活虚拟环境
source .venv/bin/activate

# 1. RSM 建模
python scripts/rsm.py data/data.csv

# 2. ML 正则化对比
python scripts/ml.py data/data.csv

# 3. 单目标优化
python scripts/opt_rsm.py

# 4. 生成多模型最优方案（含缓存，首次较慢，后续秒出）
python scripts/generate_schemes.py

# 5. 绘制响应面图
python scripts/figures.py
python scripts/figures_subsets.py
```

---

## 核心结论速览

| 目标 | 最佳模型 | Adj R² | MAPE | 说明 |
|:-----|:---------|:-------|:-----|:-----|
| **OD600** | BBD 子集 RSM | 0.834 | 2.49% | 模型可靠，可用于优化指导 |
| **OD600** | 全量 Ridge/Lasso/ElasticNet | ~0.74 | ~5% | 与 RSM 相当，但 CV-R² 低，存在过拟合 |
| **μmax** | CCF 子集 RSM | 0.767 | 4.25% | 子集内可靠，合并后失效 |
| **μmax** | 全量 RSM / ML | 0.40 / ~0.30 | 8–9% | **可靠性差**，主因是数据噪声高（纯误差占总方差 30%） |

> ⚠️ **μmax 警告**：任何基于 μmax 的优化结论均应标注为"仅供参考"，不建议作为唯一实验决策依据。

---

## 验证实验与补充实验

- **验证实验**：47 组多模型最优方案，详见 `reports/discussion2.md` 或 `data/Nisin验证与补充实验设计.xlsx`
- **补充实验**：8 组（4 个 +2 轴向点 + 4 个中心点重复），详见 `reports/补充实验.md` 与 `reports/验证实验与补充实验设计分析.md`

---

## 技术栈

- Python 3.12
- numpy, pandas, scipy
- scikit-learn（Ridge / Lasso / ElasticNet / StandardScaler / PolynomialFeatures）
- statsmodels（OLS / VIF）
- matplotlib（3D 响应面图）
- openpyxl（Excel 读写）

---

## 详细指引

- **开发规范与架构细节**：请阅读 [`AGENTS.md`](AGENTS.md)
- **文献方法对比分析**：[`reports/文献方法对比分析.md`](reports/文献方法对比分析.md)
- **μmax 建模困难根因**：[`reports/μmax_OD600差异分析.md`](reports/μmax_OD600差异分析.md)
