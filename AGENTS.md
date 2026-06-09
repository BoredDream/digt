# AGENTS.md

本文件为 AI 编程助手提供项目背景、运行方式与开发规范指引。阅读者被假设对该项目一无所知。

---

## 1. 项目概述

本项目是一组用于**生物发酵培养基优化**的响应面法（Response Surface Methodology, RSM）分析脚本与机器学习对比实验代码。核心任务是将微生物生长的两个响应值——
- **OD600**（菌体光密度，代表生物量）
- **μmax**（最大比生长速率，h⁻¹）

——建模为 4 个编码实验因子的函数：
- **x1**：乳糖（Lactose）
- **x2**：马铃薯浸粉（Potato Extract）
- **x3**：磷酸二氢钾（KH₂PO₄）
- **x4**：半胱氨酸（Cysteine）

因子采用编码值（−1, 0, +1），对应实际浓度范围见下表：

| 因子 | −1 水平 | 0 水平（中心） | +1 水平 | 步长 |
|------|---------|--------------|---------|------|
| x1（乳糖） | 15 g/L | 20 g/L | 25 g/L | 5 g/L |
| x2（马铃薯浸粉） | 20 g/L | 40 g/L | 60 g/L | 20 g/L |
| x3（磷酸二氢钾） | 10 g/L | 20 g/L | 30 g/L | 10 g/L |
| x4（半胱氨酸） | 1 g/L | 3 g/L | 5 g/L | 2 g/L |

实验设计包含 **CCF（Central Composite Face-centered，30 组）** 与 **BBD（Box-Behnken Design，30 组）** 两个子集，合并后共 **54 组** 数据，其中实验号 25–30 为中心点（两设计共用）。

---

## 2. 技术栈与依赖

- **语言**：Python 3.12（venv 位于 `.venv/`）
- **核心依赖**：
  - `numpy` — 数值计算
  - `pandas` — 数据读取与处理
  - `scipy` — 优化（`scipy.optimize.minimize`）
  - `scikit-learn` — 多项式特征、正则化回归（Ridge / Lasso / ElasticNet）、交叉验证、StandardScaler
  - `statsmodels` — OLS 全二阶多项式回归、公式 API、VIF 计算
  - `matplotlib` — 3D 响应面图、等高线图、Actual-vs-Predicted 散点图
  - `openpyxl` — Excel 文件读写

**无构建系统**：本项目是纯脚本集合，无 `pyproject.toml`、`setup.py`、`requirements.txt` 或测试框架。依赖通过手动 `pip install` 安装在 `.venv` 中。

---

## 3. 项目结构与文件组织

```
.
├── AGENTS.md              # 本文件：AI 编程助手指引
├── README.md              # 项目总览与快速开始
│
├── data/                  # 数据文件
│   ├── data.csv           # 全量 54 组实验数据（CCF + BBD 合并）
│   ├── ccf.csv            # CCF 子集（实验号 1–30），30 组
│   ├── bbd.csv            # BBD 子集（实验号 25–54），30 组
│   ├── data.xlsx          # 原始 Excel 数据源
│   ├── Nisin实验设计（讨论）.xlsx
│   └── Nisin验证与补充实验设计.xlsx
│
├── scripts/               # Python 分析脚本
│   ├── rsm.py             # OLS 全二阶多项式回归（statsmodels）
│   ├── ml.py              # Ridge / Lasso / ElasticNet + VIF + 10 折 CV
│   ├── opt_rsm.py         # 单目标 L-BFGS-B 优化
│   ├── generate_schemes.py # 多模型最优方案生成器
│   ├── figures.py         # 全量数据 3D 响应面 + 等高线
│   ├── figures_subsets.py # CCF / BBD 子集响应面图
│   └── create_validation_excel.py  # 验证/补充实验 Excel 生成器
│
├── figures/               # 生成的图表（PNG，300 dpi）
│   ├── Figure2A_OD600.png
│   ├── Figure2B_mumax.png
│   ├── Figure3_ActualVsPredicted.png
│   ├── Figure2A_OD600_BBD.png
│   ├── Figure2B_mumax_BBD.png
│   ├── Figure2A_OD600_CCF.png
│   ├── Figure2B_mumax_CCF.png
│   └── RSM_Plot_OD600_x1x2.png
│
├── reports/               # 分析报告与文档（Markdown / Word）
│   ├── rsm_report.md
│   ├── ml_report.md
│   ├── 综合分析报告.md
│   ├── result_discussion.md
│   ├── discussion2.md              # generate_schemes.py 自动生成
│   ├── 多模型最优培养基方案报告.md
│   ├── 文献方法对比分析.md
│   ├── μmax_OD600差异分析.md
│   ├── 验证实验与补充实验设计分析.md
│   ├── 任务完成摘要.md
│   ├── 补充实验.md
│   ├── genetate_describe.md
│   ├── result.docx
│   ├── imag.docx
│   └── 附件1.docx
│
├── references/            # 参考文献与外部资料
│   ├── 文献1.pdf
│   ├── 响应面法分析（作图）.pdf
│   └── 响应面法作图.zip
│
├── archive/               # 废弃/遗留文件（不再使用）
│   ├── im.py
│   ├── imag2.py
│   ├── imag.md
│   ├── image.png
│   ├── RSM_Plot_OD600_x1x2.png
│   └── generate_schemes.py.bak
│
├── .venv/                 # Python 3.12 虚拟环境
├── .vscode/               # VS Code 设置
├── .claude/               # Claude Code 本地权限设置
└── .schemes_cache.pkl     # generate_schemes.py 运行时缓存
```

---

## 4. 数据格式

所有 CSV 文件采用 **UTF-8 with BOM** 编码（`bbd.csv`/`ccf.csv` 带 BOM），列名固定为：

```
实验号, x1_乳糖, x2_马铃薯浸粉, x3_磷酸二氢钾, x4_半胱氨酸, μmax, OD600
```

- `实验号`：整数，1–54
- 因子列：编码值 −1, 0, +1（部分子集可能包含小数，如中心点重复均值）
- `μmax`：浮点数，单位 h⁻¹
- `OD600`：浮点数，无量纲

**注意**：`data.csv` 中实验号 25–30 的 μmax/OD600 值是 6 次中心点重复的平均值，而非原始 10 次重复的完整数据。

---

## 5. 运行脚本与工作流

所有脚本均在项目根目录、激活 `.venv` 后运行：

```bash
source .venv/bin/activate
```

### 5.1 核心分析脚本

| 脚本 | 用法 | 说明 |
|------|------|------|
| `rsm.py` | `python rsm.py <csv路径>` | OLS 全二阶多项式，输出回归方程、β 系数表、MSE/RMSE/MAE/MAPE/R²/Adj R²、不显著项（p>0.05） |
| `ml.py` | `python ml.py <csv路径>` | Ridge/Lasso/ElasticNet（10 折 CV 选 λ），输出 VIF 表、汇总指标表、系数对比表 |
| `opt_rsm.py` | `python opt_rsm.py` | 多起点 L-BFGS-B 优化，分别用 BBD 模型最大化 OD600、CCF 模型最大化 μmax |
| `generate_schemes.py` | `python generate_schemes.py` | 4 模型 × 2 目标多起点优化，生成 `discussion2.md` |

**推荐运行顺序**：
```bash
# 1. RSM 分数据集建模
python scripts/rsm.py data/data.csv   # 全量 54 组
python scripts/rsm.py data/ccf.csv    # CCF 子集 30 组
python scripts/rsm.py data/bbd.csv    # BBD 子集 30 组

# 2. ML 正则化对比（仅全量数据有意义）
python scripts/ml.py data/data.csv

# 3. 优化
python scripts/opt_rsm.py

# 4. 多模型方案生成
python scripts/generate_schemes.py

# 5. 可视化
python scripts/figures.py
python scripts/figures_subsets.py
```

### 5.2 可视化脚本

| 脚本 | 输出文件 | 说明 |
|------|----------|------|
| `scripts/figures.py` | `figures/Figure2A_OD600.png`, `figures/Figure2B_mumax.png`, `figures/Figure3_ActualVsPredicted.png` | 全量数据：6 组因子对 ×（3D 响应面 + 2D 等高线），以及 Actual vs Predicted |
| `scripts/figures_subsets.py` | `figures/Figure2A_OD600_CCF.png`, `figures/Figure2B_mumax_CCF.png`, `figures/Figure2A_OD600_BBD.png`, `figures/Figure2B_mumax_BBD.png` | 分别对 CCF / BBD 子集拟合并绘制响应面 |
| `archive/im.py` | `figures/Figure2A_OD600.png`（会覆盖） | **遗留脚本**，仅 CCF 子集，已废弃 |
| `archive/imag2.py` | `figures/Figure3_ActualVsPredicted.png`（会覆盖） | **遗留脚本**，仅 CCF 子集，已废弃 |

⚠️ **输出冲突警告**：`im.py` 和 `imag2.py` 会覆盖 `figures.py` 的同名输出文件。如需运行，请在单独目录中执行或重命名输出。

### 5.3 模型选择逻辑

- **OD600**：`opt_rsm.py` 和 `generate_schemes.py` 中 RSM 部分使用 **BBD 模型**（Adj R²=0.834, MAPE=2.49%），优于 CCF（Adj R²=0.668）。
- **μmax**：RSM 部分使用 **CCF 模型**（Adj R²=0.767, MAPE=4.25%），优于 BBD（Adj R²=0.534）。
- **ML 模型**（Ridge/Lasso/ElasticNet）：均基于**全量 54 组数据**训练，特征为二阶多项式展开（14 维：4 线性 + 4 二次 + 6 交互），X/Y 经 `StandardScaler` 标准化。

---

## 6. 架构与关键设计决策

### 6.1 多项式展开

所有脚本统一使用**全二阶模型**，共 15 个参数（1 截距 + 4 线性 + 4 二次 + 6 交互）。

- `rsm.py` / `opt_rsm.py`：使用 `statsmodels.formula.api.ols`，通过 `Q("x1_乳糖")` 处理中文列名，公式显式写出所有交互项与二次项。
- `ml.py` / `generate_schemes.py`：使用 `sklearn.preprocessing.PolynomialFeatures(degree=2, include_bias=False)` 生成特征矩阵，再用 `StandardScaler` 标准化。

### 6.2 评价指标

各脚本内部统一定义并输出以下指标：

| 指标 | 公式/来源 |
|------|-----------|
| MSE | 均方误差 |
| RMSE | `sqrt(MSE)` |
| MAE | 平均绝对误差 |
| MAPE | 平均绝对百分比误差（×100，以百分比显示） |
| R² | 决定系数 |
| Adj R² | `1 - (1-R²)(n-1)/(n-p-1)`，其中 `p` 为模型参数个数 |
| CV-R² | `ml.py` 中 10 折交叉验证的 R² 均值 |
| VIF | 方差膨胀因子，`statsmodels.stats.outliers_influence.variance_inflation_factor` |

### 6.3 优化器

- `scipy.optimize.minimize` with `method='L-BFGS-B'`
- 搜索域：编码空间 `[−1, 1]⁴`
- 多起点：3000–5000 个随机初始点，保留最优解
- `generate_schemes.py` 额外使用编码空间距离阈值（`MIN_DIST=0.15`）对局部最优解去重

### 6.4 可视化约定

- 字体：`DejaVu Serif`，字号 10
- 3D 曲面：`cmap='jet'`，`alpha=0.85`，黑色网格线
- 等高线：20 层级，`clabel` 内嵌标注
- 实验散点：红色圆点/方块，`edgecolors='black'`
- 图注标签：`(a)`–`(f)`，使用 `text2D` 或 `text` 置于左上角
- 保存格式：PNG，`dpi=300`，`bbox_inches='tight'`
- `matplotlib.use('Agg')` 用于无 GUI 环境

---

## 7. 代码风格指南

- **编码**：脚本文件使用 UTF-8；CSV 输出使用 `utf-8-sig`（带 BOM，兼容 Excel）。
- **注释风格**：模块级 docstring 说明用法与输入格式；分段注释使用 `===` 或 `---` 分隔线 + 中文标题。
- **变量命名**：
  - 中文列名原样保留（如 `x1_乳糖`、`OD600`、`μmax`），通过 `Q()` 引用；
  - 英文缩写用于内部变量（`X`, `y_od`, `y_mu`, `rmse_od` 等）；
  - 全局常量使用全大写（`CENTER`, `STEP`, `BOUNDS`, `N_STARTS`）。
- **字符串格式化**：混合使用 f-string 与 `.format()`，无强制统一要求。
- **无类型注解**：本项目未使用 `typing` 模块，函数签名均为裸类型。
- **无 linter/formatter 配置**：未配置 `black`、`ruff`、`flake8` 等工具。

---

## 8. 测试与质量保证

**本项目无单元测试、无集成测试、无 CI/CD。**

验证方式依赖：
1. **手工对比报告**：`reports/rsm_report.md`、`reports/ml_report.md` 中记录了各脚本的历史运行输出，修改后应重新运行并核对关键指标（Adj R²、MAPE、显著项数量）是否一致。
2. **图表视觉检查**：`scripts/figures.py` 等输出到 `figures/` 目录，修改后应打开检查坐标轴标签、散点位置、色条范围。
3. **数据一致性检查**：`data/data.csv`、`data/ccf.csv`、`data/bbd.csv` 的实验号 25–30 应完全一致（中心点共用）。

---

## 9. 输出与产物管理

- **PNG 图片**：运行可视化脚本会覆写 `figures/` 下同名文件；建议在重要节点手动备份或重命名。
- **Markdown 报告**：`scripts/generate_schemes.py` 覆写 `reports/discussion2.md`；其他 `reports/*.md` 为手动维护的历史报告，脚本不会自动修改。
- **Word/PDF**：`reports/result.docx`、`references/*.pdf` 为人工撰写或外部资料，**不应被脚本修改**。

---

## 10. 安全与注意事项

- **无敏感信息**：CSV 中仅包含实验数据，无个人信息或凭证。
- **无网络请求**：所有脚本均为本地计算，不涉及 HTTP 请求或外部 API。
- **虚拟环境隔离**：`.venv` 为本地隔离环境，`include-system-site-packages = false`。
- **文件覆写风险**：`im.py`、`imag2.py` 与 `figures.py` 输出同名 PNG；`generate_schemes.py` 覆写 `discussion2.md`。运行前请确认无需保留旧文件。
- **μmax 模型可靠性警告**：所有模型对 μmax 的预测能力均显著弱于 OD600。ML 模型的 CV-R² 为负值（Ridge: −0.49, Lasso: −0.64），全量 RSM 的 Adj R² 仅 0.40。**任何基于 μmax 的优化结论都应标注为“仅供参考”，不建议直接用于实验决策。**

---

## 11. 常见任务速查

| 任务 | 命令 |
|------|------|
| 重新跑 RSM 全量 | `python scripts/rsm.py data/data.csv` |
| 重新跑 RSM 子集 | `python scripts/rsm.py data/ccf.csv && python scripts/rsm.py data/bbd.csv` |
| 重新跑 ML | `python scripts/ml.py data/data.csv` |
| 重新生成全量图 | `python scripts/figures.py` |
| 重新生成子集图 | `python scripts/figures_subsets.py` |
| 运行优化 | `python scripts/opt_rsm.py` |
| 生成多模型方案 | `python scripts/generate_schemes.py` |
| 查看已安装包 | `pip list`（在激活的 venv 中） |
