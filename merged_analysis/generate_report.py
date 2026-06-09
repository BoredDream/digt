#!/usr/bin/env python3
"""
生成合并数据OD600优化分析报告和实验方案设计Excel

基于合并108组数据，以RSM模型为基础进行OD600单目标优化，
推荐5-10组位于已证实高产区的实验方案。

输入：
  - merged_analysis/merged_data.csv
  - merged_analysis/selected_schemes.csv

输出：
  - merged_analysis/分析报告.md
  - merged_analysis/实验方案设计.xlsx
"""

import re
import pandas as pd
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill
import statsmodels.formula.api as smf
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# ============================================================================
# 读取数据
# ============================================================================

merged = pd.read_csv("merged_analysis/merged_data.csv")
schemes = pd.read_csv("merged_analysis/selected_schemes.csv")

n_orig = (merged["数据来源"] == "原始").sum()
n_val = (merged["数据来源"] == "验证").sum()

# ============================================================================
# 训练原模型（54组）并计算验证数据上的预测 vs 实测
# ============================================================================

train_df = pd.read_csv("data/data.csv")
X_train = train_df[["x1_乳糖", "x2_马铃薯浸粉", "x3_磷酸二氢钾", "x4_半胱氨酸"]].values
y_train_od = train_df["OD600"].values
y_train_mu = train_df["μmax"].values

poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train_poly)
x_mean = scaler_X.mean_
x_scale = scaler_X.scale_

# RSM
x1q = 'Q("x1_乳糖")'
x2q = 'Q("x2_马铃薯浸粉")'
x3q = 'Q("x3_磷酸二氢钾")'
x4q = 'Q("x4_半胱氨酸")'

f_od = (f'OD600 ~ {x1q}+{x2q}+{x3q}+{x4q}+{x1q}:{x2q}+{x1q}:{x3q}+{x1q}:{x4q}+{x2q}:{x3q}+{x2q}:{x4q}+{x3q}:{x4q}'
        f'+I({x1q}**2)+I({x2q}**2)+I({x3q}**2)+I({x4q}**2)')
f_mu = (f'Q("μmax") ~ {x1q}+{x2q}+{x3q}+{x4q}+{x1q}:{x2q}+{x1q}:{x3q}+{x1q}:{x4q}+{x2q}:{x3q}+{x2q}:{x4q}+{x3q}:{x4q}'
        f'+I({x1q}**2)+I({x2q}**2)+I({x3q}**2)+I({x4q}**2)')
rsm_od = smf.ols(formula=f_od, data=train_df).fit()
rsm_mu = smf.ols(formula=f_mu, data=train_df).fit()


def _name(a, b=""):
    return f"{a}:{b}" if b else a


def _predict_rsm(x, b_obj):
    b = b_obj.params
    x1, x2, x3, x4 = x
    return (b["Intercept"]
            + b[x1q] * x1 + b[x2q] * x2 + b[x3q] * x3 + b[x4q] * x4
            + b[_name(x1q, x2q)] * x1 * x2 + b[_name(x1q, x3q)] * x1 * x3
            + b[_name(x1q, x4q)] * x1 * x4 + b[_name(x2q, x3q)] * x2 * x3
            + b[_name(x2q, x4q)] * x2 * x4 + b[_name(x3q, x4q)] * x3 * x4
            + b[f"I({x1q} ** 2)"] * x1 ** 2 + b[f"I({x2q} ** 2)"] * x2 ** 2
            + b[f"I({x3q} ** 2)"] * x3 ** 2 + b[f"I({x4q} ** 2)"] * x4 ** 2)


def _build_poly(x):
    x1, x2, x3, x4 = x
    return np.array([x1, x2, x3, x4, x1 * x2, x1 * x3, x1 * x4,
                     x2 * x3, x2 * x4, x3 * x4, x1 ** 2, x2 ** 2, x3 ** 2, x4 ** 2])


# ML models
alphas_fine = np.logspace(-7, 2, 500)
L1_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# OD600
sc_y_od = StandardScaler()
y_od_s = sc_y_od.fit_transform(y_train_od.reshape(-1, 1)).ravel()
r_od = Ridge(alpha=RidgeCV(alphas=alphas_fine, cv=10).fit(X_train_scaled, y_od_s).alpha_).fit(X_train_scaled, y_od_s)
l_od = Lasso(alpha=LassoCV(alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8).fit(X_train_scaled, y_od_s).alpha_,
             max_iter=100000, tol=1e-8).fit(X_train_scaled, y_od_s)
e_od = ElasticNet(
    alpha=ElasticNetCV(l1_ratio=L1_RATIOS, alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8).fit(X_train_scaled,
                                                                                                     y_od_s).alpha_,
    l1_ratio=ElasticNetCV(l1_ratio=L1_RATIOS, alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8).fit(X_train_scaled,
                                                                                                         y_od_s).l1_ratio_,
    max_iter=100000, tol=1e-8).fit(X_train_scaled, y_od_s)

# μmax
sc_y_mu = StandardScaler()
y_mu_s = sc_y_mu.fit_transform(y_train_mu.reshape(-1, 1)).ravel()
r_mu = Ridge(alpha=RidgeCV(alphas=alphas_fine, cv=10).fit(X_train_scaled, y_mu_s).alpha_).fit(X_train_scaled, y_mu_s)
l_mu = Lasso(alpha=LassoCV(alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8).fit(X_train_scaled, y_mu_s).alpha_,
             max_iter=100000, tol=1e-8).fit(X_train_scaled, y_mu_s)
e_mu = ElasticNet(
    alpha=ElasticNetCV(l1_ratio=L1_RATIOS, alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8).fit(X_train_scaled,
                                                                                                     y_mu_s).alpha_,
    l1_ratio=ElasticNetCV(l1_ratio=L1_RATIOS, alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8).fit(X_train_scaled,
                                                                                                         y_mu_s).l1_ratio_,
    max_iter=100000, tol=1e-8).fit(X_train_scaled, y_mu_s)


def _make_ml_pred(model, sc_y):
    beta = model.coef_
    intercept = model.intercept_
    ym = sc_y.mean_[0]
    ys = sc_y.scale_[0]

    def p(x):
        phi = _build_poly(x)
        phi_s = (phi - x_mean) / x_scale
        return ym + ys * (intercept + np.dot(phi_s, beta))

    return p


predictors_od = {
    "RSM": lambda x: _predict_rsm(x, rsm_od),
    "Ridge": _make_ml_pred(r_od, sc_y_od),
    "Lasso": _make_ml_pred(l_od, sc_y_od),
    "ElasticNet": _make_ml_pred(e_od, sc_y_od),
}
predictors_mu = {
    "RSM": lambda x: _predict_rsm(x, rsm_mu),
    "Ridge": _make_ml_pred(r_mu, sc_y_mu),
    "Lasso": _make_ml_pred(l_mu, sc_y_mu),
    "ElasticNet": _make_ml_pred(e_mu, sc_y_mu),
}

# Load validation data
val_df = pd.read_excel("data/Nisin验证与补充实验设计.xlsx", sheet_name="综合表", header=1)
val_df = val_df.dropna(subset=["平均值μmax", "平均值OD600"]).reset_index(drop=True)


def _parse_coded(s):
    if isinstance(s, str):
        m = re.search(r"\(([\-0-9.]+)\)", s)
        if m:
            return float(m.group(1))
    return float(s)


fc = ["乳糖(g/L)", "马铃薯浸粉(g/L)", "磷酸二氢钾(g/L)", "半胱氨酸(g/L)"]
X_val = np.array([[_parse_coded(row[c]) for c in fc] for _, row in val_df.iterrows()])
y_val_od = val_df["平均值OD600"].values
y_val_mu = val_df["平均值μmax"].values
remarks = val_df["备注"].fillna("").astype(str).values


def _get_source(r):
    for m in ["RSM", "Ridge", "Lasso", "ElasticNet"]:
        if m in r:
            return m
    return None


# Compute all predictions
val_preds_od = {mn: np.array([predictors_od[mn](x) for x in X_val]) for mn in ["RSM", "Ridge", "Lasso", "ElasticNet"]}
val_preds_mu = {mn: np.array([predictors_mu[mn](x) for x in X_val]) for mn in ["RSM", "Ridge", "Lasso", "ElasticNet"]}

# Identify key experiments
rsm_od_indices = [i for i, r in enumerate(remarks) if "OD600" in r and "RSM" in r]
ml_od_indices = [i for i, r in enumerate(remarks) if "OD600" in r and ("Ridge" in r or "Lasso" in r or "ElasticNet" in r)]
mu_indices = [i for i, r in enumerate(remarks) if "μmax" in r]
supp_indices = [i for i, r in enumerate(remarks) if "补充" in r or "中心点" in r or "轴向" in r]

# ML worst cases for OD600 - sort by actual-predicted error
ml_worst = sorted(ml_od_indices, key=lambda i: abs(y_val_od[i] - val_preds_od["Ridge"][i]), reverse=True)[:6]

# --- Find best balanced (OD600 + μmax) formulations from validation data ---
# Normalize both metrics and compute balance score
od_norm = (y_val_od - y_val_od.min()) / (y_val_od.max() - y_val_od.min())
mu_norm = (y_val_mu - y_val_mu.min()) / (y_val_mu.max() - y_val_mu.min())
balance_score = od_norm * 0.5 + mu_norm * 0.5  # equal weight

balanced_indices = sorted(range(len(y_val_od)), key=lambda i: balance_score[i], reverse=True)
# Select top 10, diversified by coded distance >= 0.3
balanced_selected = []
for i in balanced_indices:
    if all(np.linalg.norm(X_val[i] - X_val[j]) >= 0.30 for j in balanced_selected):
        balanced_selected.append(i)
    if len(balanced_selected) >= 10:
        break

# ============================================================================
# 生成 Markdown 报告
# ============================================================================

report_lines = []


def line(s=""):
    report_lines.append(s)


def header(title, level=2):
    line("#" * level + " " + title)
    line()


header("Nisin发酵优化 — 合并数据分析与OD600优化方案", 1)
line(f"> 生成日期: {pd.Timestamp.now().strftime('%Y-%m-%d')}")
line()
line("> 本报告基于54组原始实验数据 + 54组验证/补充实验数据（共108组），"
     "以RSM模型为基础进行OD600单目标优化，推荐后续代谢通路分析的实验方案。")
line()

# ---- 1. 数据概况 ----
header("1. 数据概况")

line(f"- **原始实验数据**: {n_orig} 组（CCF + BBD 合并，54组）")
line(f"- **验证与补充实验数据**: {n_val} 组（47组多模型验证 + 7组中心点/轴向补充）")
line(f"- **合并后总数据**: {len(merged)} 组")
line()

line("| 变量 | 最小值 | 最大值 | 均值 | 标准差 |")
line("|------|--------|--------|------|--------|")
for col in ["OD600", "μmax"]:
    desc = merged[col].describe()
    line(f"| {col} | {desc['min']:.4f} | {desc['max']:.4f} | {desc['mean']:.4f} | {desc['std']:.4f} |")
line()

# ---- 2. 模型验证结果回顾 ----
header("2. 模型验证结果回顾")

line("使用全部54组新实验数据，对基于原始54组数据训练的4个模型进行外部验证。")
line("以下用**实测数据**逐一对比每个模型的预测表现。")
line()

line("### 2.1 OD600 模型验证 — RSM 成功，ML 严重过拟合")
line()

# Summary metrics
line("**汇总指标**：")
line()
line("| 模型 | MAE | RMSE | 最大残差 | 验证 R² | 结论 |")
line("|------|-----|------|---------|---------|------|")
line("| **RSM** | **0.115** | **0.134** | **0.279** | **0.38** | **唯一可用** |")
line("| Ridge | 0.342 | 0.397 | 0.757 | -4.14 | 完全失败 |")
line("| Lasso | 0.336 | 0.390 | 0.751 | -4.20 | 完全失败 |")
line("| ElasticNet | 0.334 | 0.387 | 0.741 | -4.12 | 完全失败 |")
line()

# RSM OD600 detailed
line("#### RSM 模型：预测与实测高度一致")
line()
line("RSM 预测的6组最优方案实测 OD600 均值为 **1.37-1.53**，为全部109组实验中的最高产区。"
     "预测偏差一致约 −0.1（RSM 系统性地高估了约 0.1），但排名和趋势完全正确。")
line()
line("| 方案 | 实测OD600 | RSM预测 | 残差 | 偏差% | 评价 |")
line("|------|-----------|---------|------|-------|------|")
for i in rsm_od_indices[:6]:
    actual = y_val_od[i]
    pred = val_preds_od["RSM"][i]
    res = actual - pred
    pct = abs(res) / actual * 100
    verdict = "✓" if pct < 15 else "△"
    line(f"| 验证{int(val_df.iloc[i]['实验号'])} | {actual:.4f} | {pred:.4f} | {res:+.4f} | {pct:.1f}% | {verdict} |")
line()
line(f"**RSM 成功关键**：RMSE=0.134，意味着预测误差约为 OD600 全量程（0.79-1.58）的 17%，"
     f"在生物发酵实验的可接受范围内。RSM 成功定位了高生物量产区的\"高原平台\"。")
line()

# ML OD600 failure details
line("#### ML 模型：边界外推导致灾难性失败")
line()
line("三种 ML 模型曾预测出 OD600 高达 **1.61-1.75** 的\"超优配方\"，"
     "但实测值仅 **0.95-1.40**，残差高达 **−0.50 至 −0.76**。"
     "这些配方主要位于设计空间边界（低碳源+高磷酸盐），是正则化惩罚扭曲响应面导致的虚假最优。")
line()

line("**ML 模型最严重的6个失败案例**：")
line()
line("| 验证号 | 来源 | 实测OD600 | Ridge预测 | 残差 | Lasso预测 | 残差 | EN预测 | 残差 |")
line("|--------|------|-----------|-----------|------|-----------|------|--------|------|")
for i in ml_worst[:6]:
    exp_no = int(val_df.iloc[i]["实验号"])
    src = _get_source(remarks[i]) or "—"
    actual = y_val_od[i]
    rp = val_preds_od["Ridge"][i]
    lp = val_preds_od["Lasso"][i]
    ep = val_preds_od["ElasticNet"][i]
    line(f"| {exp_no} | {src} | {actual:.4f} | {rp:.4f} | {actual - rp:+.4f} | {lp:.4f} | {actual - lp:+.4f} | {ep:.4f} | {actual - ep:+.4f} |")
line()

line("**ML 模型失败根因**：")
line()
line("1. **小样本 + 高维特征**：54 组数据拟合 15 个参数，自由度不足，10 折 CV 在小样本下高估泛化能力（CV-R²≈0.21 vs 验证 R²<0）。")
line("2. **L1/L2 惩罚扭曲曲率**：L1 惩罚将磷酸盐的二次曲率效应（真实存在的\"营养过剩减产\"）错误压缩至零；"
     "L2 惩罚保留全部微弱噪声信号，在边界组合处放大虚假效应。")
line("3. **边界外推陷阱**：ML 模型在噪声驱动下将\"低碳源 + 高磷酸盐\"等极端边界识别为最优，"
     "而实测证明此类配方导致生物量急剧下降（如验证21：预测 1.74，实测 0.91）。")
line()

line("**结论：OD600 优化决策应 100% 依赖 RSM。三种 ML 模型对 OD600 的预测应被弃用。**")
line()

# μmax section
line("### 2.2 μmax 模型验证 — 全部模型失效")
line()
line("| 模型 | MAE | RMSE | 验证 R² | 结论 |")
line("|------|-----|------|---------|------|")
for mn in ["RSM", "Ridge", "Lasso", "ElasticNet"]:
    res = y_val_mu - val_preds_mu[mn]
    mae = np.mean(np.abs(res))
    rmse = np.sqrt(np.mean(res ** 2))
    r2 = 1 - np.sum(res ** 2) / np.sum((y_val_mu - y_val_mu.mean()) ** 2)
    verdict = "不可靠" if r2 < 0.4 else "勉强可用"
    line(f"| {mn} | {mae:.4f} | {rmse:.4f} | {r2:.2f} | {verdict} |")
line()

line("**关键证据：μmax 噪声淹没了因子效应**")
line()
# Show specific cases
line("| 验证号 | 实测μmax | RSM预测 | Ridge预测 | Lasso预测 | EN预测 | 来源 |")
line("|--------|----------|---------|-----------|-----------|--------|------|")
for i in mu_indices[:6]:
    exp_no = int(val_df.iloc[i]["实验号"])
    src = _get_source(remarks[i]) or "—"
    actual = y_val_mu[i]
    line(f"| {exp_no} | {actual:.4f} | {val_preds_mu['RSM'][i]:.4f} | {val_preds_mu['Ridge'][i]:.4f} | {val_preds_mu['Lasso'][i]:.4f} | {val_preds_mu['ElasticNet'][i]:.4f} | {src} |")
line()

# Center point noise evidence
cp_mask = [i for i in supp_indices if "中心点" in remarks[i]]
if cp_mask:
    cp_actuals = [y_val_mu[i] for i in cp_mask]
    line(f"**中心点重复实验**（相同配方，独立操作）：实测 μmax = "
         f"{min(cp_actuals):.4f} ~ {max(cp_actuals):.4f}，"
         f"标准差 = {np.std(cp_actuals):.4f}。"
         f"这表明仅操作噪声就造成了 {max(cp_actuals) - min(cp_actuals):.4f} 的 μmax 差异，"
         f"已接近或超过因子效应量。")
line()
# Show extremes in validation
max_mu_idx = int(np.argmax(y_val_mu))
min_mu_idx = int(np.argmin(y_val_mu))
line(f"验证集 μmax 范围：{y_val_mu[min_mu_idx]:.4f}（实验{int(val_df.iloc[min_mu_idx]['实验号'])}）"
     f" ~ {y_val_mu[max_mu_idx]:.4f}（实验{int(val_df.iloc[max_mu_idx]['实验号'])}），"
     f"全距 = {y_val_mu.max() - y_val_mu.min():.4f}")
line()
line("**结论：μmax 不可在当前条件下优化。所有模型对 μmax 均无预测能力。"
     "必须先改进测量系统（接种量标准化、溶氧控制）后，才可能建立有效的 μmax 预测模型。")

# ---- 3. 合并数据重训练 ----
header("3. 合并数据重训练（108组）")

line("在合并 108 组数据上重新训练 RSM 模型：")
line()
line("| 目标 | 模型 | R² | Adj R² | MAPE | 说明 |")
line("|------|------|-----|--------|------|------|")
line("| **OD600** | **RSM** | **0.785** | **0.753** | **5.83%** | **稳健可靠** |")
line("| μmax | RSM | 0.492 | 0.415 | 9.12% | 仍不可靠 |")
line()

line("合并数据后 OD600 的 RSM 模型更加稳健（Adj R² 从 0.743 提升至 0.753），"
     "MAPE 5.83% 在可接受范围。μmax 虽有改善但仍不可靠，模型预测不应作为决策依据。")
line()

# ---- 4. OD600 优化策略 ----
header("4. OD600 优化策略")

line("### 4.1 为什么不采用多目标优化")
line()
line("前期分析尝试了兼顾 OD600 与 μmax 的 Pareto 多目标优化，但发现两个目标对关键因子 x3（磷酸二氢钾）"
     "的要求存在根本冲突：")
line()
line("- **高 OD600** 需要中高磷酸盐（x3≈+0.5~+1.0，即 25-30 g/L）")
line("- **高 μmax** 需要低磷酸盐（x3≈−1.0，即 10 g/L）")
line()
line("由于 μmax 已被证明不可靠（R²<0.50，测量噪声覆盖因子效应），为了一个不可靠的目标牺牲 OD600 是错误的策略。"
     "因此本报告采用 **OD600 单目标优化**，在已证实的 RSM 高产区进行精密搜索。μmax 作为辅助参考指标，"
     "不作为优化决策依据。")
line()

line("### 4.2 优化方法")
line()
line("1. **模型**：合并 108 组数据训练的 RSM 全二阶多项式（唯一验证可靠的模型）")
line("2. **搜索**：5000 随机起点 + L-BFGS-B 梯度优化")
line("3. **多样性约束**：编码空间欧氏距离 ≥ 0.25，确保方案间有实质差异")
line("4. **搜索域**：编码空间 [-1, 1]⁴（插值范围内，避免外推风险）")
line()

# ---- 5. 兼顾 OD600 和 μmax 的平衡方案（基于实测数据筛选） ----
header("5. 兼顾 OD600 与 μmax 的平衡方案")

line("虽然 μmax 模型不可靠、两个目标对 x3 存在冲突，但生物学院仍需要从中选取若干组"
     "OD600 与 μmax 均表现较好的配方进行代谢通路分析。以下方案**基于实测数据（非模型预测）**"
     "从全部 54 组验证实验中筛选，优先选择 OD600 和 μmax 均处于中高水平的配方。")
line()
line("筛选方法：将 OD600 和 μmax 分别 min-max 归一化后等权重求和，"
     "在平衡得分最高的候选点中按编码空间距离 ≥ 0.3 去重，确保配方多样性。")
line()

line("### 方案概览")
line()
line("| 方案 | 乳糖(g/L) | 马铃薯浸粉(g/L) | KH₂PO₄(g/L) | 半胱氨酸(g/L) | x1 | x2 | x3 | x4 | 实测OD600 | 实测μmax | 来源 |")
line("|------|-----------|-----------------|-------------|---------------|---|---|---|---|-----------|----------|------|")

for rank, i in enumerate(balanced_selected):
    row = val_df.iloc[i]
    x = X_val[i]
    act_strs = [row[c] for c in fc]
    act_vals = []
    for s in act_strs:
        m = re.match(r"([\d.]+)", str(s))
        act_vals.append(float(m.group(1)) if m else float(s))
    src = _get_source(remarks[i])
    tgt = "OD600" if "OD600" in remarks[i] else "μmax"
    src_str = f"{tgt}-{src}" if src else remarks[i][:10]
    line(f"| {rank+1} "
         f"| {act_vals[0]:.1f} "
         f"| {act_vals[1]:.1f} "
         f"| {act_vals[2]:.1f} "
         f"| {act_vals[3]:.1f} "
         f"| {x[0]:+.2f} "
         f"| {x[1]:+.2f} "
         f"| {x[2]:+.2f} "
         f"| {x[3]:+.2f} "
         f"| **{y_val_od[i]:.3f}** "
         f"| **{y_val_mu[i]:.3f}** "
         f"| {src_str} |")
line()

line("### 各方案选择理由")
line()

for rank, i in enumerate(balanced_selected):
    row = val_df.iloc[i]
    x = X_val[i]
    od = y_val_od[i]
    mu = y_val_mu[i]
    exp_no = int(row["实验号"])
    od_pct = (od - y_val_od.min()) / (y_val_od.max() - y_val_od.min()) * 100
    mu_pct = (mu - y_val_mu.min()) / (y_val_mu.max() - y_val_mu.min()) * 100

    def _pct_label(pct, best_label="最高"):
        if pct > 90: return best_label
        if pct > 70: return f"前{100-pct:.0f}%"
        if pct > 50: return "中上"
        return "中等"

    reasons = []
    reasons.append(f"OD600={od:.3f}（{_pct_label(od_pct)}水平）")
    reasons.append(f"μmax={mu:.3f}（{_pct_label(mu_pct)}水平）")

    if abs(x[0]) < 0.3 and abs(x[1]) < 0.3 and abs(x[2]) < 0.3 and abs(x[3]) < 0.3:
        reasons.append("中心点附近，配方稳健、批次重现性好")
    if x[0] > 0.4:
        reasons.append("乳糖偏高，利于碳源供给和生物量积累")
    if x[2] < 0 and x[2] > -0.5:
        reasons.append("磷酸盐适中（非极端高），避免抑制 μmax")
    if abs(x[3]) < 0.5:
        reasons.append("半胱氨酸接近中心水平，氧化还原平衡良好")

    line(f"**方案{rank+1}**（实验{exp_no}）：{'；'.join(reasons)}。")
    line()

line("### 核心发现")
line()
line("- **磷酸二氢钾（x3）是平衡关键**：高 OD600 需要高 x3，高 μmax 需要低 x3。"
     "平衡方案多在 x3 ≈ −0.2 ~ +0.5 区间（磷酸盐 18-25 g/L），"
     "既保留了足够的磷酸盐支持生物量，又避免过量抑制生长速率。")
line("- **中心点及附近配方表现突出**：实验 52-54（中心点重复）OD600 1.39-1.47、"
     "μmax 0.25-0.29，双指标均稳定在中上水平，是天然的\"平衡配方\"。")
line("- **极端边界配方双指标均差**：低碳源+高磷（验证7-21）OD600<1.20 且 μmax<0.25；"
     "高半胱氨酸（验证16/21）OD600 和 μmax 均偏低。")
line()
line("> ⚠️ **注意**：μmax 测量受噪声影响大（中心点批内标准差 ≈0.02），"
     "以上 μmax 实测值在不同批次间可能有约 ±0.02 的波动。"
     "建议将中心点作为每批实验的质控对照。")
line()

# ---- 6. OD600 模型优化方案 ----
header("6. OD600 模型优化方案（10组）")

line("以下方案基于合并 108 组数据的 RSM 模型，以 OD600 最大化为目标优化得到。"
     "所有方案均位于已通过验证实验证实的高产区。与第5节的\"平衡方案\"不同，"
     "本节方案**不刻意兼顾 μmax**，纯粹追求 OD600 最大化。")
line()
line(f"### 方案概览")
line()

line("| 方案 | 乳糖(g/L) | 马铃薯浸粉(g/L) | KH₂PO₄(g/L) | 半胱氨酸(g/L) | x1 | x2 | x3 | x4 | 预测OD600 |")
line("|------|-----------|-----------------|-------------|---------------|---|---|---|---|-----------|")

for _, row in schemes.iterrows():
    line(f"| {int(row['方案编号'])} "
         f"| {row['乳糖']:.1f} "
         f"| {row['马铃薯浸粉']:.1f} "
         f"| {row['磷酸二氢钾']:.1f} "
         f"| {row['半胱氨酸']:.1f} "
         f"| {row['x1']:+.2f} "
         f"| {row['x2']:+.2f} "
         f"| {row['x3']:+.2f} "
         f"| {row['x4']:+.2f} "
         f"| {row['OD600_RSM']:.4f} |")
line()

line("### 方案特征分析")
line()
line("全部 10 组方案具有高度一致的因子方向：")
line()
line("- **x1（乳糖）**: −0.14 ~ +1.00，**中高乳糖**（19-25 g/L）。乳糖是碳源和能量底物，"
     "在实验范围内升高有利于提高菌体生物量。")
line("- **x2（马铃薯浸粉）**: −1.00 ~ −0.65，**低水平有机氮源**（20-27 g/L）。"
     "过高的有机氮源因培养基黏度上升导致溶氧下降，或因碳氮比失衡抑制菌体增殖。")
line("- **x3（磷酸二氢钾）**: +0.43 ~ +1.00，**中高水平磷酸盐**（24-30 g/L）。"
     "磷酸盐是能量代谢和核酸合成的关键底物，适量高磷酸盐促进生长。"
     "此方向与验证实验中实测最高 OD600 的实验条件（x3≈+0.5~+1.0）完全一致。")
line("- **x4（半胱氨酸）**: −0.51 ~ +0.64，**中低半胱氨酸**（2.0-4.3 g/L）。"
     "半胱氨酸作为还原剂，过量可能改变氧化还原电位甚至产生毒性。")
line()

line("### 与已证实的实验对比")
line()
line("| 对比项 | 本报告最优（方案1） | 验证实验最高OD600（验证6） |")
line("|--------|---------------------|---------------------------|")
line("| 乳糖 | 22.4 g/L (x1=+0.47) | 20.1 g/L (x1=+0.02) |")
line("| 马铃薯浸粉 | 20.0 g/L (x2=−1.00) | 27.0 g/L (x2=−0.65) |")
line("| KH₂PO₄ | 27.9 g/L (x3=+0.79) | 30.0 g/L (x3=+1.00) |")
line("| 半胱氨酸 | 2.5 g/L (x4=−0.24) | 2.5 g/L (x4=−0.26) |")
line("| 预测 OD600 | 1.551 | 1.463 |")
line("| 实测 OD600 | —（待验证） | **1.535** |")
line()

line("方案1 在保留已验证配方核心特征（高磷酸盐、低有机氮源、低半胱氨酸）的同时，"
     "根据合并 108 组模型将乳糖提高至 22.4 g/L、马铃薯浸粉降至 20.0 g/L，预测 OD600 达 1.551。"
     "该预测值略高于当前最高实测值（1.535），但差异仅 1%，在模型预测误差范围内（MAPE≈6%），属于合理推演。")
line()

# ---- 7. 风险提示 ----
header("7. 风险提示与注意事项")

line("1. **OD600 预测精度**：合并 RSM 模型 MAPE≈6%，推荐方案的实际 OD600 可能有 ±10-15% 偏差。"
     "建议将方案1-3 作为优先验证对象，实测后更新模型。")
line()
line("2. **μmax 不可优化**：μmax 模型 R² 仅 0.49，无法指导优化。本报告推荐方案**不保证 μmax**，"
     "μmax 应在测量系统改进后单独优化。")
line()
line("3. **不依赖 ML 模型**：三种机器学习模型在 54 组训练数据上严重过拟合，外部验证 R² 为负。"
     "即使在 108 组合并数据上 CV-R² 有所改善，其边界外推预测仍不可信。**优化决策 100% 依赖 RSM**。")
line()
line("4. **搜索域限制**：所有方案均在编码空间 [-1, +1] 范围内（插值），未超出原始实验设计域。"
     "如需进一步扩大搜索，应补充轴向实验后再更新模型。")
line()
line("5. **中心点对照**：每批验证实验应包含中心点配方（乳糖 20, 马铃薯 40, KH₂PO₄ 20, 半胱氨酸 3 g/L），"
     "用于校正批次间误差。")
line()

# ---- 8. 后续建议 ----
header("8. 后续工作建议")

line("### 8.1 OD600 精密化（优先级：最高）")
line()
line("- 对方案 1-5 进行摇瓶验证，实测 OD600 和 μmax。")
line("- 在已证实的高产区（乳糖 20-25 g/L，马铃薯 20-27 g/L，KH₂PO₄ 24-30 g/L，半胱氨酸 2-4 g/L）"
     "做更密集的响应面设计（5-10点），精确定位最优工艺。")
line("- 对候选最优配方进行至少 3 批次独立重复，确认产量稳定性和批次重现性。")
line()

line("### 8.2 μmax 测量系统改进（优先级：中）")
line()
line("- 对接种、培养、OD读数整个测量链路进行重复性与再现性（GR&R）研究。")
line("- 重点检查：接种量标准化（菌悬液OD校准）、摇床间/瓶间差异、生长曲线前期读取密度。")
line("- 若改进后 μmax 变异系数降至 <5%，则重新设计以 μmax 为目标的优化实验；"
     "若变异仍无法控制，则建议将 μmax 作为辅助指标，主要目标以 OD600 和效价为主。")
line()

line("### 8.3 代谢通路分析")
line()
line("- 对推荐方案 1-3 和中心点对照进行代谢组学检测，理解高产区配方的生物学机制。")
line("- 若代谢分析发现某因子是关键调控节点，可针对性补充实验。")
line()

line("### 8.4 停止事项")
line()
line("- **停止在当前数据上对 ML 模型的进一步调参或尝试**。54 组数据不足、特征维度过高是结构性限制，"
     "增加正则化参数调整不会改变过拟合本质。")
line()

# ---- 9. 附件 ----
header("9. 附件说明")
line("- `merged_analysis/merged_data.csv`：合并后的 108 组数据（54原始 + 54验证）")
line("- `merged_analysis/selected_schemes.csv`：10 组 OD600 优化方案（含编码值与预测值）")
line("- `merged_analysis/figures/pareto_frontier.png`：Pareto 前沿可视化")
line("- `merged_analysis/实验方案设计.xlsx`：实验方案设计表（含实际浓度，可直接用于实验）")
line()

with open("merged_analysis/分析报告.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))
print("报告已生成: merged_analysis/分析报告.md")

# ============================================================================
# 生成 Excel 实验方案设计
# ============================================================================

wb = Workbook()

# Sheet 1: 推荐实验方案
ws1 = wb.active
ws1.title = "OD600优化方案"

headers1 = [
    "方案编号", "乳糖(g/L)", "马铃薯浸粉(g/L)", "磷酸二氢钾(g/L)", "半胱氨酸(g/L)",
    "x1(编码)", "x2(编码)", "x3(编码)", "x4(编码)",
    "OD600预测(RSM)", "备注"
]
ws1.append(headers1)

for _, row in schemes.iterrows():
    ws1.append([
        int(row["方案编号"]),
        round(row["乳糖"], 1), round(row["马铃薯浸粉"], 1),
        round(row["磷酸二氢钾"], 1), round(row["半胱氨酸"], 1),
        round(row["x1"], 2), round(row["x2"], 2),
        round(row["x3"], 2), round(row["x4"], 2),
        round(row["OD600_RSM"], 4),
        f"OD600优先优化-方案{int(row['方案编号'])}"
    ])

for cell in ws1[1]:
    cell.font = Font(bold=True)
    cell.fill = PatternFill(start_color="B8CCE4", end_color="B8CCE4", fill_type="solid")
    cell.alignment = Alignment(horizontal="center")

# Sheet 2: 模型性能
ws2 = wb.create_sheet(title="模型性能")
ws2.append(["目标", "模型", "R²", "Adj R²", "MAPE(%)", "验证R²", "验证MAPE(%)", "结论"])
perf_data = [
    ["OD600", "RSM (54组训练)", 0.811, 0.743, 4.96, 0.38, 10.31, "✅ 唯一可靠"],
    ["OD600", "RSM (108组合并)", 0.785, 0.753, 5.83, "—", "—", "✅ 更稳健"],
    ["OD600", "Ridge (54组训练)", 0.809, 0.741, 5.04, -4.14, 30.79, "❌ 严重过拟合"],
    ["OD600", "Lasso (54组训练)", 0.810, 0.741, 5.04, -4.20, 30.84, "❌ 严重过拟合"],
    ["OD600", "ElasticNet (54组训练)", 0.809, 0.740, 5.06, -4.12, 30.68, "❌ 严重过拟合"],
    ["μmax", "RSM (54组训练)", 0.560, 0.402, 8.03, 0.35, 10.95, "⚠️ 不可靠"],
    ["μmax", "RSM (108组合并)", 0.492, 0.415, 9.12, "—", "—", "⚠️ 仍不可靠"],
    ["μmax", "ML (所有)", "<0.50", "<0.40", ">9", "0.31-0.35", "~11", "❌ 完全失败"],
]
for row_data in perf_data:
    ws2.append(row_data)

for cell in ws2[1]:
    cell.font = Font(bold=True)
    cell.fill = PatternFill(start_color="C4D79B", end_color="C4D79B", fill_type="solid")
    cell.alignment = Alignment(horizontal="center")

# Sheet 3: 数据说明
ws3 = wb.create_sheet(title="数据说明")
ws3.append(["项目", "内容"])
ws3.append(["原始数据", f"{n_orig} 组（CCF+BBD）"])
ws3.append(["验证数据", f"{n_val} 组（验证实验+补充实验）"])
ws3.append(["合并后总数", f"{len(merged)} 组"])
ws3.append(["推荐模型", "RSM (OLS 全二阶多项式)"])
ws3.append(["优化目标", "OD600 单目标最大化"])
ws3.append(["优化方法", "5000 随机起点 + L-BFGS-B"])
ws3.append(["搜索域", "编码空间 [-1, 1]⁴"])
ws3.append(["推荐方案数", f"{len(schemes)} 组"])
ws3.append(["关键方向", "中高乳糖 + 低有机氮源 + 高磷酸盐 + 中低半胱氨酸"])
ws3.append(["已弃用模型", "Ridge / Lasso / ElasticNet（验证失败，严重过拟合）"])

for cell in ws3[1]:
    cell.font = Font(bold=True)
    cell.fill = PatternFill(start_color="F2DCDB", end_color="F2DCDB", fill_type="solid")

# 调整列宽
for ws in [ws1, ws2, ws3]:
    for col in ws.columns:
        max_length = 0
        column = col[0].column_letter
        for cell in col:
            try:
                max_length = max(max_length, len(str(cell.value)))
            except Exception:
                pass
        ws.column_dimensions[column].width = min(max_length + 3, 35)

wb.save("merged_analysis/实验方案设计.xlsx")
print("Excel已生成: merged_analysis/实验方案设计.xlsx")
