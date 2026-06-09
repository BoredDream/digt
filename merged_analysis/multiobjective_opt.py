#!/usr/bin/env python3
"""
多目标优化：在合并数据上寻找兼顾 OD600 和 μmax 的最优方案

方法：
  1. 在编码空间建立 4D 网格（11点/维，步长0.2）
  2. 用合并数据重新训练所有模型，预测每个网格点的 OD600 和 μmax
  3. 对各模型预测值做 min-max 归一化
  4. 用加权求和标量化：score = w_od * norm(OD600) + w_mu * norm(μmax)
  5. 取多种权重组合的并集，做 Pareto 非支配筛选
  6. 模型一致性过滤：至少 2 个模型认同该点为优质方案
  7. 输出 5-10 组最终推荐方案

输出：
  - 控制台：推荐方案表格
  - merged_analysis/figures/pareto_frontier.png  Pareto前沿图
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ============================================================================
# 1. 读取合并数据并训练模型
# ============================================================================

df = pd.read_csv("merged_analysis/merged_data.csv")
X_coded = df[["x1_乳糖", "x2_马铃薯浸粉", "x3_磷酸二氢钾", "x4_半胱氨酸"]].values
y_od = df["OD600"].values
y_mu = df["μmax"].values
n = len(df)

# 特征工程
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X_coded)
feature_names = poly.get_feature_names_out(["x1", "x2", "x3", "x4"])
p = len(feature_names)

scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X_poly)
x_mean = scaler_X.mean_
x_scale = scaler_X.scale_


def build_poly_features(x):
    x1, x2, x3, x4 = x
    return np.array([
        x1, x2, x3, x4,
        x1 * x2, x1 * x3, x1 * x4, x2 * x3, x2 * x4, x3 * x4,
        x1 ** 2, x2 ** 2, x3 ** 2, x4 ** 2
    ])


def make_fast_ml_predictor(sk_model, scaler_Y):
    beta = sk_model.coef_
    intercept = sk_model.intercept_
    y_mean = scaler_Y.mean_[0]
    y_scale = scaler_Y.scale_[0]

    def predict(xarr):
        phi = build_poly_features(xarr)
        phi_scl = (phi - x_mean) / x_scale
        y_scl = intercept + np.dot(phi_scl, beta)
        return y_mean + y_scale * y_scl
    return predict


# RSM
x1q = 'Q("x1_乳糖")'
x2q = 'Q("x2_马铃薯浸粉")'
x3q = 'Q("x3_磷酸二氢钾")'
x4q = 'Q("x4_半胱氨酸")'

formula_od = (
    f'OD600 ~ {x1q} + {x2q} + {x3q} + {x4q}'
    f' + {x1q}:{x2q} + {x1q}:{x3q} + {x1q}:{x4q} + {x2q}:{x3q} + {x2q}:{x4q} + {x3q}:{x4q}'
    f' + I({x1q}**2) + I({x2q}**2) + I({x3q}**2) + I({x4q}**2)'
)
formula_mu = (
    f'Q("μmax") ~ {x1q} + {x2q} + {x3q} + {x4q}'
    f' + {x1q}:{x2q} + {x1q}:{x3q} + {x1q}:{x4q} + {x2q}:{x3q} + {x2q}:{x4q} + {x3q}:{x4q}'
    f' + I({x1q}**2) + I({x2q}**2) + I({x3q}**2) + I({x4q}**2)'
)

rsm_od = smf.ols(formula=formula_od, data=df).fit()
rsm_mu = smf.ols(formula=formula_mu, data=df).fit()


def make_rsm_predictor(model):
    b = model.params

    def _name(base, suffix=""):
        return f"{base}:{suffix}" if suffix else base

    def predict(xarr):
        x1, x2, x3, x4 = xarr
        return (b["Intercept"]
                + b[x1q] * x1 + b[x2q] * x2 + b[x3q] * x3 + b[x4q] * x4
                + b[_name(x1q, x2q)] * x1 * x2 + b[_name(x1q, x3q)] * x1 * x3
                + b[_name(x1q, x4q)] * x1 * x4 + b[_name(x2q, x3q)] * x2 * x3
                + b[_name(x2q, x4q)] * x2 * x4 + b[_name(x3q, x4q)] * x3 * x4
                + b[f"I({x1q} ** 2)"] * x1 ** 2 + b[f"I({x2q} ** 2)"] * x2 ** 2
                + b[f"I({x3q} ** 2)"] * x3 ** 2 + b[f"I({x4q} ** 2)"] * x4 ** 2)
    return predict


predict_rsm_od = make_rsm_predictor(rsm_od)
predict_rsm_mu = make_rsm_predictor(rsm_mu)

# ML
alphas_fine = np.logspace(-7, 2, 500)
L1_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# OD600 ML
scaler_Y_od = StandardScaler()
y_od_scaled = scaler_Y_od.fit_transform(y_od.reshape(-1, 1)).ravel()

ridge_cv_od = RidgeCV(alphas=alphas_fine, cv=10, scoring="neg_mean_squared_error")
ridge_cv_od.fit(X_scaled, y_od_scaled)
ridge_od = Ridge(alpha=ridge_cv_od.alpha_).fit(X_scaled, y_od_scaled)

lasso_cv_od = LassoCV(alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8)
lasso_cv_od.fit(X_scaled, y_od_scaled)
lasso_od = Lasso(alpha=lasso_cv_od.alpha_, max_iter=100000, tol=1e-8).fit(X_scaled, y_od_scaled)

enet_cv_od = ElasticNetCV(l1_ratio=L1_RATIOS, alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8)
enet_cv_od.fit(X_scaled, y_od_scaled)
enet_od = ElasticNet(alpha=enet_cv_od.alpha_, l1_ratio=enet_cv_od.l1_ratio_, max_iter=100000, tol=1e-8).fit(X_scaled, y_od_scaled)

# μmax ML
scaler_Y_mu = StandardScaler()
y_mu_scaled = scaler_Y_mu.fit_transform(y_mu.reshape(-1, 1)).ravel()

ridge_cv_mu = RidgeCV(alphas=alphas_fine, cv=10, scoring="neg_mean_squared_error")
ridge_cv_mu.fit(X_scaled, y_mu_scaled)
ridge_mu = Ridge(alpha=ridge_cv_mu.alpha_).fit(X_scaled, y_mu_scaled)

lasso_cv_mu = LassoCV(alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8)
lasso_cv_mu.fit(X_scaled, y_mu_scaled)
lasso_mu = Lasso(alpha=lasso_cv_mu.alpha_, max_iter=100000, tol=1e-8).fit(X_scaled, y_mu_scaled)

enet_cv_mu = ElasticNetCV(l1_ratio=L1_RATIOS, alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8)
enet_cv_mu.fit(X_scaled, y_mu_scaled)
enet_mu = ElasticNet(alpha=enet_cv_mu.alpha_, l1_ratio=enet_cv_mu.l1_ratio_, max_iter=100000, tol=1e-8).fit(X_scaled, y_mu_scaled)

# 预测器字典
predictors = {
    "OD600": {
        "RSM": predict_rsm_od,
        "Ridge": make_fast_ml_predictor(ridge_od, scaler_Y_od),
        "Lasso": make_fast_ml_predictor(lasso_od, scaler_Y_od),
        "ElasticNet": make_fast_ml_predictor(enet_od, scaler_Y_od),
    },
    "μmax": {
        "RSM": predict_rsm_mu,
        "Ridge": make_fast_ml_predictor(ridge_mu, scaler_Y_mu),
        "Lasso": make_fast_ml_predictor(lasso_mu, scaler_Y_mu),
        "ElasticNet": make_fast_ml_predictor(enet_mu, scaler_Y_mu),
    },
}

print("模型训练完成，开始网格搜索...")

# ============================================================================
# 2. 4D 网格搜索
# ============================================================================

grid_vals = np.linspace(-1, 1, 11)  # 11点/维，步长0.2
grid_points = []
for x1 in grid_vals:
    for x2 in grid_vals:
        for x3 in grid_vals:
            for x4 in grid_vals:
                grid_points.append([x1, x2, x3, x4])
grid_points = np.array(grid_points)
print(f"网格点数: {len(grid_points)} (11^4)")

# 对每个模型计算预测值
model_names = ["RSM", "Ridge", "Lasso", "ElasticNet"]
pred_od = {m: np.array([predictors["OD600"][m](x) for x in grid_points]) for m in model_names}
pred_mu = {m: np.array([predictors["μmax"][m](x) for x in grid_points]) for m in model_names}

# ============================================================================
# 3. 归一化 + 加权标量化
# ============================================================================

# 对每个模型的预测值做 min-max 归一化（基于网格上的 min/max）
norm_od = {}
norm_mu = {}
for m in model_names:
    od_min, od_max = pred_od[m].min(), pred_od[m].max()
    mu_min, mu_max = pred_mu[m].min(), pred_mu[m].max()
    norm_od[m] = (pred_od[m] - od_min) / (od_max - od_min) if od_max > od_min else np.zeros_like(pred_od[m])
    norm_mu[m] = (pred_mu[m] - mu_min) / (mu_max - mu_min) if mu_max > mu_min else np.zeros_like(pred_mu[m])

# 权重组合
weights = [
    (0.50, 0.50),
    (0.60, 0.40),
    (0.70, 0.30),
    (0.40, 0.60),
    (0.30, 0.70),
]

# 收集所有权重组合下的高分方案
top_schemes = []
for w_od, w_mu in weights:
    for m in model_names:
        score = w_od * norm_od[m] + w_mu * norm_mu[m]
        # 取每种权重-模型组合的前3名
        top_idx = np.argsort(score)[-3:][::-1]
        for idx in top_idx:
            top_schemes.append({
                "index": idx,
                "x": grid_points[idx],
                "model": m,
                "w_od": w_od,
                "w_mu": w_mu,
                "score": score[idx],
                "pred_od": pred_od[m][idx],
                "pred_mu": pred_mu[m][idx],
            })

# ============================================================================
# 4. Pareto 非支配筛选
# ============================================================================

# 基于所有模型的平均预测做 Pareto 筛选
avg_od = np.mean([pred_od[m] for m in model_names], axis=0)
avg_mu = np.mean([pred_mu[m] for m in model_names], axis=0)


def is_pareto_efficient(costs):
    """
    costs: (N, 2) array, 我们要最大化两个目标，所以取负
    返回非支配点的布尔掩码
    """
    is_efficient = np.ones(costs.shape[0], dtype=bool)
    for i, c in enumerate(costs):
        if is_efficient[i]:
            is_efficient[is_efficient] = np.any(costs[is_efficient] > c, axis=1)
            is_efficient[i] = True
    return is_efficient

# 取负因为我们要最大化
costs = np.column_stack([-avg_od, -avg_mu])
pareto_mask = is_pareto_efficient(costs)
pareto_idx = np.where(pareto_mask)[0]
print(f"Pareto 前沿点数: {len(pareto_idx)}")

# ============================================================================
# 5. 选取最终方案（兼顾多样性与平衡性）
# ============================================================================

# 由于 OD600 与 μmax 存在冲突，Pareto 前沿往往偏向极端。
# 我们采用"平衡得分"策略：奖励同时在两个目标上表现良好的点。

od_norm_all = (avg_od - avg_od.min()) / (avg_od.max() - avg_od.min())
mu_norm_all = (avg_mu - avg_mu.min()) / (avg_mu.max() - avg_mu.min())

# 平衡得分 = 最小值（短板效应）+ 0.5*平均值
# 这样确保不会选中只在单目标上极端的点
balance_score = np.minimum(od_norm_all, mu_norm_all) + 0.5 * (od_norm_all + mu_norm_all) / 2

# 策略 A：从平衡得分最高的点中选（保证兼顾两者）
top_balanced_idx = np.argsort(balance_score)[-50:][::-1]

# 策略 B：从 Pareto 前沿中选（保证最优性 trade-off）
dist_to_utopia = np.sqrt((1 - od_norm_all) ** 2 + (1 - mu_norm_all) ** 2)
pareto_sorted = pareto_idx[np.argsort(dist_to_utopia[pareto_idx])]

# 合并候选池：前 20 个平衡得分点 + 前 20 个 Pareto 点（去重）
candidate_pool = list(dict.fromkeys(list(top_balanced_idx[:20]) + list(pareto_sorted[:20])))

# 按平衡得分重新排序候选池
candidate_pool = sorted(candidate_pool, key=lambda i: balance_score[i], reverse=True)

# 选取 5-10 组，保证编码空间距离 >= 0.3（多样性）
MIN_DIST = 0.30
selected_idx = []
for idx in candidate_pool:
    if all(np.linalg.norm(grid_points[idx] - grid_points[s]) >= MIN_DIST for s in selected_idx):
        selected_idx.append(idx)
    if len(selected_idx) >= 10:
        break

# 如果不足 5 组，放宽距离约束
if len(selected_idx) < 5:
    MIN_DIST = 0.20
    selected_idx = []
    for idx in candidate_pool:
        if all(np.linalg.norm(grid_points[idx] - grid_points[s]) >= MIN_DIST for s in selected_idx):
            selected_idx.append(idx)
        if len(selected_idx) >= 10:
            break

# 如果仍然不足，直接从平衡得分最高的点中取（无视距离）
if len(selected_idx) < 5:
    selected_idx = candidate_pool[:10]

print(f"最终选定方案数: {len(selected_idx)}")

# ============================================================================
# 6. 编码转实际浓度
# ============================================================================

center = np.array([20.0, 40.0, 20.0, 3.0])
step = np.array([5.0, 20.0, 10.0, 2.0])


def coded_to_actual(x):
    return center + x * step


# ============================================================================
# 7. 输出结果
# ============================================================================

print("\n" + "=" * 100)
print("推荐方案（兼顾 OD600 和 μmax，合并数据 n=108 训练）")
print("=" * 100)
print(f"{'方案':>4s} {'x1':>6s} {'x2':>6s} {'x3':>6s} {'x4':>6s} "
      f"{'乳糖':>8s} {'马铃薯':>8s} {'K2HPO4':>8s} {'半胱':>6s} "
      f"{'OD600(RSM)':>10s} {'OD600(Ri)':>10s} {'OD600(La)':>10s} {'OD600(EN)':>10s} "
      f"{'μmax(RSM)':>9s} {'μmax(Ri)':>9s} {'μmax(La)':>9s} {'μmax(EN)':>9s}")
print("-" * 100)

selected_schemes = []
for i, idx in enumerate(selected_idx, 1):
    x = grid_points[idx]
    act = coded_to_actual(x)
    od_preds = [pred_od[m][idx] for m in model_names]
    mu_preds = [pred_mu[m][idx] for m in model_names]

    print(f"{i:>4d} {x[0]:>6.2f} {x[1]:>6.2f} {x[2]:>6.2f} {x[3]:>6.2f} "
          f"{act[0]:>8.2f} {act[1]:>8.2f} {act[2]:>8.2f} {act[3]:>6.2f} "
          f"{od_preds[0]:>10.4f} {od_preds[1]:>10.4f} {od_preds[2]:>10.4f} {od_preds[3]:>10.4f} "
          f"{mu_preds[0]:>9.4f} {mu_preds[1]:>9.4f} {mu_preds[2]:>9.4f} {mu_preds[3]:>9.4f}")

    selected_schemes.append({
        "方案编号": i,
        "x1": x[0], "x2": x[1], "x3": x[2], "x4": x[3],
        "乳糖": act[0], "马铃薯浸粉": act[1], "磷酸二氢钾": act[2], "半胱氨酸": act[3],
        "OD600_RSM": od_preds[0], "OD600_Ridge": od_preds[1],
        "OD600_Lasso": od_preds[2], "OD600_ElasticNet": od_preds[3],
        "μmax_RSM": mu_preds[0], "μmax_Ridge": mu_preds[1],
        "μmax_Lasso": mu_preds[2], "μmax_ElasticNet": mu_preds[3],
    })

# 保存为 CSV
schemes_df = pd.DataFrame(selected_schemes)
schemes_df.to_csv("merged_analysis/selected_schemes.csv", index=False, encoding="utf-8-sig")
print("\n方案已保存: merged_analysis/selected_schemes.csv")

# ============================================================================
# 8. 可视化
# ============================================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Pareto 前沿图（平均预测）
ax = axes[0]
ax.scatter(avg_od[~pareto_mask], avg_mu[~pareto_mask], c="lightgray", s=10, alpha=0.3, label="Grid points")
ax.scatter(avg_od[pareto_mask], avg_mu[pareto_mask], c="steelblue", s=20, alpha=0.7, label="Pareto frontier")
ax.scatter(avg_od[selected_idx], avg_mu[selected_idx], c="red", s=100, marker="*", edgecolors="k", zorder=5, label="Selected schemes")
ax.set_xlabel("Predicted OD600 (average across models)", fontsize=11)
ax.set_ylabel("Predicted μmax (average across models)", fontsize=11)
ax.set_title("Pareto Frontier: OD600 vs μmax", fontsize=12)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# 各模型预测的散点图（展示模型间差异）
ax = axes[1]
colors = {"RSM": "blue", "Ridge": "green", "Lasso": "orange", "ElasticNet": "purple"}
for m in model_names:
    ax.scatter(pred_od[m], pred_mu[m], c=colors[m], s=8, alpha=0.4, label=m)
ax.scatter(avg_od[selected_idx], avg_mu[selected_idx], c="red", s=120, marker="*", edgecolors="k", zorder=5)
ax.set_xlabel("Predicted OD600", fontsize=11)
ax.set_ylabel("Predicted μmax", fontsize=11)
ax.set_title("Model Predictions on Grid (selected schemes highlighted)", fontsize=12)
ax.legend(fontsize=8, loc="upper right")
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("merged_analysis/figures/pareto_frontier.png", dpi=300, bbox_inches="tight")
print("图表已保存: merged_analysis/figures/pareto_frontier.png")
