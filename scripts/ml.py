#!/usr/bin/env python3
"""
Ridge、Lasso、Elastic Net 回归分析（按论文方法）

参考：Huijuan Zhang et al. (2025). Critical Reviews in Food Science and Nutrition.
      DOI: 10.1080/10408398.2025.2577224

改进点（相对初版）：
  1. 全量数据训练+评估，CV 仅用于 λ 选择（论文 cv.glmnet 思路）
  2. ElasticNet 搜索最优 l1_ratio（论文搜索 0 ≤ α ≤ 1）
  3. X 和 Y 同步标准化（对齐 R glmnet 默认行为）
  4. 新增 Adjusted R²（CLAUDE.md 要求）
  5. 新增 VIF 多重共线性分析（CLAUDE.md 要求）
  6. 输出 10 折 CV-R² 作为泛化能力估计

用法：python ml.py <csv文件路径>
示例：python ml.py expdata_cleaned.csv

CSV 列名: 实验号, x1_乳糖, x2_马铃薯浸粉, x3_磷酸二氢钾, x4_半胱氨酸, μmax, OD600
"""

import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso, ElasticNet, RidgeCV, LassoCV, ElasticNetCV
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ============================================================================
# 读取数据
# ============================================================================

if len(sys.argv) != 2:
    print("用法: python ml.py <数据文件.csv>")
    print("示例: python ml.py expdata_cleaned.csv")
    sys.exit(1)

CSV_PATH = sys.argv[1]
print(f"正在分析文件: {CSV_PATH}\n")

data = pd.read_csv(CSV_PATH)
n = len(data)
print(f"成功读取，共 {n} 条数据（全量用于训练与评估）")

X_coded = data[["x1_乳糖", "x2_马铃薯浸粉", "x3_磷酸二氢钾", "x4_半胱氨酸"]].values
y_od    = data["OD600"].values
y_mu    = data["μmax"].values

print("\n数据概览：")
print(data[["x1_乳糖", "x2_马铃薯浸粉", "x3_磷酸二氢钾", "x4_半胱氨酸", "OD600", "μmax"]].describe().round(4))

# ============================================================================
# 特征工程（全量 fit）
# ============================================================================
# ŷ = β₀ + Σβⱼxⱼ + Σβⱼⱼxⱼ² + Σβⱼₗxⱼxₗ  （论文公式 6）
# 4 线性 + 4 二次 + 6 交互 = 14 个特征

poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X_coded)
feature_names = poly.get_feature_names_out(["x1", "x2", "x3", "x4"])
p = len(feature_names)

print(f"\n多项式特征（{p} 个）: {list(feature_names)}")
print(f"n/p 比: {n}/{p} = {n/p:.2f}\n")

# X 标准化（论文 StandardScaler，glmnet 默认对 X 标准化）
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X_poly)

# ============================================================================
# VIF 多重共线性分析（CLAUDE.md 要求）
# ============================================================================

def calc_vif(X_arr, names):
    vif_data = []
    for i in range(X_arr.shape[1]):
        vif = variance_inflation_factor(X_arr, i)
        vif_data.append({"特征": names[i], "VIF": round(vif, 2)})
    return pd.DataFrame(vif_data)

print("=" * 50)
print("VIF 多重共线性分析（基于标准化多项式特征）")
print("=" * 50)
vif_df = calc_vif(X_scaled, list(feature_names))
for _, row in vif_df.iterrows():
    flag = "  ⚠ 高共线性" if row["VIF"] > 10 else ""
    print(f"  {row['特征']:15s}  VIF = {row['VIF']:7.2f}{flag}")

# ============================================================================
# 评价指标（论文公式 7-10 + Adjusted R²）
# ============================================================================

def calc_metrics(y_true, y_pred, n_samples, n_features):
    mse     = mean_squared_error(y_true, y_pred)
    rmse    = np.sqrt(mse)
    mae     = mean_absolute_error(y_true, y_pred)
    mape    = mean_absolute_percentage_error(y_true, y_pred) * 100
    r2      = r2_score(y_true, y_pred)
    adj_r2  = 1 - (1 - r2) * (n_samples - 1) / (n_samples - n_features - 1)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "MAPE": mape, "R²": r2, "Adj R²": adj_r2}

# ============================================================================
# 模型训练
# ============================================================================

alphas_fine = np.logspace(-7, 2, 500)
L1_RATIOS   = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # 论文搜索 0≤α≤1
cv10        = KFold(n_splits=10, shuffle=True, random_state=42)

results      = []
models_store = {}

targets = {"OD600": y_od, "μmax": y_mu}

for target_name, y_raw in targets.items():

    print("\n" + "=" * 70)
    print(f"目标变量: {target_name}")
    print("=" * 70)

    # Y 标准化（对齐 glmnet 默认行为，三个模型统一处理）
    scaler_Y  = StandardScaler()
    y_scaled  = scaler_Y.fit_transform(y_raw.reshape(-1, 1)).ravel()

    models_store[target_name] = {}

    # ── Ridge (L2) ────────────────────────────────────────────────────────────
    ridge_cv = RidgeCV(alphas=alphas_fine, cv=10, scoring="neg_mean_squared_error")
    ridge_cv.fit(X_scaled, y_scaled)
    ridge_model = Ridge(alpha=ridge_cv.alpha_).fit(X_scaled, y_scaled)

    y_pred_raw = scaler_Y.inverse_transform(
        ridge_model.predict(X_scaled).reshape(-1, 1)).ravel()
    cv_r2_ridge = cross_val_score(
        Ridge(alpha=ridge_cv.alpha_), X_scaled, y_scaled,
        cv=cv10, scoring="r2").mean()

    m = calc_metrics(y_raw, y_pred_raw, n, p)
    m.update({"模型": "Ridge", "目标": target_name,
              "λ": ridge_cv.alpha_, "l1_ratio": "—", "CV-R²": cv_r2_ridge})
    results.append(m)
    models_store[target_name]["Ridge"] = (ridge_model, scaler_Y)
    print(f"  Ridge       λ={ridge_cv.alpha_:.6f}  "
          f"R²={m['R²']:.4f}  Adj R²={m['Adj R²']:.4f}  "
          f"MAPE={m['MAPE']:.2f}%  CV-R²={cv_r2_ridge:.4f}")

    # ── Lasso (L1) ────────────────────────────────────────────────────────────
    lasso_cv = LassoCV(alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8)
    lasso_cv.fit(X_scaled, y_scaled)
    lasso_model = Lasso(alpha=lasso_cv.alpha_, max_iter=100000, tol=1e-8
                        ).fit(X_scaled, y_scaled)
    nonzero = int(np.sum(np.abs(lasso_model.coef_) > 1e-10))

    y_pred_raw = scaler_Y.inverse_transform(
        lasso_model.predict(X_scaled).reshape(-1, 1)).ravel()
    cv_r2_lasso = cross_val_score(
        Lasso(alpha=lasso_cv.alpha_, max_iter=100000, tol=1e-8),
        X_scaled, y_scaled, cv=cv10, scoring="r2").mean()

    m = calc_metrics(y_raw, y_pred_raw, n, p)
    m.update({"模型": "Lasso", "目标": target_name,
              "λ": lasso_cv.alpha_, "l1_ratio": "—", "CV-R²": cv_r2_lasso})
    results.append(m)
    models_store[target_name]["Lasso"] = (lasso_model, scaler_Y)
    print(f"  Lasso       λ={lasso_cv.alpha_:.6f}  "
          f"R²={m['R²']:.4f}  Adj R²={m['Adj R²']:.4f}  "
          f"MAPE={m['MAPE']:.2f}%  CV-R²={cv_r2_lasso:.4f}  非零={nonzero}/{p}")

    # ── Elastic Net (L1+L2, 搜索最优 l1_ratio) ────────────────────────────────
    enet_cv = ElasticNetCV(l1_ratio=L1_RATIOS, alphas=alphas_fine,
                           cv=10, max_iter=100000, tol=1e-8)
    enet_cv.fit(X_scaled, y_scaled)
    enet_model = ElasticNet(alpha=enet_cv.alpha_, l1_ratio=enet_cv.l1_ratio_,
                            max_iter=100000, tol=1e-8).fit(X_scaled, y_scaled)

    y_pred_raw = scaler_Y.inverse_transform(
        enet_model.predict(X_scaled).reshape(-1, 1)).ravel()
    cv_r2_enet = cross_val_score(
        ElasticNet(alpha=enet_cv.alpha_, l1_ratio=enet_cv.l1_ratio_,
                   max_iter=100000, tol=1e-8),
        X_scaled, y_scaled, cv=cv10, scoring="r2").mean()

    m = calc_metrics(y_raw, y_pred_raw, n, p)
    m.update({"模型": "ElasticNet", "目标": target_name,
              "λ": enet_cv.alpha_, "l1_ratio": enet_cv.l1_ratio_, "CV-R²": cv_r2_enet})
    results.append(m)
    models_store[target_name]["ElasticNet"] = (enet_model, scaler_Y)
    print(f"  ElasticNet  λ={enet_cv.alpha_:.6f}  l1_ratio={enet_cv.l1_ratio_}  "
          f"R²={m['R²']:.4f}  Adj R²={m['Adj R²']:.4f}  "
          f"MAPE={m['MAPE']:.2f}%  CV-R²={cv_r2_enet:.4f}")

# ============================================================================
# 结果汇总（对齐论文 Table 1 格式）
# ============================================================================

print("\n\n" + "=" * 110)
print(f"汇总结果（全量 n={n}，CV-R² 为 10 折交叉验证泛化估计）")
print("=" * 110)
print(f"{'模型':12s} {'目标':8s} {'λ':>12s} {'l1_ratio':>10s} "
      f"{'MSE':>8s} {'RMSE':>8s} {'MAE':>8s} {'MAPE':>7s} {'R²':>8s} {'Adj R²':>8s} {'CV-R²':>8s}")
print("-" * 110)
for r in results:
    l1 = f"{r['l1_ratio']:.1f}" if isinstance(r['l1_ratio'], float) else r['l1_ratio']
    print(f"{r['模型']:12s} {r['目标']:8s} {r['λ']:12.6f} {l1:>10s} "
          f"{r['MSE']:8.4f} {r['RMSE']:8.4f} {r['MAE']:8.4f} "
          f"{r['MAPE']:7.2f}% {r['R²']:8.4f} {r['Adj R²']:8.4f} {r['CV-R²']:8.4f}")

# ============================================================================
# 系数对比（OD600）
# ============================================================================

print("\n" + "=" * 70)
print("系数对比（OD600，全量数据拟合）")
print("=" * 70)
print(f"{'特征':15s} {'Ridge':>12s} {'Lasso':>12s} {'ElasticNet':>12s}")
print("-" * 55)
for i, fname in enumerate(feature_names):
    r_coef = models_store["OD600"]["Ridge"][0].coef_[i]
    l_coef = models_store["OD600"]["Lasso"][0].coef_[i]
    e_coef = models_store["OD600"]["ElasticNet"][0].coef_[i]
    tag = "  ← L1剔除" if abs(l_coef) < 1e-10 else ""
    print(f"{fname:15s} {r_coef:12.6f} {l_coef:12.6f} {e_coef:12.6f}{tag}")
print(f"{'截距(scaled)':15s} "
      f"{models_store['OD600']['Ridge'][0].intercept_:12.6f} "
      f"{models_store['OD600']['Lasso'][0].intercept_:12.6f} "
      f"{models_store['OD600']['ElasticNet'][0].intercept_:12.6f}")
