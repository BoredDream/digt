#!/usr/bin/env python3
"""
随机森林(RF)、梯度提升机(GBM)、支持向量回归(SVR) — 全量数据 + 10折CV版本

与 ml_nonlinear.py 的区别：
  - 不做 train/val/test 划分，全量数据（54组）均参与训练
  - 超参数通过 GridSearchCV(cv=10) 选择，对齐 ml.py 中 RidgeCV/LassoCV 的思路
  - 报告 in-sample 指标（MSE/RMSE/MAE/MAPE/R²/Adj R²）+ CV-R²
  - 允许与 RSM 和线性 ML 在同一基准上公平对比

SVR 用 TransformedTargetRegressor 包裹，Y 标准化在每折内完成，避免数据泄露。
Adj R² 分母使用原始输入特征数 p=4（非线性模型不做多项式展开）。

用法：python scripts/ml_nonlinear_cv.py data/data.csv
      python scripts/ml_nonlinear_cv.py data/lit1_data.csv
"""

import sys
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                             r2_score, mean_absolute_percentage_error)

warnings.filterwarnings("ignore")
np.random.seed(42)

# ============================================================================
# 读取数据
# ============================================================================

if len(sys.argv) != 2:
    print("用法: python scripts/ml_nonlinear_cv.py <数据文件.csv>")
    sys.exit(1)

CSV_PATH = sys.argv[1]
print(f"正在分析文件: {CSV_PATH}\n")

data = pd.read_csv(CSV_PATH)
n = len(data)
print(f"成功读取，共 {n} 条数据（全量用于训练与评估，无 train/val/test 划分）")

if "RN" in data.columns:
    X_raw = data[["RN", "RC", "AN", "AC"]].values
    y_od  = data["OD600"].values
    y_mu  = data["Growth_rate"].values
    factor_labels = ["RN", "RC", "AN", "AC"]
    print("列名格式：文献1（RN/RC/AN/AC）")
else:
    X_raw = data[["x1_乳糖", "x2_马铃薯浸粉", "x3_磷酸二氢钾", "x4_半胱氨酸"]].values
    y_od  = data["OD600"].values
    y_mu  = data["μmax"].values
    factor_labels = ["x1", "x2", "x3", "x4"]
    print("列名格式：项目（x1-x4）")

p_raw = X_raw.shape[1]   # 原始特征数（4），用于 Adj R²
print(f"输入特征：{p_raw} 个原始因子 {factor_labels}")
print(f"全量训练样本：{n}  （n/p = {n/p_raw:.1f}）\n")

# ============================================================================
# X 标准化（全量 fit，对齐 ml.py 的全量 StandardScaler）
# ============================================================================

scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X_raw)

# ============================================================================
# 超参数网格（与 ml_nonlinear.py 完全一致，便于结果对比）
# ============================================================================

RF_GRID = {
    "n_estimators":    [100, 200, 500],
    "max_depth":       [None, 2, 3, 5],
    "min_samples_leaf":[1, 3, 5],
    "max_features":    ["sqrt", "log2"],
}

GBM_GRID = {
    "n_estimators":    [100, 200, 300],
    "max_depth":       [2, 3],
    "min_samples_leaf":[1, 3, 5],
    "learning_rate":   [0.05, 0.1, 0.2],
}

SVR_GRID = {
    "kernel":  ["rbf"],
    "C":       [1, 10, 100, 250, 500],
    "gamma":   [0.001, 0.01, 0.1, "scale"],
    "epsilon": [0.001, 0.01, 0.05, 0.1],
}

# SVR 参数需加 'regressor__' 前缀（TransformedTargetRegressor 包裹）
SVR_GRID_WRAPPED = {f"regressor__{k}": v for k, v in SVR_GRID.items()}

# ============================================================================
# 评价指标
# ============================================================================

def calc_metrics(y_true, y_pred, n_samples, n_features):
    mse    = mean_squared_error(y_true, y_pred)
    rmse   = np.sqrt(mse)
    mae    = mean_absolute_error(y_true, y_pred)
    mape   = mean_absolute_percentage_error(y_true, y_pred) * 100
    r2     = r2_score(y_true, y_pred)
    adj_r2 = 1 - (1 - r2) * (n_samples - 1) / (n_samples - n_features - 1)
    return mse, rmse, mae, mape, r2, adj_r2

# ============================================================================
# 主训练循环
# ============================================================================

kf = KFold(n_splits=10, shuffle=True, random_state=42)

model_defs = [
    ("RF",  RandomForestRegressor(random_state=42),  RF_GRID,         False),
    ("GBM", GradientBoostingRegressor(random_state=42), GBM_GRID,     False),
    ("SVR", TransformedTargetRegressor(
                regressor=SVR(), transformer=StandardScaler()),
            SVR_GRID_WRAPPED, True),
]

targets = {"OD600": y_od, "μmax": y_mu}
results = []
saved_models = {}

for target_name, y_raw in targets.items():
    print("\n" + "=" * 70)
    print(f"目标变量: {target_name}")
    print("=" * 70)
    saved_models[target_name] = {}

    for model_name, base_estimator, param_grid, is_svr in model_defs:
        print(f"\n  {model_name} → {target_name}  GridSearchCV(cv=10) 中...")

        gs = GridSearchCV(
            base_estimator, param_grid,
            cv=kf, scoring="neg_mean_squared_error",
            refit=True, n_jobs=-1
        )
        gs.fit(X_scaled, y_raw)
        best_model = gs.best_estimator_

        # 展示超参（SVR 去掉 'regressor__' 前缀）
        best_params = gs.best_params_
        if is_svr:
            best_params = {k.replace("regressor__", ""): v
                           for k, v in best_params.items()}

        # In-sample 预测（TransformedTargetRegressor 自动逆变换 Y）
        y_pred = best_model.predict(X_scaled)
        mse, rmse, mae, mape, r2, adj_r2 = calc_metrics(y_raw, y_pred, n, p_raw)

        # CV-R²（泛化估计，对齐 ml.py 的 cross_val_score）
        cv_r2 = cross_val_score(best_model, X_scaled, y_raw,
                                cv=kf, scoring="r2").mean()

        print(f"  最优参数: {best_params}")
        print(f"  {'指标':8s}  {'MSE':>8s}  {'RMSE':>8s}  {'MAE':>8s}  "
              f"{'MAPE':>7s}  {'R²':>8s}  {'Adj R²':>8s}  {'CV-R²':>8s}")
        print(f"  {'In-sample':8s}  {mse:8.4f}  {rmse:8.4f}  {mae:8.4f}  "
              f"{mape:7.2f}%  {r2:8.4f}  {adj_r2:8.4f}  {cv_r2:8.4f}")

        results.append({
            "模型": model_name, "目标": target_name,
            "最优参数": str(best_params),
            "MSE": mse, "RMSE": rmse, "MAE": mae,
            "MAPE": mape, "R²": r2, "Adj R²": adj_r2, "CV-R²": cv_r2,
        })
        saved_models[target_name][model_name] = {
            "model": best_model,
            "scaler_X": scaler_X,
            "best_params": best_params,
        }

# ============================================================================
# 汇总结果
# ============================================================================

print("\n\n" + "=" * 110)
print(f"汇总结果（全量 n={n}，CV-R² 为 10 折交叉验证泛化估计，Adj R² 基于 p={p_raw} 原始特征）")
print("=" * 110)
print(f"{'模型':>5} {'目标':>6} {'MAPE':>8} {'R²':>8} {'Adj R²':>8} {'CV-R²':>8}  最优参数")
print("-" * 110)
for r in results:
    print(f"{r['模型']:>5} {r['目标']:>6} {r['MAPE']:8.2f}% {r['R²']:8.4f} "
          f"{r['Adj R²']:8.4f} {r['CV-R²']:8.4f}  {r['最优参数']}")

# ============================================================================
# 保存模型
# ============================================================================

OUT_PKL = "models_nonlinear_cv.pkl"
joblib.dump({"models": saved_models, "scaler_X": scaler_X,
             "feature_names": factor_labels},
            OUT_PKL)
print(f"\n模型已保存至: {OUT_PKL}")
print("完成！RF / GBM / SVR 三个模型均已在全量数据上训练并评估。")
