#!/usr/bin/env python3
"""
随机森林(RF)、梯度提升机(GBM)、支持向量回归(SVR) 三种非线性 ML 模型

复现文献：Huijuan Zhang et al. (2025). Critical Reviews in Food Science and Nutrition.
          DOI: 10.1080/10408398.2025.2577224

方法对齐：
  - 特征：原始 4 个因子（RN/RC/AN/AC 或 x1-x4）
          非线性模型自身可捕获非线性关系，无需多项式展开
          （多项式展开仅用于线性模型 Ridge/Lasso/ElasticNet，见 ml.py）
  - 标准化：StandardScaler 对 X（论文原文："All input variables were standardized"）
  - 数据划分：70% 训练 / 15% 验证 / 15% 测试（论文 train_test_split，70:15:15）
  - 超参数：ParameterGrid 网格搜索，以验证集 MSE 选最优
  - 模型保存：joblib → models_nonlinear.pkl
  - 输出指标：MSE / RMSE / MAE / MAPE / R²（Train / Val / Test 三组）

文献报告的最优超参数（Supplementary Table A5）：
  GBM  OD600: max_depth=2, min_samples_leaf=5
  GBM  μmax:  max_depth=2, min_samples_leaf=1
  SVR  OD600: C=100, gamma=0.01
  SVR  μmax:  C=250, gamma=0.001

用法：python scripts/ml_nonlinear.py data/lit1_data.csv   # 文献1数据（68条）
      python scripts/ml_nonlinear.py data/data.csv         # 项目数据（54条）
"""

import sys
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                             r2_score, mean_absolute_percentage_error)

warnings.filterwarnings("ignore")
np.random.seed(42)

# ============================================================================
# 读取数据
# ============================================================================

if len(sys.argv) != 2:
    print("用法: python scripts/ml_nonlinear.py <数据文件.csv>")
    sys.exit(1)

CSV_PATH = sys.argv[1]
print(f"正在分析文件: {CSV_PATH}\n")

data = pd.read_csv(CSV_PATH)
n = len(data)
print(f"成功读取，共 {n} 条数据")

# 自动识别列名格式：
#   项目格式  → x1_乳糖 / x2_马铃薯浸粉 / x3_磷酸二氢钾 / x4_半胱氨酸 / OD600 / μmax
#   文献1格式 → RN / RC / AN / AC / OD600 / Growth_rate
if "RN" in data.columns:
    X_coded = data[["RN", "RC", "AN", "AC"]].values
    y_od    = data["OD600"].values
    y_mu    = data["Growth_rate"].values
    factor_labels = ["RN", "RC", "AN", "AC"]
    print("列名格式：文献1（RN/RC/AN/AC）")
else:
    X_coded = data[["x1_乳糖", "x2_马铃薯浸粉", "x3_磷酸二氢钾", "x4_半胱氨酸"]].values
    y_od    = data["OD600"].values
    y_mu    = data["μmax"].values
    factor_labels = ["x1", "x2", "x3", "x4"]
    print("列名格式：项目（x1-x4）")

# ============================================================================
# 特征：直接使用原始 4 因子（非线性模型不需要多项式展开）
# ============================================================================

X_poly = X_coded          # shape (n, 4)
feature_names = factor_labels
p = len(feature_names)
print(f"输入特征：{p} 个原始因子  {list(feature_names)}\n")

# ============================================================================
# 数据划分：70% 训练 / 15% 验证 / 15% 测试（论文 70:15:15）
# ============================================================================

# 先拆出 30%，再对半分为验证集和测试集
idx = np.arange(n)
idx_train, idx_tmp = train_test_split(idx, test_size=0.30, random_state=42)
idx_val, idx_test  = train_test_split(idx_tmp, test_size=0.50, random_state=42)

print(f"数据划分：训练 {len(idx_train)} / 验证 {len(idx_val)} / 测试 {len(idx_test)}")

# ============================================================================
# X 标准化（论文：所有输入变量用 StandardScaler）
# fit 仅在训练集上，transform 应用到全集
# ============================================================================

scaler_X = StandardScaler()
scaler_X.fit(X_poly[idx_train])
X_tr  = scaler_X.transform(X_poly[idx_train])
X_val = scaler_X.transform(X_poly[idx_val])
X_te  = scaler_X.transform(X_poly[idx_test])
X_all = scaler_X.transform(X_poly)          # 用于全量评估（对照 ml.py）

# ============================================================================
# 超参数网格（包含论文 Supp. Table A5 最优值）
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
    "epsilon": [0.001, 0.01, 0.05, 0.1],   # 论文未明确；默认0.1相对于OD600量程偏大
}

# ============================================================================
# 评价指标（论文公式 7–10）
# ============================================================================

def metrics(y_true, y_pred):
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    r2   = r2_score(y_true, y_pred)
    return mse, rmse, mae, mape, r2

# ============================================================================
# 网格搜索（以验证集 MSE 最小为准则）
# ============================================================================

def grid_search(ModelClass, param_grid, X_tr, y_tr, X_val, y_val,
                fixed_kwargs=None):
    """遍历 ParameterGrid，返回验证集 MSE 最小的模型和超参数。"""
    fixed_kwargs = fixed_kwargs or {}
    best_mse, best_model, best_params = np.inf, None, None
    for params in ParameterGrid(param_grid):
        m = ModelClass(**params, **fixed_kwargs)
        m.fit(X_tr, y_tr)
        val_mse = mean_squared_error(y_val, m.predict(X_val))
        if val_mse < best_mse:
            best_mse, best_model, best_params = val_mse, m, params
    return best_model, best_params, best_mse

# ============================================================================
# 主训练循环
# ============================================================================

model_defs = [
    ("RF",  RandomForestRegressor, RF_GRID,  {"random_state": 42}, False),
    ("GBM", GradientBoostingRegressor, GBM_GRID, {"random_state": 42}, False),
    ("SVR", SVR, SVR_GRID, {}, True),   # SVR 需要对 Y 做标准化
]

targets = {"OD600": y_od, "μmax": y_mu}

all_results = []
saved_models = {}

for target_name, y_raw in targets.items():
    y_tr_raw  = y_raw[idx_train]
    y_val_raw = y_raw[idx_val]
    y_te_raw  = y_raw[idx_test]

    saved_models[target_name] = {}

    for model_name, ModelClass, param_grid, fixed_kw, scale_y in model_defs:
        print(f"\n{'─'*60}")
        print(f"  {model_name} → {target_name}  网格搜索中...")

        # SVR 对 Y 做标准化（sklearn SVR 对输出量纲敏感）
        if scale_y:
            scaler_Y = StandardScaler()
            y_tr_fit  = scaler_Y.fit_transform(y_tr_raw.reshape(-1, 1)).ravel()
            y_val_fit = scaler_Y.transform(y_val_raw.reshape(-1, 1)).ravel()
        else:
            scaler_Y  = None
            y_tr_fit  = y_tr_raw
            y_val_fit = y_val_raw

        best_model, best_params, _ = grid_search(
            ModelClass, param_grid,
            X_tr, y_tr_fit, X_val, y_val_fit,
            fixed_kwargs=fixed_kw
        )

        # 预测时逆变换回原始尺度
        def predict_raw(model, X_arr):
            p = model.predict(X_arr)
            if scaler_Y is not None:
                p = scaler_Y.inverse_transform(p.reshape(-1, 1)).ravel()
            return p

        # 三集指标
        tr_metrics  = metrics(y_tr_raw,  predict_raw(best_model, X_tr))
        val_metrics = metrics(y_val_raw, predict_raw(best_model, X_val))
        te_metrics  = metrics(y_te_raw,  predict_raw(best_model, X_te))

        print(f"  最优参数: {best_params}")
        print(f"  {'集合':6s}  {'MSE':>8s}  {'RMSE':>8s}  {'MAE':>8s}  {'MAPE':>7s}  {'R²':>8s}")
        for split_name, m in [("Train", tr_metrics), ("Val", val_metrics), ("Test", te_metrics)]:
            print(f"  {split_name:6s}  {m[0]:8.4f}  {m[1]:8.4f}  {m[2]:8.4f}  {m[3]:7.2f}%  {m[4]:8.4f}")

        for split_name, m in [("Train", tr_metrics), ("Val", val_metrics), ("Test", te_metrics)]:
            all_results.append({
                "模型": model_name, "目标": target_name, "集合": split_name,
                "最优参数": str(best_params),
                "MSE": m[0], "RMSE": m[1], "MAE": m[2], "MAPE": m[3], "R²": m[4],
            })

        saved_models[target_name][model_name] = {
            "model": best_model,
            "params": best_params,
            "scaler_X": scaler_X,
            "scaler_Y": scaler_Y,
        }

# ============================================================================
# 汇总结果（对齐论文 Table 1 格式）
# ============================================================================

print("\n\n" + "=" * 100)
print("汇总结果（对照论文 Table 1 非线性 ML 模型部分）")
print("=" * 100)
df_res = pd.DataFrame(all_results)
print(df_res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ============================================================================
# 复现对比（仅 lit1 数据有论文参照值）
# ============================================================================

if "RN" in data.columns:
    PAPER = {  # (model, target, split): (MAPE%, R²)
        ("RF",  "OD600", "Train"): (1.0532, 0.9534),
        ("RF",  "OD600", "Val"):   (2.7006, 0.7103),
        ("RF",  "OD600", "Test"):  (2.3263, 0.7354),
        ("GBM", "OD600", "Train"): (0.6573, 0.9788),
        ("GBM", "OD600", "Val"):   (1.0554, 0.9454),
        ("GBM", "OD600", "Test"):  (1.6603, 0.8552),
        ("SVR", "OD600", "Train"): (1.2579, 0.9332),
        ("SVR", "OD600", "Val"):   (1.8797, 0.8056),
        ("SVR", "OD600", "Test"):  (1.4565, 0.8746),
        ("RF",  "μmax",  "Train"): (3.8821, 0.9531),
        ("RF",  "μmax",  "Val"):   (3.2715, 0.9590),
        ("RF",  "μmax",  "Test"):  (8.0851, 0.8630),
        ("GBM", "μmax",  "Train"): (4.0863, 0.9460),
        ("GBM", "μmax",  "Val"):   (3.0123, 0.9564),
        ("GBM", "μmax",  "Test"):  (9.6663, 0.8270),
        ("SVR", "μmax",  "Train"): (3.1179, 0.9591),
        ("SVR", "μmax",  "Val"):   (3.1179, 0.9591),
        ("SVR", "μmax",  "Test"):  (6.9370, 0.9198),
    }
    # A-line: 20 random seeds × 论文固定超参, (mape_mean, mape_std, r2_mean, r2_std)
    ALINE = {
        ("RF",  "OD600", "Train"): (1.0625, 0.0867, 0.9507, 0.0116),
        ("RF",  "OD600", "Val"):   (2.3807, 0.7315, 0.6855, 0.2235),
        ("RF",  "OD600", "Test"):  (2.2199, 0.7807, 0.6472, 0.2427),
        ("GBM", "OD600", "Train"): (0.8690, 0.0912, 0.9674, 0.0076),
        ("GBM", "OD600", "Val"):   (2.1128, 0.4870, 0.7596, 0.1957),
        ("GBM", "OD600", "Test"):  (1.8288, 0.6014, 0.7537, 0.1692),
        ("SVR", "OD600", "Train"): (1.2248, 0.0775, 0.9356, 0.0135),
        ("SVR", "OD600", "Val"):   (1.9005, 0.3515, 0.8000, 0.1244),
        ("SVR", "OD600", "Test"):  (1.6120, 0.4235, 0.8080, 0.1215),
        ("RF",  "μmax",  "Train"): (3.0915, 0.2829, 0.9679, 0.0072),
        ("RF",  "μmax",  "Val"):   (6.5503, 1.8412, 0.8386, 0.0904),
        ("RF",  "μmax",  "Test"):  (5.6191, 1.4357, 0.8724, 0.0541),
        ("GBM", "μmax",  "Train"): (4.3822, 0.4834, 0.9323, 0.0153),
        ("GBM", "μmax",  "Val"):   (6.3291, 1.9202, 0.8573, 0.0727),
        ("GBM", "μmax",  "Test"):  (5.6888, 1.5466, 0.8768, 0.0580),
        ("SVR", "μmax",  "Train"): (4.4730, 0.3314, 0.9293, 0.0104),
        ("SVR", "μmax",  "Val"):   (5.5932, 1.1302, 0.8792, 0.0683),
        ("SVR", "μmax",  "Test"):  (5.2239, 1.2207, 0.8934, 0.0531),
    }

    print("\n\n" + "=" * 110)
    print("复现对比（vs 论文 Table 1, Zhang et al. 2025）")
    print("  A±1σ = 论文超参固定、20 个随机 seed 的均值±1标准差")
    print("=" * 110)
    hdr = (f"{'模型':>4} {'目标':>5} {'集合':>6} | "
           f"{'MAPE论文':>8} {'MAPE本次':>8} {'ΔMAPE':>7} | "
           f"{'R²论文':>7} {'R²本次':>7} {'ΔR²':>7} | "
           f"{'MAPE在A±1σ':>10} {'R²在A±1σ':>9}")
    print(hdr)
    print("-" * 110)

    hits, total = 0, 0
    for row in all_results:
        key = (row["模型"], row["目标"], row["集合"])
        if key not in PAPER:
            continue
        pm, pr2 = PAPER[key]
        mm, ms, rm, rs = ALINE[key]
        our_mape = row["MAPE"]
        our_r2   = row["R²"]
        dm = our_mape - pm
        dr = our_r2 - pr2
        mape_hit = "✓" if abs(our_mape - mm) <= ms else "✗"
        r2_hit   = "✓" if abs(our_r2   - rm) <= rs else "✗"
        hits  += (1 if mape_hit == "✓" else 0) + (1 if r2_hit == "✓" else 0)
        total += 2
        dm_s = f"{dm:+.4f}"
        dr_s = f"{dr:+.4f}"
        print(f"{row['模型']:>4} {row['目标']:>5} {row['集合']:>6} | "
              f"{pm:8.4f} {our_mape:8.4f} {dm_s:>7} | "
              f"{pr2:7.4f} {our_r2:7.4f} {dr_s:>7} | "
              f"{mape_hit:^10} {r2_hit:^9}")

    print("=" * 110)
    print(f"A±1σ 命中率: {hits}/{total} = {hits/total*100:.1f}%")
    print("  （论文值落在 A-line 均值±1σ 区间内视为复现成功）")
    print()

# ============================================================================
# 保存模型（论文：joblib 持久化）
# ============================================================================

OUT_PKL = "models_nonlinear.pkl"
joblib.dump({"models": saved_models, "scaler_X": scaler_X,
             "feature_names": feature_names,
             "splits": {"train": idx_train, "val": idx_val, "test": idx_test}},
            OUT_PKL)
print(f"\n模型已保存至: {OUT_PKL}")
print("完成！RF / GBM / SVR 三个模型均已训练并评估。")
