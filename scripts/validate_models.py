#!/usr/bin/env python3
"""
模型验证脚本：使用新的实验数据验证 RSM / Ridge / Lasso / ElasticNet 的预测效果

用法：
  python scripts/validate_models.py

输入：
  - data/data.csv                    原始 54 组训练数据
  - data/Nisin验证与补充实验设计.xlsx  新实验数据（综合表）

输出：
  - 控制台：各模型在验证集上的 MSE/RMSE/MAE/MAPE/R²
  - figures/validation_predicted_vs_actual.png  预测 vs 实际散点图
"""

import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

np.random.seed(42)

# ============================================================================
# 1. 读取验证数据（Excel）
# ============================================================================

VAL_EXCEL = "data/Nisin验证与补充实验设计.xlsx"
val_df = pd.read_excel(VAL_EXCEL, sheet_name="综合表", header=1)

# 过滤掉无实际测量值的行（如第55组未做实验）
val_df = val_df.dropna(subset=["平均值μmax", "平均值OD600"]).reset_index(drop=True)


def parse_coded_value(s):
    """从 '22.28(0.46)' 中提取编码值 0.46"""
    if isinstance(s, str):
        m = re.search(r"\(([\-0-9.]+)\)", s)
        if m:
            return float(m.group(1))
    return float(s)


# 提取编码因子值
factor_cols = ["乳糖(g/L)", "马铃薯浸粉(g/L)", "磷酸二氢钾(g/L)", "半胱氨酸(g/L)"]
X_val_coded = np.array([[parse_coded_value(row[c]) for c in factor_cols] for _, row in val_df.iterrows()])

y_val_od = val_df["平均值OD600"].values
y_val_mu = val_df["平均值μmax"].values

print(f"验证数据：共 {len(val_df)} 组实验")
print(f"  OD600 范围: [{y_val_od.min():.4f}, {y_val_od.max():.4f}]")
print(f"  μmax 范围:  [{y_val_mu.min():.4f}, {y_val_mu.max():.4f}]")

# ============================================================================
# 2. 读取原始训练数据
# ============================================================================

train_df = pd.read_csv("data/data.csv")
X_train_coded = train_df[["x1_乳糖", "x2_马铃薯浸粉", "x3_磷酸二氢钾", "x4_半胱氨酸"]].values
y_train_od = train_df["OD600"].values
y_train_mu = train_df["μmax"].values

# ============================================================================
# 3. 特征工程（与 ml.py / generate_schemes.py 保持一致）
# ============================================================================

poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train_coded)
feature_names = poly.get_feature_names_out(["x1", "x2", "x3", "x4"])

scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train_poly)

x_mean = scaler_X.mean_
x_scale = scaler_X.scale_


def build_poly_features(x):
    """将 coded 值转为 14 维多项式特征"""
    x1, x2, x3, x4 = x
    return np.array([
        x1, x2, x3, x4,
        x1 * x2, x1 * x3, x1 * x4, x2 * x3, x2 * x4, x3 * x4,
        x1 ** 2, x2 ** 2, x3 ** 2, x4 ** 2
    ])


def make_fast_ml_predictor(sk_model, scaler_Y):
    """构造快速预测函数（跳过 sklearn transform 开销）"""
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


# ============================================================================
# 4. 训练 RSM 模型（statsmodels OLS）
# ============================================================================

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

rsm_od = smf.ols(formula=formula_od, data=train_df).fit()
rsm_mu = smf.ols(formula=formula_mu, data=train_df).fit()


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

# ============================================================================
# 5. 训练 ML 模型（Ridge / Lasso / ElasticNet）
# ============================================================================

alphas_fine = np.logspace(-7, 2, 500)
L1_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# --- OD600 ---
scaler_Y_od = StandardScaler()
y_train_od_scaled = scaler_Y_od.fit_transform(y_train_od.reshape(-1, 1)).ravel()

ridge_cv_od = RidgeCV(alphas=alphas_fine, cv=10, scoring="neg_mean_squared_error")
ridge_cv_od.fit(X_train_scaled, y_train_od_scaled)
ridge_od = Ridge(alpha=ridge_cv_od.alpha_).fit(X_train_scaled, y_train_od_scaled)

lasso_cv_od = LassoCV(alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8)
lasso_cv_od.fit(X_train_scaled, y_train_od_scaled)
lasso_od = Lasso(alpha=lasso_cv_od.alpha_, max_iter=100000, tol=1e-8).fit(X_train_scaled, y_train_od_scaled)

enet_cv_od = ElasticNetCV(l1_ratio=L1_RATIOS, alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8)
enet_cv_od.fit(X_train_scaled, y_train_od_scaled)
enet_od = ElasticNet(alpha=enet_cv_od.alpha_, l1_ratio=enet_cv_od.l1_ratio_,
                     max_iter=100000, tol=1e-8).fit(X_train_scaled, y_train_od_scaled)

# --- μmax ---
scaler_Y_mu = StandardScaler()
y_train_mu_scaled = scaler_Y_mu.fit_transform(y_train_mu.reshape(-1, 1)).ravel()

ridge_cv_mu = RidgeCV(alphas=alphas_fine, cv=10, scoring="neg_mean_squared_error")
ridge_cv_mu.fit(X_train_scaled, y_train_mu_scaled)
ridge_mu = Ridge(alpha=ridge_cv_mu.alpha_).fit(X_train_scaled, y_train_mu_scaled)

lasso_cv_mu = LassoCV(alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8)
lasso_cv_mu.fit(X_train_scaled, y_train_mu_scaled)
lasso_mu = Lasso(alpha=lasso_cv_mu.alpha_, max_iter=100000, tol=1e-8).fit(X_train_scaled, y_train_mu_scaled)

enet_cv_mu = ElasticNetCV(l1_ratio=L1_RATIOS, alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8)
enet_cv_mu.fit(X_train_scaled, y_train_mu_scaled)
enet_mu = ElasticNet(alpha=enet_cv_mu.alpha_, l1_ratio=enet_cv_mu.l1_ratio_,
                     max_iter=100000, tol=1e-8).fit(X_train_scaled, y_train_mu_scaled)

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

# ============================================================================
# 6. 在验证集上预测并计算指标
# ============================================================================


def calc_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "MAPE": mape, "R²": r2}


results = []
predictions = {}  # 保存预测值用于绘图

for target_name, y_true in [("OD600", y_val_od), ("μmax", y_val_mu)]:
    predictions[target_name] = {}
    print("\n" + "=" * 70)
    print(f"验证集指标 — {target_name}（n={len(y_true)}）")
    print("=" * 70)
    print(f"{'模型':12s} {'MSE':>8s} {'RMSE':>8s} {'MAE':>8s} {'MAPE':>7s} {'R²':>8s}")
    print("-" * 55)

    for model_name, pred_func in predictors[target_name].items():
        y_pred = np.array([pred_func(x) for x in X_val_coded])
        predictions[target_name][model_name] = y_pred
        m = calc_metrics(y_true, y_pred)
        results.append({"目标": target_name, "模型": model_name, **m})
        print(f"{model_name:12s} {m['MSE']:8.4f} {m['RMSE']:8.4f} {m['MAE']:8.4f} {m['MAPE']:7.2f}% {m['R²']:8.4f}")

# ============================================================================
# 7. 按模型来源分组分析（验证实验是否达到该模型预测的效果）
# ============================================================================

print("\n" + "=" * 70)
print("按实验来源分组验证（仅验证实验，不含补充实验）")
print("=" * 70)

# 提取备注中的模型信息
remarks = val_df["备注"].fillna("").astype(str).values


def get_source_model(remark):
    """从备注中提取实验来源模型，如 'OD600-RSM-1' -> ('OD600', 'RSM')"""
    if "RSM" in remark:
        model = "RSM"
    elif "Ridge" in remark:
        model = "Ridge"
    elif "Lasso" in remark:
        model = "Lasso"
    elif "ElasticNet" in remark:
        model = "ElasticNet"
    else:
        model = None

    if "OD600" in remark:
        target = "OD600"
    elif "μmax" in remark:
        target = "μmax"
    else:
        target = None
    return target, model


# 按目标变量分组统计
for target_name, y_true in [("OD600", y_val_od), ("μmax", y_val_mu)]:
    print(f"\n【{target_name}】")
    for model_name in ["RSM", "Ridge", "Lasso", "ElasticNet"]:
        mask = []
        for r in remarks:
            t, m = get_source_model(r)
            mask.append(t == target_name and m == model_name)
        mask = np.array(mask)
        if mask.sum() == 0:
            continue

        y_subset = y_true[mask]
        y_pred_subset = predictions[target_name][model_name][mask]
        m = calc_metrics(y_subset, y_pred_subset)
        print(f"  {model_name:12s}  n={mask.sum():2d}  RMSE={m['RMSE']:.4f}  MAPE={m['MAPE']:.2f}%  R²={m['R²']:.4f}")

# ============================================================================
# 8. 生成预测 vs 实际散点图
# ============================================================================

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
model_names = ["RSM", "Ridge", "Lasso", "ElasticNet"]
targets = [("OD600", y_val_od), ("μmax", y_val_mu)]

for row, (target_name, y_true) in enumerate(targets):
    for col, model_name in enumerate(model_names):
        ax = axes[row, col]
        y_pred = predictions[target_name][model_name]

        ax.scatter(y_true, y_pred, c="steelblue", edgecolors="k", s=60, alpha=0.7)

        # 对角线
        mn = min(y_true.min(), y_pred.min())
        mx = max(y_true.max(), y_pred.max())
        pad = (mx - mn) * 0.05
        ax.plot([mn - pad, mx + pad], [mn - pad, mx + pad], "r--", linewidth=1, label="y = x")

        ax.set_xlim(mn - pad, mx + pad)
        ax.set_ylim(mn - pad, mx + pad)
        ax.set_xlabel("Actual", fontsize=10)
        ax.set_ylabel("Predicted", fontsize=10)
        ax.set_title(f"{model_name} — {target_name}", fontsize=11)
        ax.legend(fontsize=8)

        # R² 文本
        r2 = r2_score(y_true, y_pred)
        ax.text(0.05, 0.92, f"R² = {r2:.4f}", transform=ax.transAxes, fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

plt.tight_layout()
plt.savefig("figures/validation_predicted_vs_actual.png", dpi=300, bbox_inches="tight")
print("\n图表已保存: figures/validation_predicted_vs_actual.png")
