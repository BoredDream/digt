#!/usr/bin/env python3
"""
在合并数据（108组）上重新训练所有模型

输入：merged_analysis/merged_data.csv
输出：控制台指标报告 + 保存的模型预测器
"""

import sys
import numpy as np
import pandas as pd
import pickle
import statsmodels.formula.api as smf
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ============================================================================
# 读取合并数据
# ============================================================================

df = pd.read_csv("merged_analysis/merged_data.csv")
n = len(df)
print(f"合并数据集: {n} 组")

X_coded = df[["x1_乳糖", "x2_马铃薯浸粉", "x3_磷酸二氢钾", "x4_半胱氨酸"]].values
y_od = df["OD600"].values
y_mu = df["μmax"].values

# ============================================================================
# 特征工程
# ============================================================================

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


# ============================================================================
# 评价指标
# ============================================================================

def calc_metrics(y_true, y_pred, n_samples, n_features):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    adj_r2 = 1 - (1 - r2) * (n_samples - 1) / (n_samples - n_features - 1)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "MAPE": mape, "R²": r2, "Adj R²": adj_r2}


# ============================================================================
# RSM 模型（OLS）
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

# RSM 指标
y_pred_rsm_od = rsm_od.fittedvalues.values
y_pred_rsm_mu = rsm_mu.fittedvalues.values

m_rsm_od = calc_metrics(y_od, y_pred_rsm_od, n, p)
m_rsm_od["模型"] = "RSM"
m_rsm_od["目标"] = "OD600"

m_rsm_mu = calc_metrics(y_mu, y_pred_rsm_mu, n, p)
m_rsm_mu["模型"] = "RSM"
m_rsm_mu["目标"] = "μmax"

print("\n" + "=" * 70)
print("RSM 模型（合并数据 n=108）")
print("=" * 70)
print(f"OD600  R²={m_rsm_od['R²']:.4f}  Adj R²={m_rsm_od['Adj R²']:.4f}  MAPE={m_rsm_od['MAPE']:.2f}%")
print(f"μmax   R²={m_rsm_mu['R²']:.4f}  Adj R²={m_rsm_mu['Adj R²']:.4f}  MAPE={m_rsm_mu['MAPE']:.2f}%")

# ============================================================================
# ML 模型（Ridge / Lasso / ElasticNet）
# ============================================================================

alphas_fine = np.logspace(-7, 2, 500)
L1_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
cv10 = KFold(n_splits=10, shuffle=True, random_state=42)

results = []
predictors = {}

for target_name, y_raw in [("OD600", y_od), ("μmax", y_mu)]:
    predictors[target_name] = {}
    scaler_Y = StandardScaler()
    y_scaled = scaler_Y.fit_transform(y_raw.reshape(-1, 1)).ravel()

    # Ridge
    ridge_cv = RidgeCV(alphas=alphas_fine, cv=10, scoring="neg_mean_squared_error")
    ridge_cv.fit(X_scaled, y_scaled)
    ridge_model = Ridge(alpha=ridge_cv.alpha_).fit(X_scaled, y_scaled)
    y_pred_raw = scaler_Y.inverse_transform(ridge_model.predict(X_scaled).reshape(-1, 1)).ravel()
    cv_r2 = cross_val_score(Ridge(alpha=ridge_cv.alpha_), X_scaled, y_scaled, cv=cv10, scoring="r2").mean()
    m = calc_metrics(y_raw, y_pred_raw, n, p)
    m.update({"模型": "Ridge", "目标": target_name, "λ": ridge_cv.alpha_, "l1_ratio": "—", "CV-R²": cv_r2})
    results.append(m)
    predictors[target_name]["Ridge"] = make_fast_ml_predictor(ridge_model, scaler_Y)

    # Lasso
    lasso_cv = LassoCV(alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8)
    lasso_cv.fit(X_scaled, y_scaled)
    lasso_model = Lasso(alpha=lasso_cv.alpha_, max_iter=100000, tol=1e-8).fit(X_scaled, y_scaled)
    y_pred_raw = scaler_Y.inverse_transform(lasso_model.predict(X_scaled).reshape(-1, 1)).ravel()
    cv_r2 = cross_val_score(Lasso(alpha=lasso_cv.alpha_, max_iter=100000, tol=1e-8), X_scaled, y_scaled, cv=cv10, scoring="r2").mean()
    m = calc_metrics(y_raw, y_pred_raw, n, p)
    m.update({"模型": "Lasso", "目标": target_name, "λ": lasso_cv.alpha_, "l1_ratio": "—", "CV-R²": cv_r2})
    results.append(m)
    predictors[target_name]["Lasso"] = make_fast_ml_predictor(lasso_model, scaler_Y)

    # ElasticNet
    enet_cv = ElasticNetCV(l1_ratio=L1_RATIOS, alphas=alphas_fine, cv=10, max_iter=100000, tol=1e-8)
    enet_cv.fit(X_scaled, y_scaled)
    enet_model = ElasticNet(alpha=enet_cv.alpha_, l1_ratio=enet_cv.l1_ratio_, max_iter=100000, tol=1e-8).fit(X_scaled, y_scaled)
    y_pred_raw = scaler_Y.inverse_transform(enet_model.predict(X_scaled).reshape(-1, 1)).ravel()
    cv_r2 = cross_val_score(ElasticNet(alpha=enet_cv.alpha_, l1_ratio=enet_cv.l1_ratio_, max_iter=100000, tol=1e-8), X_scaled, y_scaled, cv=cv10, scoring="r2").mean()
    m = calc_metrics(y_raw, y_pred_raw, n, p)
    m.update({"模型": "ElasticNet", "目标": target_name, "λ": enet_cv.alpha_, "l1_ratio": enet_cv.l1_ratio_, "CV-R²": cv_r2})
    results.append(m)
    predictors[target_name]["ElasticNet"] = make_fast_ml_predictor(enet_model, scaler_Y)

# 加入 RSM 结果
results.insert(0, m_rsm_od)
results.insert(1, m_rsm_mu)

# 加入 RSM predictors
predictors["OD600"]["RSM"] = predict_rsm_od
predictors["μmax"]["RSM"] = predict_rsm_mu

# ============================================================================
# 结果汇总
# ============================================================================

print("\n" + "=" * 110)
print("汇总结果（合并数据 n=108）")
print("=" * 110)
print(f"{'模型':12s} {'目标':8s} {'MSE':>8s} {'RMSE':>8s} {'MAE':>8s} {'MAPE':>7s} {'R²':>8s} {'Adj R²':>8s} {'CV-R²':>8s}")
print("-" * 110)
for r in results:
    cv = f"{r.get('CV-R²', '—'):>8.4f}" if isinstance(r.get('CV-R²'), float) else "     —  "
    print(f"{r['模型']:12s} {r['目标']:8s} {r['MSE']:8.4f} {r['RMSE']:8.4f} {r['MAE']:8.4f} "
          f"{r['MAPE']:7.2f}% {r['R²']:8.4f} {r['Adj R²']:8.4f} {cv}")

# ============================================================================
# 保存模型
# ============================================================================

# 保存模型参数（避免 pickle 闭包问题）
# 注意：predictors 中的闭包函数不可 pickle，但 sklearn 模型和 scaler 可以
# 优化脚本将直接重新训练或使用保存的模型对象

# 由于闭包不可 pickle，我们不在此保存 predictors。
# 优化脚本将直接读取 merged_data.csv 并重新训练（快速，因为数据量小）。
print("\n模型训练完成。优化脚本将直接基于 merged_data.csv 重新训练模型（数据量小，训练极快）。")
