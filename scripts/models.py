"""
复现文献1中的 RSM (Response Surface Methodology)、Ridge、Lasso、Elastic Net 四个模型。
预测目标: OD600 值 和 Growth rate (μₘₐₓ)
因子: RN, RC, AN, AC (4 个 coded 变量)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import statsmodels.api as sm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.size'] = 11

# ============================================================
# 1. 数据准备 — Table A2 实验设计与结果 (68 条)
# ============================================================
# 列: RN, RC, AN, AC, OD600, Growth_rate
raw_data = [
    # Number, RN,   RC,   AN,   AC,   OD600,  Growth
    [1,      1,    -1,    1,    1,   0.9925, 0.2009],
    [2,      1,     1,    1,    1,   0.9215, 0.1801],
    [3,     -1,     1,   -1,   -1,   1.0619, 0.2943],
    [4,      0,     2,    0,    0,   1.0381, 0.2329],
    [5,      0,     0,    0,    0,   1.1260, 0.2741],
    [6,      0,    -2,    0,    0,   1.1844, 0.2982],
    [7,      0,     0,   -2,    0,   1.1008, 0.3048],
    [8,      0,     0,    0,    0,   1.1181, 0.2704],
    [9,      0,     0,    0,    0,   1.1038, 0.2753],
    [10,     1,    -1,   -1,   -1,   1.1100, 0.3113],
    [11,    -1,    -1,   -1,    1,   1.1865, 0.3273],
    [12,     1,    -1,   -1,    1,   1.1181, 0.2862],
    [13,     1,     1,   -1,   -1,   1.0351, 0.2780],
    [14,     0,     0,    0,    0,   1.0744, 0.2602],
    [15,     0,     0,   -1,    0,   1.1619, 0.3068],
    [16,     1,     1,   -1,    1,   1.0575, 0.2506],
    [17,    -1,     1,   -1,    1,   1.0801, 0.2923],
    [18,     1,     1,    1,   -1,   0.8447, 0.1774],
    [19,    -1,    -1,   -1,   -1,   1.1910, 0.3821],
    [20,    -1,     1,   -1,   -1,   1.0883, 0.3442],
    [21,     1,     0,   -1,    0,   1.0840, 0.2840],
    [22,     0,     0,    0,    0,   1.0720, 0.2655],
    [23,     0,     0,    0,    2,   1.1145, 0.2170],
    [24,     0,     1,    0,   -1,   1.0099, 0.2611],
    [25,     0,    -1,   -1,    0,   1.1604, 0.3344],
    [26,     0,    -1,    0,   -1,   1.0898, 0.2985],
    [27,     0,     0,    1,   -1,   0.9642, 0.2247],
    [28,     0,     0,    0,    0,   1.0800, 0.2581],
    [29,     1,    -1,    1,    1,   0.9586, 0.2229],
    [30,     1,     0,    0,    1,   1.0611, 0.2732],
    [31,     1,    -2,   -2,   -2,   1.1207, 0.4423],
    [32,     0,    -2,   -2,   -2,   1.2055, 0.4185],
    [33,     0,    -1,   -2,   -2,   1.1755, 0.3915],
    [34,     0,     1,   -2,   -2,   1.0804, 0.3333],
    [35,     0,     0,   -2,   -2,   1.1348, 0.3778],
    [36,     1,    -1,   -2,   -2,   1.0973, 0.4025],
    [37,     1,     0,   -2,   -2,   1.0762, 0.3556],
    [38,     1,     1,   -2,   -2,   1.0603, 0.3243],
    [39,     1,     2,   -2,   -2,   1.0352, 0.3055],
    [40,    -2,    -2,   -1,   -2,   1.2148, 0.4082],
    [41,    -2,    -2,   -1,    0,   1.2254, 0.3755],
    [42,     0,    -2,   -1,    0,   1.2217, 0.3844],
    [43,     1,    -2,   -1,   -2,   1.1342, 0.3731],
    [44,     1,    -2,   -2,    0,   1.0922, 0.3345],
    [45,     1,    -2,   -1,    0,   1.1575, 0.3320],
    [46,     0,    -2,   -1,   -2,   1.2316, 0.4196],
    [47,     0,    -2,   -2,    0,   1.1927, 0.4064],
    [48,     0,     0,   -2,    2,   1.1225, 0.2899],
    [49,     0,     0,   -2,   -2,   1.1585, 0.3385],
    [50,     0,     0,    0,    2,   1.1114, 0.2631],
    [51,     0,     0,    0,    2,   1.1258, 0.2644],
    [52,   0.4,   0.4,   -1,    4,   1.1535, 0.2367],
    [53,   0.4,  -0.4,    1,    4,   1.1172, 0.2007],
    [54,  -0.4,  -0.4,    1,    4,   1.1014, 0.2104],
    [55,   0.4,  -0.4,   -1,    4,   1.1613, 0.2612],
    [56,  -0.4,   0.4,    1,    4,   1.0995, 0.2054],
    [57,  -0.4,  -0.4,   -1,    4,   1.1648, 0.2592],
    [58,     0,     0,    0,    2,   1.1292, 0.2485],
    [59,     0,     0,    0,    2,   1.1228, 0.2475],
    [60,     0,     0,    0,    2,   1.1390, 0.2505],
    [61,   0.8,     0,    0,    2,   1.1104, 0.2335],
    [62,   0.4,   0.4,   -1,    0,   1.1103, 0.2665],
    [63,  -0.4,   0.4,   -1,    4,   1.1569, 0.2379],
    [64,     0,     0,    0,    0,   1.0540, 0.2534],
    [65,     0,     0,    0,    2,   1.1244, 0.2637],
    [66,   0.4,   0.4,    1,    4,   1.0742, 0.1915],
    [67,     0,     0,    0,    0,   1.1200, 0.2753],
    [68,     0,     0,    0,    0,   1.0767, 0.2519],
]

cols = ["Number", "RN", "RC", "AN", "AC", "OD600", "Growth"]
df = pd.DataFrame(raw_data, columns=cols)
df = df.set_index("Number")

X_raw = df[["RN", "RC", "AN", "AC"]].values
y_od = df["OD600"].values
y_gr = df["Growth"].values

factor_names = ["RN", "RC", "AN", "AC"]
n_samples = len(df)

# ============================================================
# 2. 构建二阶多项式特征矩阵 (14 项)
#    X1, X2, X3, X4,
#    X1², X2², X3², X4²,
#    X1*X2, X1*X3, X1*X4, X2*X3, X2*X4, X3*X4
# ============================================================
def build_poly_features(X):
    """返回 (n, 14) 二阶多项式特征矩阵 (不含截距项, OLS 自行处理)"""
    x1, x2, x3, x4 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    X_poly = np.column_stack([
        x1, x2, x3, x4,
        x1**2, x2**2, x3**2, x4**2,
        x1*x2, x1*x3, x1*x4, x2*x3, x2*x4, x3*x4,
    ])
    return X_poly

feature_labels = [
    "RN", "RC", "AN", "AC",
    "RN²", "RC²", "AN²", "AC²",
    "RN*RC", "RN*AN", "RN*AC", "RC*AN", "RC*AC", "AN*AC",
]

X_poly = build_poly_features(X_raw)

# ============================================================
# 3. RSM 模型 — OLS 回归 + ANOVA (statsmodels)
# ============================================================
def compute_anova_table(X_poly, y, labels):
    """手动计算 Type II ANOVA 表 (每个 term 的偏回归平方和)"""
    n, p = X_poly.shape
    X_full = sm.add_constant(X_poly)
    model_full = sm.OLS(y, X_full).fit()
    ssr_full = model_full.ssr
    sst = model_full.centered_tss

    rows = []
    for j in range(p):
        # Type II: 去掉该列重新拟合, 计算该 term 的 SS
        X_reduced = np.delete(X_full, j + 1, axis=1)  # +1 跳过截距
        model_red = sm.OLS(y, X_reduced).fit()
        ssr_red = model_red.ssr
        ss_term = ssr_red - ssr_full
        df_term = 1
        ms_term = ss_term / df_term
        f_val = ms_term / model_full.mse_resid
        p_val = 1 - stats.f.cdf(f_val, df_term, model_full.df_resid)
        rows.append([labels[j], ss_term, df_term, ms_term, f_val, p_val])

    # 模型行
    ss_model = sst - ssr_full
    rows.append(["Model", ss_model, p, ss_model / p,
                 (ss_model / p) / model_full.mse_resid,
                 1 - stats.f.cdf((ss_model / p) / model_full.mse_resid, p, model_full.df_resid)])
    # 残差行
    rows.append(["Residual", ssr_full, model_full.df_resid, model_full.mse_resid, np.nan, np.nan])
    # Lack of Fit (纯误差来自中心点重复)
    center_mask = (np.abs(X_poly[:, 0]) < 1e-6) & (np.abs(X_poly[:, 1]) < 1e-6) & \
                  (np.abs(X_poly[:, 2]) < 1e-6) & (np.abs(X_poly[:, 3]) < 1e-6)
    n_center = center_mask.sum()
    if n_center > 1:
        y_center = y[center_mask]
        ss_pe = np.sum((y_center - y_center.mean())**2)
        df_pe = n_center - 1
        ss_lof = ssr_full - ss_pe
        df_lof = model_full.df_resid - df_pe
        ms_lof = ss_lof / df_lof if df_lof > 0 else 0
        ms_pe = ss_pe / df_pe if df_pe > 0 else 0
        f_lof = ms_lof / ms_pe if ms_pe > 0 else np.nan
        p_lof = 1 - stats.f.cdf(f_lof, df_lof, df_pe) if not np.isnan(f_lof) else np.nan
        rows.append(["Lack of Fit", ss_lof, df_lof, ms_lof, f_lof, p_lof])
        rows.append(["Pure Error", ss_pe, df_pe, ms_pe, np.nan, np.nan])
    rows.append(["Cor Total", sst, n - 1, np.nan, np.nan, np.nan])

    anova_df = pd.DataFrame(rows, columns=["Source", "Sum Sq", "df", "Mean Sq", "F", "p"])
    anova_df = anova_df.set_index("Source")
    return model_full, anova_df

# stats model for F and t distribution
from scipy import stats

def fit_rsm(X_poly, y, name):
    """拟合 RSM 二阶多项式, 输出 ANOVA 和模型摘要"""
    model, anova = compute_anova_table(X_poly, y, feature_labels)
    print(f"\n{'='*70}")
    print(f"  RSM (OLS) — {name}")
    print(f"{'='*70}")
    print(f"R² = {model.rsquared:.4f}   R²(Adj) = {model.rsquared_adj:.4f}")
    print(f"F = {model.fvalue:.2f}   p = {model.f_pvalue:.2e}   N = {int(model.nobs)}")
    print()
    print(f"{'Source':<14} {'Sum Sq':>10} {'df':>5} {'Mean Sq':>10} {'F':>10} {'p':>10}")
    print("-" * 65)
    for idx, row in anova.iterrows():
        ss = row["Sum Sq"]; df = row["df"]; ms = row["Mean Sq"]
        fv = row["F"]; pv = row["p"]
        if pd.isna(fv):
            print(f"{idx:<14} {ss:>10.4f} {df:>5.0f} {ms:>10.6f}")
        else:
            print(f"{idx:<14} {ss:>10.4f} {df:>5.0f} {ms:>10.6f} {fv:>10.4f} {pv:>10.6f}")
    return model, anova

rsm_od, anova_od = fit_rsm(X_poly, y_od, "OD600")
rsm_gr, anova_gr = fit_rsm(X_poly, y_gr, "Growth Rate")

# ============================================================
# 4. ML 模型 — Ridge, Lasso, Elastic Net
#    先标准化特征, 再拟合
# ============================================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_poly)

# 表 A5 最优超参数
# sklearn Ridge alpha = n * lambda_glmnet (因为 sklearn 不用 1/n 标准化损失)
# sklearn Lasso alpha = lambda (与 glmnet 一致)
# sklearn ElasticNet: alpha=lambda, l1_ratio=alpha_paper
N = n_samples

params = {
    "OD600": {
        "Ridge":    {"alpha": 0.0046 * N},   # 0.3128
        "Lasso":    {"alpha": 0.00002},
        "ElasticNet": {"alpha": 0.00006, "l1_ratio": 0.3},
    },
    "Growth": {
        "Ridge":    {"alpha": 0.0052 * N},   # 0.3536
        "Lasso":    {"alpha": 0.0001},
        "ElasticNet": {"alpha": 0.0003, "l1_ratio": 0.3},
    },
}

def fit_ml_models(X_scaled, y, target_name):
    """拟合 Ridge, Lasso, ElasticNet 并返回预测结果"""
    models = {}
    preds = {}
    p = params[target_name]

    ridge = Ridge(alpha=p["Ridge"]["alpha"], max_iter=10000)
    ridge.fit(X_scaled, y)
    models["Ridge"] = ridge
    preds["Ridge"] = ridge.predict(X_scaled)

    lasso = Lasso(alpha=p["Lasso"]["alpha"], max_iter=10000)
    lasso.fit(X_scaled, y)
    models["Lasso"] = lasso
    preds["Lasso"] = lasso.predict(X_scaled)

    enet = ElasticNet(alpha=p["ElasticNet"]["alpha"],
                      l1_ratio=p["ElasticNet"]["l1_ratio"], max_iter=10000)
    enet.fit(X_scaled, y)
    models["ElasticNet"] = enet
    preds["ElasticNet"] = enet.predict(X_scaled)

    # RSM 预测 (用于对比)
    X_sm = sm.add_constant(X_poly)
    if target_name == "OD600":
        preds["RSM"] = rsm_od.predict(X_sm)
    else:
        preds["RSM"] = rsm_gr.predict(X_sm)

    return models, preds

models_od, preds_od = fit_ml_models(X_scaled, y_od, "OD600")
models_gr, preds_gr = fit_ml_models(X_scaled, y_gr, "Growth")

# ============================================================
# 5. 模型评估汇总
# ============================================================
def evaluate_all(y_true, preds_dict, target_name):
    """输出 R², RMSE, MAE 表"""
    print(f"\n{'='*70}")
    print(f"  模型评估 — {target_name}")
    print(f"{'='*70}")
    print(f"{'Model':<14} {'R²':>8}  {'RMSE':>8}  {'MAE':>8}")
    print("-" * 44)
    for name in ["RSM", "Ridge", "Lasso", "ElasticNet"]:
        yp = preds_dict[name]
        r2 = r2_score(y_true, yp)
        rmse = np.sqrt(mean_squared_error(y_true, yp))
        mae = mean_absolute_error(y_true, yp)
        print(f"{name:<14} {r2:>7.4f}  {rmse:>7.4f}  {mae:>7.4f}")

evaluate_all(y_od, preds_od, "OD600")
evaluate_all(y_gr, preds_gr, "Growth Rate")

# ============================================================
# 6. 模型系数对比
# ============================================================
def print_coefficients(models_dict, target_name):
    """输出各模型系数对比表 (ML 模型系数在标准化特征上, RSM 在原始尺度上)"""
    print(f"\n{'='*70}")
    print(f"  回归系数对比 — {target_name}")
    print(f"  (RSM=原始尺度, Ridge/Lasso/ElasticNet=标准化尺度, 不可直接比较大小)")
    print(f"{'='*70}")
    header = f"{'Term':<12} {'RSM':>10} {'Ridge':>10} {'Lasso':>10} {'ElasticNet':>10}"
    print(header)
    print("-" * len(header))
    if target_name == "OD600":
        rsm_coef = rsm_od.params
    else:
        rsm_coef = rsm_gr.params
    labels = ["Intercept"] + feature_labels
    for i, lbl in enumerate(labels):
        rsm_v = rsm_coef[i]
        vals = [rsm_v]
        for m in ["Ridge", "Lasso", "ElasticNet"]:
            model = models_dict[m]
            vals.append(model.coef_[i-1] if i > 0 else model.intercept_)
        print(f"{lbl:<12} {vals[0]:>10.4f} {vals[1]:>10.4f} {vals[2]:>10.4f} {vals[3]:>10.4f}")

print_coefficients(models_od, "OD600")
print_coefficients(models_gr, "Growth Rate")

# ============================================================
# 7. Predicted vs Actual 散点图 (参照 Figure A1)
# ============================================================
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
targets = [("OD600", y_od, preds_od), ("Growth Rate", y_gr, preds_gr)]
model_names = ["RSM", "Ridge", "Lasso", "ElasticNet"]

for row, (tname, y_true, preds_dict) in enumerate(targets):
    for col, mname in enumerate(model_names):
        ax = axes[row, col]
        yp = preds_dict[mname]
        ax.scatter(y_true, yp, c=y_true, cmap="viridis", alpha=0.8, edgecolors="k", linewidth=0.3, s=40)
        # 对角线
        mn = min(y_true.min(), yp.min()) - 0.02
        mx = max(y_true.max(), yp.max()) + 0.02
        ax.plot([mn, mx], [mn, mx], "r--", linewidth=1, label="y = x")
        ax.set_xlim(mn, mx)
        ax.set_ylim(mn, mx)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(f"{mname} — {tname}")
        ax.legend(fontsize=8)
        # 添加 R² 文本
        r2 = r2_score(y_true, yp)
        ax.text(0.05, 0.92, f"R² = {r2:.4f}", transform=ax.transAxes, fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

plt.tight_layout()
plt.savefig("predicted_vs_actual.png", dpi=150)
print("\n图表已保存: predicted_vs_actual.png")

print("\n完成! 四个模型 (RSM, Ridge, Lasso, ElasticNet) 均已训练和评估。")
