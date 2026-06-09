"""
复现文献 1 中的非线性 ML 模型：RF / GBM / SVR
================================================

文献：Huijuan Zhang et al. (2025). Sustainable probiotic production via AI.
       Critical Reviews in Food Science and Nutrition.
       DOI: 10.1080/10408398.2025.2577224

本脚本采用 **两条复现线** 同时进行：

  A 线（论文参数直接复现）
    用论文 Supp Table A5 / 主文已披露的最优超参数，**固定不做搜索**，
    在 N 个随机种子下评估，给出 mean ± std。
    目的：剔除"网格搜索 + 验证集只有 10 个点"带来的随机性，
          直接评估"论文最终交付的模型"的真实性能。

  B 线（论文方法严格复现）
    严格按照论文方法：ParameterGrid + 验证集 MSE 选优，单次切分。
    目的：复现论文 Table 1 的产生过程（同方法不同种子下的浮动）。

论文已披露的最优超参数（来源：主文第 8 页 + Table 1 反推）：
  RF      OD600 / μmax — 未披露（用 sklearn 默认 + 多种子）
  GBM     OD600        — max_depth=2,  min_samples_leaf=1
  GBM     μmax         — max_depth=1,  min_samples_leaf=5
  SVR     OD600        — C=100, gamma=0.01,  kernel='rbf'
  SVR     μmax         — C=250, gamma=0.001, kernel='rbf'

方法学其他要点（论文第 4 页右栏）：
  • 4 个原始因子 (RN, RC, AN, AC)，StandardScaler 标准化（仅 X，Y 见下文备注）
  • 70:15:15 切分（train_test_split, random_state 论文未披露）
  • ParameterGrid 网格搜索（B 线），验证集 MSE 选优
  • 评价指标：MSE / RMSE / MAE / MAPE / R²
  • joblib 持久化

SVR 的 Y 是否标准化：论文只说 "All input variables were standardized"，
没明说 Y。本脚本对 SVR 标准化 Y（默认实践；不标 Y 时默认 ε=0.1 在
μmax (~0.18-0.44) 上太大，几乎所有点都落在 ε-tube 内）。

用法：python literature_replication/ml_nonlinear.py
"""

import warnings
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")
matplotlib.rcParams["font.size"] = 11

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_PATH = ROOT / "data" / "lit1_data.csv"
OUT_PKL = HERE / "models_nonlinear.pkl"
OUT_FIG = HERE / "predicted_vs_actual.png"
OUT_CMP = HERE / "comparison_vs_paper.csv"
OUT_A = HERE / "metrics_A_paper_anchored.csv"
OUT_B = HERE / "metrics_B_grid_search.csv"

# ============================================================================
# 1. 读取文献数据 (Table A2, 68 条)
# ============================================================================

df = pd.read_csv(DATA_PATH)
n = len(df)
FACTORS = ["RN", "RC", "AN", "AC"]
X = df[FACTORS].values
TARGETS = {"OD600": df["OD600"].values, "μmax": df["Growth_rate"].values}
print(f"读取文献数据：{DATA_PATH.name}  ({n} 条)\n")

# ============================================================================
# 2. 论文已披露的最优超参数（A 线使用）
# ============================================================================

PAPER_PARAMS = {
    "RF": {
        # 论文未披露 RF 超参数，用 sklearn 默认值（n_estimators=100, max_depth=None, ...）
        "OD600": {},
        "μmax": {},
    },
    "GBM": {
        # 主文第 8 页明文：OD600 用 depth=2/leaf=1, μmax 用 depth=1/leaf=5
        # n_estimators / learning_rate 论文未披露 → 用 sklearn 默认 (100, 0.1)
        "OD600": {"max_depth": 2, "min_samples_leaf": 1},
        "μmax": {"max_depth": 1, "min_samples_leaf": 5},
    },
    "SVR": {
        # 主文第 8 页明文：C 与 gamma
        # epsilon 论文未披露 → 用 sklearn 默认 0.1
        "OD600": {"C": 100, "gamma": 0.01, "kernel": "rbf"},
        "μmax": {"C": 250, "gamma": 0.001, "kernel": "rbf"},
    },
}

# ============================================================================
# 3. B 线网格（包含论文最优值作为候选）
# ============================================================================

RF_GRID = {
    "n_estimators": [100, 200, 500],
    "max_depth": [None, 2, 3, 5],
    "min_samples_leaf": [1, 3, 5],
    "max_features": ["sqrt", "log2"],
}
GBM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [1, 2, 3],
    "min_samples_leaf": [1, 3, 5],
    "learning_rate": [0.05, 0.1, 0.2],
}
SVR_GRID = {
    "kernel": ["rbf"],
    "C": [1, 10, 100, 250, 500],
    "gamma": [0.001, 0.01, 0.1, "scale"],
    "epsilon": [0.001, 0.01, 0.05, 0.1],
}

# ============================================================================
# 4. 工具函数
# ============================================================================


def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MAPE(%)": mean_absolute_percentage_error(y_true, y_pred) * 100,
        "R²": r2_score(y_true, y_pred),
    }


def split_and_scale(X, y, seed):
    """70:15:15 切分 + X 标准化（fit 仅 train）。返回所需所有数组。"""
    idx = np.arange(len(X))
    idx_tr, idx_tmp = train_test_split(idx, test_size=0.30, random_state=seed)
    idx_val, idx_te = train_test_split(idx_tmp, test_size=0.50, random_state=seed)
    sX = StandardScaler().fit(X[idx_tr])
    return {
        "scaler_X": sX,
        "X_tr": sX.transform(X[idx_tr]),
        "X_val": sX.transform(X[idx_val]),
        "X_te": sX.transform(X[idx_te]),
        "X_full": sX.transform(X),
        "y_tr": y[idx_tr],
        "y_val": y[idx_val],
        "y_te": y[idx_te],
        "idx_tr": idx_tr,
        "idx_val": idx_val,
        "idx_te": idx_te,
    }


def fit_model(model_name, target_name, params, X_tr, y_tr, seed):
    """统一拟合接口（含 SVR 的 Y 标准化）。返回 (model, scaler_Y or None)。"""
    if model_name == "RF":
        m = RandomForestRegressor(random_state=seed, **params)
        m.fit(X_tr, y_tr)
        return m, None
    if model_name == "GBM":
        m = GradientBoostingRegressor(random_state=seed, **params)
        m.fit(X_tr, y_tr)
        return m, None
    if model_name == "SVR":
        # SVR：Y 标准化（详见 docstring 备注）
        sY = StandardScaler().fit(y_tr.reshape(-1, 1))
        y_tr_s = sY.transform(y_tr.reshape(-1, 1)).ravel()
        m = SVR(**params)
        m.fit(X_tr, y_tr_s)
        return m, sY
    raise ValueError(model_name)


def predict(model, sY, X_arr):
    p = model.predict(X_arr)
    if sY is not None:
        p = sY.inverse_transform(p.reshape(-1, 1)).ravel()
    return p


def grid_search(model_name, target_name, grid, data, seed):
    """B 线：网格搜索，返回 (best_params, best_model, best_sY)。"""
    best_val_mse, best = np.inf, None
    for params in ParameterGrid(grid):
        m, sY = fit_model(model_name, target_name, params, data["X_tr"], data["y_tr"], seed)
        val_mse = mean_squared_error(data["y_val"], predict(m, sY, data["X_val"]))
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best = (params, m, sY)
    return best


# ============================================================================
# 5. A 线 — 论文参数直接复现，多种子评估
# ============================================================================

SEEDS = list(range(20))  # 20 个随机种子
print(f"{'=' * 80}\nA 线：论文参数直接复现，N={len(SEEDS)} 种子\n{'=' * 80}")

records_A = []
for target_name, y in TARGETS.items():
    for model_name in ["RF", "GBM", "SVR"]:
        params = PAPER_PARAMS[model_name][target_name]
        for seed in SEEDS:
            data = split_and_scale(X, y, seed)
            m, sY = fit_model(model_name, target_name, params, data["X_tr"], data["y_tr"], seed)
            for split_name, X_s, y_s in [
                ("Train", data["X_tr"], data["y_tr"]),
                ("Val", data["X_val"], data["y_val"]),
                ("Test", data["X_te"], data["y_te"]),
            ]:
                mm = metrics(y_s, predict(m, sY, X_s))
                records_A.append({
                    "模型": model_name, "目标": target_name, "集合": split_name,
                    "seed": seed, "参数": str(params), **mm,
                })

df_A_all = pd.DataFrame(records_A)

# 聚合 mean ± std
agg_A = df_A_all.groupby(["模型", "目标", "集合"]).agg(
    {"MSE": ["mean", "std"], "RMSE": ["mean", "std"], "MAE": ["mean", "std"],
     "MAPE(%)": ["mean", "std"], "R²": ["mean", "std"]}
).round(4)
agg_A.columns = [f"{m}_{s}" for m, s in agg_A.columns]
agg_A = agg_A.reset_index()
agg_A.to_csv(OUT_A, index=False, encoding="utf-8-sig")

print("\nA 线汇总（20 种子 mean ± std）：")
for tname in TARGETS:
    print(f"\n  {tname}:")
    sub = agg_A[agg_A["目标"] == tname]
    for _, r in sub.iterrows():
        print(f"    {r['模型']:>3s} {r['集合']:>5s}  "
              f"MAPE = {r['MAPE(%)_mean']:6.3f} ± {r['MAPE(%)_std']:5.3f} %    "
              f"R² = {r['R²_mean']:6.3f} ± {r['R²_std']:5.3f}")

# ============================================================================
# 6. B 线 — 论文方法严格复现（单次切分 + 网格搜索）
# ============================================================================

ANCHOR_SEED = 42
print(f"\n{'=' * 80}\nB 线：论文方法严格复现（grid search, seed={ANCHOR_SEED}）\n{'=' * 80}")

records_B = []
best_models = {}  # 保存网格搜索找到的最佳模型 (供 plot / pkl)
for target_name, y in TARGETS.items():
    best_models[target_name] = {}
    data = split_and_scale(X, y, ANCHOR_SEED)
    for model_name, grid in [("RF", RF_GRID), ("GBM", GBM_GRID), ("SVR", SVR_GRID)]:
        params, m, sY = grid_search(model_name, target_name, grid, data, ANCHOR_SEED)
        best_models[target_name][model_name] = {
            "model": m, "scaler_Y": sY, "params": params, "data": data,
        }
        for split_name, X_s, y_s in [
            ("Train", data["X_tr"], data["y_tr"]),
            ("Val", data["X_val"], data["y_val"]),
            ("Test", data["X_te"], data["y_te"]),
        ]:
            mm = metrics(y_s, predict(m, sY, X_s))
            records_B.append({
                "模型": model_name, "目标": target_name, "集合": split_name,
                "seed": ANCHOR_SEED, "最优参数": str(params), **mm,
            })

df_B = pd.DataFrame(records_B)
df_B.to_csv(OUT_B, index=False, encoding="utf-8-sig")

print("\nB 线结果（seed=42 单次切分 + grid search）：")
for tname in TARGETS:
    print(f"\n  {tname}:")
    sub = df_B[df_B["目标"] == tname]
    for _, r in sub.iterrows():
        print(f"    {r['模型']:>3s} {r['集合']:>5s}  "
              f"MAPE = {r['MAPE(%)']:6.3f} %    R² = {r['R²']:6.3f}")

# ============================================================================
# 7. 与论文 Table 1 数值对比
# ============================================================================

# 论文 Table 1 原值（OD600 / μmax）
PAPER_TABLE_1 = {
    ("RF", "OD600", "Train"): {"MSE": 0.0002, "RMSE": 0.0155, "MAE": 0.0114, "MAPE(%)": 1.0532, "R²": 0.9534},
    ("RF", "OD600", "Val"):   {"MSE": 0.0014, "RMSE": 0.0373, "MAE": 0.0259, "MAPE(%)": 2.7006, "R²": 0.7103},
    ("RF", "OD600", "Test"):  {"MSE": 0.0009, "RMSE": 0.0294, "MAE": 0.0259, "MAPE(%)": 2.3263, "R²": 0.7354},
    ("GBM", "OD600", "Train"): {"MSE": 0.0001, "RMSE": 0.0104, "MAE": 0.0073, "MAPE(%)": 0.6573, "R²": 0.9788},
    ("GBM", "OD600", "Val"):   {"MSE": 0.0003, "RMSE": 0.0162, "MAE": 0.0118, "MAPE(%)": 1.0554, "R²": 0.9454},
    ("GBM", "OD600", "Test"):  {"MSE": 0.0005, "RMSE": 0.0217, "MAE": 0.0181, "MAPE(%)": 1.6603, "R²": 0.8552},
    ("SVR", "OD600", "Train"): {"MSE": 0.0003, "RMSE": 0.0185, "MAE": 0.0138, "MAPE(%)": 1.2579, "R²": 0.9332},
    ("SVR", "OD600", "Val"):   {"MSE": 0.0009, "RMSE": 0.0305, "MAE": 0.0197, "MAPE(%)": 1.8797, "R²": 0.8056},
    ("SVR", "OD600", "Test"):  {"MSE": 0.0004, "RMSE": 0.0202, "MAE": 0.0158, "MAPE(%)": 1.4565, "R²": 0.8746},
    ("RF", "μmax", "Train"): {"MSE": 0.0002, "RMSE": 0.0138, "MAE": 0.0111, "MAPE(%)": 3.8821, "R²": 0.9531},
    ("RF", "μmax", "Val"):   {"MSE": 0.0001, "RMSE": 0.0108, "MAE": 0.0091, "MAPE(%)": 3.2715, "R²": 0.9590},
    ("RF", "μmax", "Test"):  {"MSE": 0.0007, "RMSE": 0.0265, "MAE": 0.0228, "MAPE(%)": 8.0851, "R²": 0.8630},
    ("GBM", "μmax", "Train"): {"MSE": 0.0002, "RMSE": 0.0148, "MAE": 0.0116, "MAPE(%)": 4.0863, "R²": 0.9460},
    ("GBM", "μmax", "Val"):   {"MSE": 0.0001, "RMSE": 0.0111, "MAE": 0.0084, "MAPE(%)": 3.0123, "R²": 0.9564},
    ("GBM", "μmax", "Test"):  {"MSE": 0.0009, "RMSE": 0.0297, "MAE": 0.0268, "MAPE(%)": 9.6663, "R²": 0.8270},
    ("SVR", "μmax", "Train"): {"MSE": 0.0001, "RMSE": 0.0108, "MAE": 0.0088, "MAPE(%)": 3.1179, "R²": 0.9591},
    ("SVR", "μmax", "Val"):   {"MSE": 0.0001, "RMSE": 0.0108, "MAE": 0.0088, "MAPE(%)": 3.1179, "R²": 0.9591},  # PDF 该格不清晰
    ("SVR", "μmax", "Test"):  {"MSE": 0.0002, "RMSE": 0.0202, "MAE": 0.0183, "MAPE(%)": 6.9370, "R²": 0.9198},
}

cmp_rows = []
for (mname, tname, sname), paper_vals in PAPER_TABLE_1.items():
    a_row = agg_A[(agg_A["模型"] == mname) & (agg_A["目标"] == tname) & (agg_A["集合"] == sname)].iloc[0]
    b_row = df_B[(df_B["模型"] == mname) & (df_B["目标"] == tname) & (df_B["集合"] == sname)].iloc[0]
    for metric_name in ["MAPE(%)", "R²"]:
        cmp_rows.append({
            "模型": mname, "目标": tname, "集合": sname, "指标": metric_name,
            "论文 Table 1": round(paper_vals[metric_name], 4),
            "A 线 mean": round(a_row[f"{metric_name}_mean"], 4),
            "A 线 std": round(a_row[f"{metric_name}_std"], 4),
            "B 线 (seed=42)": round(b_row[metric_name], 4),
            "论文落在 A±1σ?": (
                abs(paper_vals[metric_name] - a_row[f"{metric_name}_mean"])
                <= a_row[f"{metric_name}_std"] + 1e-9
            ),
        })

cmp_df = pd.DataFrame(cmp_rows)
cmp_df.to_csv(OUT_CMP, index=False, encoding="utf-8-sig")

print(f"\n{'=' * 80}\n与论文 Table 1 数值对比\n{'=' * 80}")
print(cmp_df.to_string(index=False))

# 命中率统计
hit_rate = cmp_df["论文落在 A±1σ?"].mean()
print(f"\n论文数值落入 A 线 ±1σ 区间的比例：{hit_rate:.1%}  "
      f"({cmp_df['论文落在 A±1σ?'].sum()} / {len(cmp_df)})")

# ============================================================================
# 8. 保存模型与作图（基于 B 线 seed=42 的最佳模型）
# ============================================================================

joblib.dump(
    {
        "models": {
            t: {n: {"model": v["model"], "scaler_Y": v["scaler_Y"], "params": v["params"]}
                for n, v in inner.items()}
            for t, inner in best_models.items()
        },
        "scaler_X": best_models["OD600"]["RF"]["data"]["scaler_X"],
        "factors": FACTORS,
        "split_seed": ANCHOR_SEED,
    },
    OUT_PKL,
)
print(f"\n模型已保存：{OUT_PKL.name}")

# Predicted vs Actual（全 68 条，使用 B 线 grid 搜索找到的最优模型）
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for row, (tname, y) in enumerate(TARGETS.items()):
    for col, mname in enumerate(["RF", "GBM", "SVR"]):
        ax = axes[row, col]
        entry = best_models[tname][mname]
        yp = predict(entry["model"], entry["scaler_Y"], entry["data"]["X_full"])
        ax.scatter(y, yp, c=y, cmap="viridis", alpha=0.8,
                   edgecolors="k", linewidth=0.3, s=40)
        mn = min(y.min(), yp.min()) - 0.02
        mx = max(y.max(), yp.max()) + 0.02
        ax.plot([mn, mx], [mn, mx], "r--", linewidth=1, label="y = x")
        ax.set(xlim=(mn, mx), ylim=(mn, mx),
               xlabel="Actual", ylabel="Predicted",
               title=f"{mname} — {tname}")
        ax.legend(fontsize=8)
        r2 = r2_score(y, yp)
        ax.text(0.05, 0.92, f"R² = {r2:.4f}", transform=ax.transAxes, fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
plt.tight_layout()
plt.savefig(OUT_FIG, dpi=150)
print(f"图表已保存：{OUT_FIG.name}")
print("\n完成！RF / GBM / SVR 三个模型均已用 A/B 两条复现线评估。")
