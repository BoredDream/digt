#!/usr/bin/env python3
"""
多模型局部最优培养基方案生成器

为 4 种模型（RSM / Ridge / Lasso / ElasticNet）× 2 个目标（OD600 / μmax）
各搜索 5-6 组局部最优配方（含编码空间距离去重）。

改进（2025-04-21）：
  - 对平坦响应面（如 μmax RSM）增加密集网格回退策略，确保每组合至少 5 组方案。
  - 优化 L-BFGS-B 调用次数，提升运行速度。

改进（2025-04-21-2）：
  - 增加缓存机制：将耗时的局部最优搜索结果序列化到磁盘，避免每次重复计算。
  - 当 data.csv 未发生变化且脚本核心参数未调整时，直接从缓存恢复方案，秒级生成报告。
  - 支持 `--force` 参数强制重新计算。

用法：
  python generate_schemes.py         # 优先读缓存，无缓存则计算并保存
  python generate_schemes.py --force # 强制重新计算
输出：自动更新 discussion2.md
"""

import sys
import os
import hashlib
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import statsmodels.formula.api as smf
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

np.random.seed(42)

# ============================================================================
# 缓存配置
# ============================================================================

CACHE_FILE = ".schemes_cache.pkl"
FORCE_RECOMPUTE = "--force" in sys.argv

def _compute_data_hash(path="data/data.csv"):
    """计算数据文件与关键参数的复合哈希，用于缓存失效判断。"""
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    # 将关键超参数也纳入哈希，确保修改参数后自动失效
    params = {
        "n_starts": 3000,
        "min_dist": 0.22,
        "min_dist_fallback1": 0.15,
        "min_dist_fallback2": 0.12,
        "min_dist_fallback3": 0.08,
        "n_per_dim_fb1": 9,
        "n_per_dim_fb2": 11,
        "alphas": "logspace_-7_2_500",
        "l1_ratios": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    }
    h.update(str(params).encode("utf-8"))
    return h.hexdigest()

def _load_cache():
    if not os.path.exists(CACHE_FILE):
        return None
    try:
        with open(CACHE_FILE, "rb") as f:
            cache = pickle.load(f)
        current_hash = _compute_data_hash()
        if cache.get("hash") == current_hash:
            print(f"[缓存] 命中有效缓存（hash={current_hash[:8]}…），跳过耗时优化计算。\n"
                  f"[缓存] 如需强制重新计算，请运行：python generate_schemes.py --force\n")
            return cache["all_schemes"]
        else:
            print("[缓存] 数据或参数已变更，缓存失效，将重新计算。\n")
    except Exception as e:
        print(f"[缓存] 读取缓存失败（{e}），将重新计算。\n")
    return None

def _save_cache(all_schemes):
    cache = {
        "hash": _compute_data_hash(),
        "all_schemes": all_schemes,
    }
    try:
        with open(CACHE_FILE, "wb") as f:
            pickle.dump(cache, f)
        print(f"\n[缓存] 结果已保存到 {CACHE_FILE}（hash={cache['hash'][:8]}…）。下次运行将直接读取。")
    except Exception as e:
        print(f"\n[缓存] 保存缓存失败：{e}")

# ============================================================================
# 数据与编码规则
# ============================================================================

df = pd.read_csv('data/data.csv')
X_coded = df[["x1_乳糖", "x2_马铃薯浸粉", "x3_磷酸二氢钾", "x4_半胱氨酸"]].values
y_od = df["OD600"].values
y_mu = df["μmax"].values

# 编码 ↔ 实际浓度
center = np.array([20.0, 40.0, 20.0, 3.0])
step   = np.array([5.0,  20.0, 10.0, 2.0])

def coded_to_actual(x):
    return center + x * step

# ============================================================================
# 特征工程（全局共享）
# ============================================================================

poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X_coded)
feature_names = poly.get_feature_names_out(["x1", "x2", "x3", "x4"])

scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X_poly)

def build_poly_features(x):
    """将 coded 值 [x1,x2,x3,x4] 转为 14 维多项式特征。"""
    x1, x2, x3, x4 = x
    return np.array([
        x1, x2, x3, x4,
        x1*x2, x1*x3, x1*x4, x2*x3, x2*x4, x3*x4,
        x1**2, x2**2, x3**2, x4**2
    ])

# ============================================================================
# RSM 模型（全二阶 OLS，n=54）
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

model_od = smf.ols(formula=formula_od, data=df).fit()
model_mu = smf.ols(formula=formula_mu, data=df).fit()

def make_rsm_predictor(model):
    b = model.params
    def _name(base, suffix=""):
        return f"{base}:{suffix}" if suffix else base
    def predict(xarr):
        x1, x2, x3, x4 = xarr
        return (b['Intercept']
                + b[x1q]*x1 + b[x2q]*x2 + b[x3q]*x3 + b[x4q]*x4
                + b[_name(x1q, x2q)]*x1*x2 + b[_name(x1q, x3q)]*x1*x3
                + b[_name(x1q, x4q)]*x1*x4 + b[_name(x2q, x3q)]*x2*x3
                + b[_name(x2q, x4q)]*x2*x4 + b[_name(x3q, x4q)]*x3*x4
                + b[f'I({x1q} ** 2)']*x1**2 + b[f'I({x2q} ** 2)']*x2**2
                + b[f'I({x3q} ** 2)']*x3**2 + b[f'I({x4q} ** 2)']*x4**2)
    return predict

predict_rsm_od = make_rsm_predictor(model_od)
predict_rsm_mu = make_rsm_predictor(model_mu)

# ============================================================================
# ML 模型（Ridge / Lasso / ElasticNet）— 提取快速预测函数
# ============================================================================

alphas_fine = np.logspace(-7, 2, 500)
L1_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# 预计算 scaler 的均值和标准差，避免重复调用 transform
x_mean = scaler_X.mean_
x_scale = scaler_X.scale_

def make_fast_ml_predictor(sk_model, scaler_Y):
    """
    构造快速预测函数：跳过 sklearn 的 transform 开销，直接用 numpy 计算。
    预测流程：x → poly(14维) → 标准化 → 线性组合 → 反标准化 Y
    """
    beta = sk_model.coef_          # (14,)
    intercept = sk_model.intercept_  # scalar
    y_mean = scaler_Y.mean_[0]
    y_scale = scaler_Y.scale_[0]

    def predict(xarr):
        phi = build_poly_features(xarr)
        phi_scl = (phi - x_mean) / x_scale
        y_scl = intercept + np.dot(phi_scl, beta)
        return y_mean + y_scale * y_scl
    return predict

# OD600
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
enet_od = ElasticNet(alpha=enet_cv_od.alpha_, l1_ratio=enet_cv_od.l1_ratio_,
                     max_iter=100000, tol=1e-8).fit(X_scaled, y_od_scaled)

# μmax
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
enet_mu = ElasticNet(alpha=enet_cv_mu.alpha_, l1_ratio=enet_cv_mu.l1_ratio_,
                     max_iter=100000, tol=1e-8).fit(X_scaled, y_mu_scaled)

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
# 多起点局部最优搜索（3 种策略互补）
# ============================================================================

bounds = [(-1, 1)] * 4

def find_local_optima(predict_func, n_starts=3000, min_dist=0.22):
    """
    综合 3 种策略寻找多个局部最优：
    1. 随机均匀采样起点 + L-BFGS-B
    2. 拉丁超立方采样起点 + L-BFGS-B（更均匀覆盖）
    3. 粗网格预筛选：在粗网格上评估，取 top-k 作为起点精化
    """
    results = []

    # 策略 1：纯随机多起点
    np.random.seed(42)
    for _ in range(n_starts):
        x0 = np.random.uniform(-1, 1, 4)
        r = minimize(lambda x: -predict_func(x), x0, method='L-BFGS-B', bounds=bounds)
        if r.success:
            results.append((r.x, -r.fun))

    # 策略 2：拉丁超立方采样（更均匀）
    try:
        from scipy.stats import qmc
        sampler = qmc.LatinHypercube(d=4, seed=43)
        lhs_samples = sampler.random(n=1500)
        lhs_samples = qmc.scale(lhs_samples, -1, 1)
        for x0 in lhs_samples:
            r = minimize(lambda x: -predict_func(x), x0, method='L-BFGS-B', bounds=bounds)
            if r.success:
                results.append((r.x, -r.fun))
    except Exception:
        pass  # 若 qmc 不可用则跳过

    # 策略 3：粗网格预筛选（每维 5 点 = 625 个网格点）
    grid_vals = np.linspace(-1, 1, 5)
    grid_pts = []
    for x1 in grid_vals:
        for x2 in grid_vals:
            for x3 in grid_vals:
                for x4 in grid_vals:
                    grid_pts.append([x1, x2, x3, x4])
    grid_pts = np.array(grid_pts)
    grid_vals_pred = np.array([predict_func(pt) for pt in grid_pts])
    top_idx = np.argsort(grid_vals_pred)[-50:][::-1]
    for idx in top_idx:
        x0 = grid_pts[idx]
        r = minimize(lambda x: -predict_func(x), x0, method='L-BFGS-B', bounds=bounds)
        if r.success:
            results.append((r.x, -r.fun))

    # 按目标值排序
    results.sort(key=lambda t: t[1], reverse=True)

    # 去重：编码空间欧氏距离 >= min_dist
    unique = []
    for x, val in results:
        if all(np.linalg.norm(x - ux) >= min_dist for ux, _ in unique):
            unique.append((x, val))
    return unique


def find_grid_optima(predict_func, n_per_dim=9, min_dist=0.15, top_k=15):
    """
    密集网格回退策略：在均匀网格上直接评估，取 top-k 后按距离去重。
    适用于响应面平坦、局部最优极少的场景（如 μmax RSM）。
    """
    grid_1d = np.linspace(-1, 1, n_per_dim)
    # 用 numpy 广播构造 4D 网格（避免 Python 嵌套循环）
    g1, g2, g3, g4 = np.meshgrid(grid_1d, grid_1d, grid_1d, grid_1d, indexing='ij')
    grid_pts = np.stack([g1.ravel(), g2.ravel(), g3.ravel(), g4.ravel()], axis=1)
    
    # 向量化批量预测
    preds = np.array([predict_func(pt) for pt in grid_pts])
    
    # 按预测值降序
    order = np.argsort(preds)[::-1]
    
    unique = []
    for idx in order:
        x = grid_pts[idx]
        val = preds[idx]
        if all(np.linalg.norm(x - ux) >= min_dist for ux, _ in unique):
            unique.append((x, val))
        if len(unique) >= top_k:
            break
    return unique


# ============================================================================
# 生成所有方案
# ============================================================================

# ============================================================================
# 读取缓存或执行耗时优化
# ============================================================================

all_schemes = None
if not FORCE_RECOMPUTE:
    all_schemes = _load_cache()

if all_schemes is None:
    if FORCE_RECOMPUTE:
        print("[缓存] 强制重新计算（--force）。\n")
    all_schemes = {}
    for target in ["OD600", "μmax"]:
        all_schemes[target] = {}
        for model_name in ["RSM", "Ridge", "Lasso", "ElasticNet"]:
            pred = predictors[target][model_name]
            schemes = find_local_optima(pred, n_starts=3000, min_dist=0.22)
            # 如果不够 5 个，放宽距离重新搜索
            if len(schemes) < 5:
                schemes = find_local_optima(pred, n_starts=5000, min_dist=0.15)
            # 仍然不够（如 μmax RSM），启用密集网格回退
            if len(schemes) < 5:
                schemes = find_grid_optima(pred, n_per_dim=9, min_dist=0.12, top_k=15)
            # 终极回退：更密网格、更小距离
            if len(schemes) < 5:
                schemes = find_grid_optima(pred, n_per_dim=11, min_dist=0.08, top_k=20)
            
            all_schemes[target][model_name] = schemes[:6]
            print(f"{target:6s} / {model_name:10s}: 找到 {len(schemes)} 个局部最优，保留 top-{min(len(schemes), 6)}")
    
    _save_cache(all_schemes)

# ============================================================================
# Markdown 生成
# ============================================================================

def fmt(x):
    return f"{x:.4f}"

def make_table(target, model_name, schemes):
    lines = []
    lines.append(f"### {model_name} 模型（{target}）\n")
    lines.append("| 方案 | X1 | X2 | X3 | X4 | 乳糖(g/L) | 马铃薯浸粉(g/L) | KH₂PO₄(g/L) | 半胱氨酸(g/L) | 预测 {} |".format(target))
    lines.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for i, (x, val) in enumerate(schemes, 1):
        act = coded_to_actual(x)
        lines.append(f"| {i} | {fmt(x[0])} | {fmt(x[1])} | {fmt(x[2])} | {fmt(x[3])} | {act[0]:.2f} | {act[1]:.2f} | {act[2]:.2f} | {act[3]:.2f} | {val:.4f} |")
    lines.append("")

    # 交叉预测
    lines.append("**各模型对该组方剂的交叉预测**\n")
    lines.append("| 方案 | RSM | Ridge | Lasso | ElasticNet |")
    lines.append("|:---|:---:|:---:|:---:|:---:|")
    for i, (x, _) in enumerate(schemes, 1):
        cross = []
        for mn in ["RSM", "Ridge", "Lasso", "ElasticNet"]:
            cross.append(f"{predictors[target][mn](x):.4f}")
        lines.append(f"| {i} | {' | '.join(cross)} |")
    lines.append("")
    return "\n".join(lines)

def make_summary_table(target, all_schemes_target):
    lines = []
    lines.append(f"### {target} 全部方案\n")
    lines.append("| 模型 | 方案 | X1 | X2 | X3 | X4 | 乳糖 | 马铃薯浸粉 | KH₂PO₄ | 半胱氨酸 | 预测值 |")
    lines.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for model_name in ["RSM", "Ridge", "Lasso", "ElasticNet"]:
        schemes = all_schemes_target[model_name]
        for i, (x, val) in enumerate(schemes, 1):
            act = coded_to_actual(x)
            lines.append(f"| {model_name} | {i} | {fmt(x[0])} | {fmt(x[1])} | {fmt(x[2])} | {fmt(x[3])} | {act[0]:.2f} | {act[1]:.2f} | {act[2]:.2f} | {act[3]:.2f} | {val:.4f} |")
    lines.append("")
    return "\n".join(lines)

# 构建完整文档
md_parts = []
md_parts.append("# 多模型最优培养基实验方案汇总\n")
md_parts.append("> 本文件由 `generate_schemes.py` 自动生成，用于提供后续实验验证的候选配方。\n")
md_parts.append("> 每个模型-目标组合通过 **3 种互补策略**（随机多起点 + 拉丁超立方采样 + 粗网格预筛选）的 L-BFGS-B 优化搜索局部最优，并按编码空间距离（≥0.22）去重，保留 5-6 组方案。\n")
md_parts.append("> 对于响应面平坦、局部最优极少的组合（如 μmax RSM），额外启用 **密集网格回退策略**（9³~11⁴ 网格 + 更小距离阈值），确保提供至少 5 组差异化和近最优的候选方案。\n")

# 局部最优方法分析
md_parts.append("""
## 0. 局部最优搜索方法分析与适用性评估

### 常用局部最优搜索方法对比

| 方法 | 是否需要梯度 | 是否适用于约束优化 | 是否适用于非凸/多峰 | 计算成本 | 对当前项目的适用性 |
|:-----|:----------:|:----------------:|:------------------:|:-------:|:-----------------|
| **多起点 L-BFGS-B** | 是（数值近似） | 是（盒约束） | 依赖起点覆盖 | 低 | **高度适用** — 二阶多项式光滑可微，4维低维，多起点可有效覆盖多峰 |
| **网格搜索（Grid Search）** | 否 | 是 | 是（遍历） | 随维度指数增长 | 部分适用 — 4维粗网格（5⁴=625）可作为预筛选，但精度过低 |
| **遗传算法（GA）** | 否 | 是 | 是 | 中高 | 可用但没必要 — 4维低维问题用GA属于"杀鸡用牛刀" |
| **模拟退火（SA）** | 否 | 是 | 是 | 中 | 可用 — 适合逃离局部最优，但在光滑低维问题中效率不如多起点梯度法 |
| **贝叶斯优化** | 否 | 是 | 是 | 低（样本高效） | 适用但偏保守 — 适合昂贵黑箱实验，对于已知解析形式的RSM/ML模型效率不如直接优化 |
| **模式搜索（Nelder-Mead）** | 否 | 否（需改造） | 是 | 低 | 不太适用 — 对盒约束支持差，且光滑函数上收敛慢于梯度法 |
| **粒子群优化（PSO）** | 否 | 是 | 是 | 中 | 可用但没必要 — 与GA类似，低维光滑问题中优势不明显 |

### 本报告采用的策略组合

为兼顾搜索深度与方案多样性，本报告综合使用 **3 种互补策略**：

1. **随机均匀采样 + L-BFGS-B（3000 起点）**
   - 基础策略，利用大数定律覆盖设计空间。
   - 适合快速扫描全局，但可能在某些密集峰区域漏掉局部最优。

2. **拉丁超立方采样（LHS）+ L-BFGS-B（1500 起点）**
   - LHS 保证样本在设计空间中均匀分布，避免随机采样的"空洞"问题。
   - 特别适合 4 维空间，比纯随机更高效地覆盖边界和角落。

3. **粗网格预筛选 + L-BFGS-B（5⁴ 网格取 top-50）**
   - 每维取 5 点（-1, -0.5, 0, 0.5, 1），形成 625 个网格点。
   - 先评估网格点目标值，取前 50 个作为 L-BFGS-B 的精化起点。
   - 这一策略专门用来捕捉"浅而宽"的局部最优区域，避免纯随机在平坦区域遗漏次优解。

4. **密集网格回退策略（9⁴~11⁴ 网格，针对平坦响应面）**
   - 当多起点策略发现的局部最优不足 5 个时（如 μmax RSM 仅有 3 个），启用密集网格枚举。
   - 在 9⁴=6561 或 11⁴=14641 个均匀网格点上直接评估目标值，取 top-15~20 后按编码距离去重。
   - 该策略不依赖梯度，可确保在平坦、弱曲率响应面上也能筛选出足够数量的近最优且互不相同的候选配方。

**为什么这种组合最适合当前项目：**
- RSM 和 Ridge/Lasso/ElasticNet 的预测函数都是**光滑可微**的（多项式或线性组合），L-BFGS-B 的梯度近似收敛速度快。
- 设计空间仅 4 维且为盒约束（[-1,1]⁴），3 种策略合计约 4500+ 起点，计算成本极低（秒级）。
- μmax 的响应面可能较平坦或多峰，单一策略容易收敛到少数几个峰；3 策略互补可显著增加发现的局部最优数量。
- 对于极端平坦的模型（如 μmax RSM），密集网格回退作为最终保险，保证方案数量满足实验需求（≥5 组/模型）。
""")

md_parts.append("## 一、以 OD600 为目标的优化方案\n")
md_parts.append("OD600 代表菌体生物量（光密度），是培养基优化的核心指标。\n")
md_parts.append("以下分别列出 4 种模型各自推荐的 5-6 组局部最优配方。\n")

for model_name in ["RSM", "Ridge", "Lasso", "ElasticNet"]:
    md_parts.append(make_table("OD600", model_name, all_schemes["OD600"][model_name]))

md_parts.append("## 二、以 μmax 为目标的优化方案\n")
md_parts.append("μmax 代表最大比生长速率（h⁻¹）。\n")
md_parts.append("> **注意**：μmax 全量模型拟合度较差（R²≈0.56），以下方案中 ML 模型的 CV-R² 为负值或极低，预测可靠性差。建议将 μmax 方案作为**实验探索参考**，不作为唯一决策依据。\n")

for model_name in ["RSM", "Ridge", "Lasso", "ElasticNet"]:
    md_parts.append(make_table("μmax", model_name, all_schemes["μmax"][model_name]))

md_parts.append("---\n")
md_parts.append("## 三、全部方案汇总表\n")
md_parts.append("以下按目标分组，列出所有方案的核心信息。\n")

md_parts.append(make_summary_table("OD600", all_schemes["OD600"]))
md_parts.append(make_summary_table("μmax", all_schemes["μmax"]))

md_parts.append("""
---

## 四、后续实验验证建议

1. **优先验证 OD600 方案**：OD600 模型拟合度显著优于 μmax，预测更可靠。
   建议优先从 RSM、Ridge 的前 3-4 个方案中挑选进行摇瓶验证。

2. **注意模型间差异**：
   - RSM 多项式模型在边界处（编码值 ±1.00）的外推预测需谨慎；
   - Lasso 因 L1 正则化会压缩部分系数至零，其最优解往往更靠近某些因子的极端水平；
   - ElasticNet 介于 Ridge 与 Lasso 之间，配方通常较为平滑。

3. **μmax 验证的保守策略**：由于 μmax 的 CV-R² 为负，所有 ML 模型及 RSM 全量模型的预测可信度均较低。若必须验证 μmax，建议仅挑选各模型预测值最高的 2-3 个方案，并以实测值为准，不以模型预测作为最终决策依据。

4. **编码空间距离说明**：本报告按编码空间欧氏距离 ≥ 0.22 去重（回退策略中放宽至 0.08~0.12），确保方案间至少有一个因子的差异达到约 0.2 个编码单位（例如乳糖浓度差 1 g/L）。如需进一步拉开差异，可增大 `MIN_DIST` 后重新运行脚本。

5. **中心点对照**：所有验证实验建议同时包含一组中心点配方（X1=X2=X3=X4=0，即乳糖 20 g/L、马铃薯浸粉 40 g/L、KH₂PO₄ 20 g/L、半胱氨酸 3 g/L），用于校正批次间误差。
""")

with open("reports/discussion2.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md_parts))

print("\n✅ discussion2.md 已生成/更新。")
