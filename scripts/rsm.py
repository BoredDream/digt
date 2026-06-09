#!/usr/bin/env python3
"""
RSM 全二阶多项式回归

用法：python rsm.py <csv文件路径>
示例：python rsm.py ccf.csv
      python rsm.py bbd.csv
      python rsm.py expdata_cleaned.csv

CSV 列名: 实验号, x1_乳糖, x2_马铃薯浸粉, x3_磷酸二氢钾, x4_半胱氨酸, μmax, OD600
"""

import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# ============================================================================
# 读取数据
# ============================================================================

if len(sys.argv) != 2:
    print("用法: python rsm.py <数据文件.csv>")
    print("示例: python rsm.py ccf.csv")
    sys.exit(1)

CSV_PATH = sys.argv[1]
print(f"正在分析文件: {CSV_PATH}\n")

data = pd.read_csv(CSV_PATH)
print(f"成功读取，共 {len(data)} 条数据\n")

# ============================================================================
# 列名代号映射
# ============================================================================

TERM_MAP = {
    'Q("x1_乳糖")':       'x1',
    'Q("x2_马铃薯浸粉")': 'x2',
    'Q("x3_磷酸二氢钾")': 'x3',
    'Q("x4_半胱氨酸")':   'x4',
    'Q("μmax")':          'μmax',
}

def clean_term(name: str) -> str:
    for long, short in TERM_MAP.items():
        name = name.replace(long, short)
    return name

# 将 clean_term 处理后的项名映射为 β 下标符号
# x1 → β1, x1:x2 → β12, I(x1 ** 2) → β11
def to_beta(term: str) -> str:
    t = clean_term(term)
    if t == "Intercept":
        return "β0"
    # 二次项 I(xi ** 2)
    if t.startswith("I(x") and t.endswith("** 2)"):
        i = t[3]
        return f"β{i}{i}"

    # 交互项 xi:xj
    if ":" in t:
        parts = t.split(":")
        digits = [p[1] for p in parts if p.startswith("x")]
        return "β" + "".join(digits)
    # 一次项 xi
    if t.startswith("x") and len(t) == 2:
        return f"β{t[1]}"
    return t

# ============================================================================
# 辅助函数
# ============================================================================

def evaluate_model(model, data, target_col):
    y_true = data[target_col]
    y_pred = model.fittedvalues

    mse  = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae  = np.mean(np.abs(y_true - y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2     = 1 - ss_res / ss_tot
    n, p   = len(y_true), model.df_model
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

    print(f"MSE:       {mse:.4f}")
    print(f"RMSE:      {rmse:.4f}")
    print(f"MAE:       {mae:.4f}")
    print(f"MAPE:      {mape:.4f}%")
    print(f"R²:        {r2:.4f}")
    print(f"Adj R²:    {adj_r2:.4f}")

def print_insignificant(model, alpha=0.05):
    pvals = model.pvalues.drop("Intercept", errors="ignore")
    insig = pvals[pvals > alpha]
    if insig.empty:
        print("所有项均显著（p ≤ 0.05）")
    else:
        print("不显著的项（p > 0.05）：")
        for term, p in insig.items():
            print(f"  {clean_term(term):<20}  p = {p:.4f}")

def print_equation(model, target_name):
    intercept = model.params["Intercept"]
    terms = model.params.drop("Intercept")
    parts = [f"{intercept:.4f}"]
    for name, coef in terms.items():
        sign = "+" if coef >= 0 else "-"
        parts.append(f"{sign} {abs(coef):.4f}·{clean_term(name)}")
    print(f"{target_name} = " + " ".join(parts))

def print_betas(model):
    print(f"  {'符号':<6}  {'项':<16}  {'系数':>10}")
    print("  " + "-" * 36)
    for name, coef in model.params.items():
        print(f"  {to_beta(name):<6}  {clean_term(name):<16}  {coef:10.6f}")

# ============================================================================
# 全二阶方程（14项 + 截距）
# ============================================================================

x1, x2, x3, x4 = 'Q("x1_乳糖")', 'Q("x2_马铃薯浸粉")', 'Q("x3_磷酸二氢钾")', 'Q("x4_半胱氨酸")'

formula_od = (
    f'OD600 ~ {x1} + {x2} + {x3} + {x4}'
    f' + {x1}:{x2} + {x1}:{x3} + {x1}:{x4} + {x2}:{x3} + {x2}:{x4} + {x3}:{x4}'
    f' + I({x1}**2) + I({x2}**2) + I({x3}**2) + I({x4}**2)'
)

formula_mu = (
    f'Q("μmax") ~ {x1} + {x2} + {x3} + {x4}'
    f' + {x1}:{x2} + {x1}:{x3} + {x1}:{x4} + {x2}:{x3} + {x2}:{x4} + {x3}:{x4}'
    f' + I({x1}**2) + I({x2}**2) + I({x3}**2) + I({x4}**2)'
)

model_od = smf.ols(formula=formula_od, data=data).fit()
model_mu = smf.ols(formula=formula_mu, data=data).fit()

# ============================================================================
# OD600 模型结果
# ============================================================================

print("=" * 60)
print("OD600 全二阶 RSM 模型")
print("=" * 60)
print_equation(model_od, "OD600")
print()
print_betas(model_od)
print()
evaluate_model(model_od, data, "OD600")
print()
print_insignificant(model_od)

# ============================================================================
# μmax 模型结果
# ============================================================================

print("\n" + "=" * 60)
print("μmax 全二阶 RSM 模型")
print("=" * 60)
print_equation(model_mu, "μmax")
print()
print_betas(model_mu)
print()
evaluate_model(model_mu, data, "μmax")
print()
print_insignificant(model_mu)
