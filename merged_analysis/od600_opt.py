#!/usr/bin/env python3
"""
OD600-only optimization using merged 108-group RSM model.
Focuses purely on maximizing OD600 in the proven high-yield zone
(high x3 phosphate, low x2 potato, low x4 cysteine, x1 moderate-high).

Output: merged_analysis/selected_schemes.csv (10 diverse OD600-optimal schemes)
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import statsmodels.formula.api as smf

np.random.seed(42)

# Load merged data
df = pd.read_csv("merged_analysis/merged_data.csv")

# Fit RSM OD600 model
x1q = 'Q("x1_乳糖")'
x2q = 'Q("x2_马铃薯浸粉")'
x3q = 'Q("x3_磷酸二氢钾")'
x4q = 'Q("x4_半胱氨酸")'

formula_od = (
    f'OD600 ~ {x1q} + {x2q} + {x3q} + {x4q}'
    f' + {x1q}:{x2q} + {x1q}:{x3q} + {x1q}:{x4q} + {x2q}:{x3q} + {x2q}:{x4q} + {x3q}:{x4q}'
    f' + I({x1q}**2) + I({x2q}**2) + I({x3q}**2) + I({x4q}**2)'
)

rsm_od = smf.ols(formula=formula_od, data=df).fit()
b = rsm_od.params


def _name(base, suffix=""):
    return f"{base}:{suffix}" if suffix else base


def predict_od(x):
    x1, x2, x3, x4 = x
    return (b["Intercept"]
            + b[x1q] * x1 + b[x2q] * x2 + b[x3q] * x3 + b[x4q] * x4
            + b[_name(x1q, x2q)] * x1 * x2 + b[_name(x1q, x3q)] * x1 * x3
            + b[_name(x1q, x4q)] * x1 * x4 + b[_name(x2q, x3q)] * x2 * x3
            + b[_name(x2q, x4q)] * x2 * x4 + b[_name(x3q, x4q)] * x3 * x4
            + b[f"I({x1q} ** 2)"] * x1 ** 2 + b[f"I({x2q} ** 2)"] * x2 ** 2
            + b[f"I({x3q} ** 2)"] * x3 ** 2 + b[f"I({x4q} ** 2)"] * x4 ** 2)


# Multi-start L-BFGS-B
bounds = [(-1, 1)] * 4
results = []
for _ in range(5000):
    x0 = np.random.uniform(-1, 1, 4)
    r = minimize(lambda x: -predict_od(x), x0, method="L-BFGS-B", bounds=bounds)
    if r.success:
        results.append((r.x, -r.fun))

results.sort(key=lambda t: t[1], reverse=True)

# Deduplicate with distance >= 0.25
unique = []
for x, val in results:
    if all(np.linalg.norm(x - ux) >= 0.25 for ux, _ in unique):
        unique.append((x, val))
    if len(unique) >= 10:
        break

# Coded to actual
center = np.array([20.0, 40.0, 20.0, 3.0])
step   = np.array([5.0, 20.0, 10.0, 2.0])

selected = []
for i, (x, val) in enumerate(unique, 1):
    act = center + x * step
    selected.append({
        "方案编号": i,
        "x1": x[0], "x2": x[1], "x3": x[2], "x4": x[3],
        "乳糖": act[0], "马铃薯浸粉": act[1], "磷酸二氢钾": act[2], "半胱氨酸": act[3],
        "OD600_RSM": val,
        "OD600_Ridge": np.nan, "OD600_Lasso": np.nan, "OD600_ElasticNet": np.nan,
        "μmax_RSM": np.nan, "μmax_Ridge": np.nan, "μmax_Lasso": np.nan, "μmax_ElasticNet": np.nan,
        "备注": "OD600优先优化"
    })

schemes_df = pd.DataFrame(selected)
schemes_df.to_csv("merged_analysis/selected_schemes.csv", index=False, encoding="utf-8-sig")

print("OD600-only optimal schemes saved to merged_analysis/selected_schemes.csv")
print()
print(f"{'#':>3s} {'x1':>6s} {'x2':>6s} {'x3':>6s} {'x4':>6s} {'乳糖':>7s} {'马铃薯':>7s} {'KH2PO4':>7s} {'半胱':>6s} {'OD600':>8s}")
print("-" * 70)
for row in selected:
    print(f"{row['方案编号']:>3d} {row['x1']:>6.2f} {row['x2']:>6.2f} {row['x3']:>6.2f} {row['x4']:>6.2f} "
          f"{row['乳糖']:>7.1f} {row['马铃薯浸粉']:>7.1f} {row['磷酸二氢钾']:>7.1f} {row['半胱氨酸']:>6.1f} {row['OD600_RSM']:>8.4f}")
